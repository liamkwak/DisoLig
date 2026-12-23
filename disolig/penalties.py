"""Trace CGenFF stream penalties to exact ligand valence terms.

Only explicit parameter rows supply evidence. Residue maxima, charges and the
analogue named in a comment cannot identify a torsion. The stream may omit
existing parameters. An absent annotation therefore has no inferred score.

https://docs.silcsbio.com/2026/cgenff/usage.html
https://www.academiccharmm.org/documentation/version/c50b1/parmfile/
"""

import math
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem

from .charmm import _inspect, parse_stream
from .qm import paired_quartets, torsion_indices

_HEADERS = {
    "bond": {"BOND", "BONDS"},
    "angle": {"ANGL", "ANGLE", "ANGLES", "THET", "THETA", "THETAS"},
    "proper": {"DIHE", "DIHEDRAL", "DIHEDRALS", "PHI"},
    "improper": {"IMPR", "IMPROPER", "IMPROPERS", "IMPH", "IMPHI"},
}
_ARITY = {"bond": 2, "angle": 3, "proper": 4, "improper": 4}


def _assignments(mol: Chem.Mol, names: list[str], topology: dict) -> dict:
    """Index all simple paths and separately the explicit RTF impropers.

    Store both type directions, counting a palindromic type pattern only once
    per path. Indices in evidence follow the parameter row and start at one.
    """
    index: dict = defaultdict(list)
    types = [topology["types"][name] for name in names]
    numbers = {name: i for i, name in enumerate(names)}

    def record(kind: str, path: tuple[int, ...]) -> None:
        key = tuple(types[i] for i in path)
        atoms = [i + 1 for i in path]
        index[kind, key].append(atoms)
        if key != key[::-1]:
            index[kind, key[::-1]].append(atoms[::-1])

    neighbors = [[a.GetIdx() for a in atom.GetNeighbors()] for atom in mol.GetAtoms()]
    paths: list[tuple[int, ...]] = [(i,) for i in range(len(names))]
    for kind in ("bond", "angle", "proper"):
        paths = [(*path, n) for path in paths for n in neighbors[path[-1]] if n not in path]
        for path in paths:
            if path[0] < path[-1]:
                record(kind, path)
    for improper in topology["impropers"]:
        if all(name in numbers for name in improper):
            record("improper", tuple(numbers[name] for name in improper))
    return index


def _valence_rows(text: str):
    """Keep the parameter section as part of every key, even for identical tuples."""
    active = False
    kind = None
    for line, raw in enumerate(text.splitlines(), 1):
        body, _, comment = raw.partition("!")
        fields = body.upper().split()
        if not fields or fields[0].startswith("*"):
            continue
        key = fields[0]
        if key in {"READ", "END"}:
            active = key == "READ" and fields[1].startswith("PARA")
            kind = None
        elif active:
            if len(fields) == 1 or key.startswith(("NONB", "NBON", "NBFI", "HBON", "CMAP", "ATOM")):
                kind = next((k for k, aliases in _HEADERS.items() if key in aliases), None)
            elif kind:
                n = _ARITY[kind]
                count = len(fields) - n
                if (
                    count
                    not in {"bond": (2,), "angle": (2, 4), "proper": (3,), "improper": (3,)}[kind]
                ):
                    raise ValueError(f"Malformed CGenFF {kind} parameter at line {line}")
                values = [float(v) for v in fields[n:]]
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"Nonfinite CGenFF {kind} parameter at line {line}")
                yield line, kind, tuple(fields[:n]), values, body.strip(), comment.strip()


def penalty_evidence(mol: Chem.Mol, stream: Path, names: list[str]) -> list[dict]:
    """Return JSON-ready, line-specific evidence for explicit valence parameters.

    Matches use exact types in either direction. Improper matches require a
    declared RTF improper. Virtual sites have no corresponding RDKit index.
    A wildcard could be superseded by an exact parameter in the base files.
    """
    text = stream.read_text()
    checked = _inspect(text, mol, names, Chem.GetFormalCharge(mol))
    assignments = _assignments(mol, names, parse_stream(text))
    scores: dict[int, list[float]] = defaultdict(list)
    for item in checked["penalties"]["parameter"]:
        scores[item["line"]].append(item["score"])
    records: list[dict] = []
    modes: Counter = Counter()
    for line, kind, types, values, term, comment in _valence_rows(text):
        penalties = scores[line]
        if len(penalties) > 1 or any(p < 0 for p in penalties):
            raise ValueError(f"Ambiguous or negative parameter penalty at line {line}")
        matches = assignments.get((kind, types), [])
        reason = None
        if "X" in types:
            reason = "Wildcard assignment requires base parameter precedence review"
        elif not matches:
            reason = "No exact ligand match for this parameter"
        record = {
            "line": line,
            "kind": kind,
            "term": term,
            "comment": comment,
            "types": list(types),
            "score": penalties[0] if penalties else None,
            "matches": matches,
            "reason": reason,
        }
        if kind == "proper":
            multiplicity = values[1]
            if multiplicity <= 0 or not multiplicity.is_integer():
                record["reason"] = "Expected a positive integer proper torsion multiplicity"
            record["multiplicity"] = multiplicity
            modes[min(types, types[::-1]), multiplicity] += 1
        records.append(record)
    for record in records:
        if record["kind"] == "proper":
            types = tuple(record["types"])
            if modes[min(types, types[::-1]), record["multiplicity"]] > 1:
                record["reason"] = "Ambiguous repeated proper torsion multiplicity"
    return records


def _representative(mol: Chem.Mol, matches: list[list[int]], allow_paired: bool) -> tuple[int, ...]:
    """Require all and only the equivalent terminals for one central bond."""
    if len(matches) > 1 and not allow_paired:
        raise ValueError("Ambiguous atom types match multiple ligand terms")
    quartet = torsion_indices(mol, matches[0], allow_paired=allow_paired)
    if allow_paired:
        observed = [tuple(i - 1 for i in path) for path in matches]
        expected = paired_quartets(mol, quartet)
        # Reversed paths can occur even within one palindromic type tuple.
        if {min(q, q[::-1]) for q in observed} != {min(q, q[::-1]) for q in expected}:
            raise ValueError("Ambiguous or incomplete assignment of equivalent terminal atoms")
    return quartet


def select_penalized(
    mol: Chem.Mol,
    stream: Path,
    names: list[str],
    threshold: float = 0.0,
    *,
    allow_paired: bool = False,
) -> tuple[list[tuple[int, ...]], list[dict]]:
    """Select one eligible exact proper torsion per distinct central bond.

    Score must strictly exceed the threshold. Highest score wins, then more
    heavy terminals and finally source order. Repeated Fourier components
    generate one scan. If enabled, a complete group of paired SP2 heavy
    terminals can share a scan and a symmetry-preserving joint correction.
    Returned quartets are zero-based, evidence one-based.
    """
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Use a finite nonnegative penalty threshold")
    records = [r for r in penalty_evidence(mol, stream, names) if r["kind"] == "proper"]
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False, includeAtomMaps=False)

    def label(j: int, k: int) -> tuple[int, ...]:
        return tuple(sorted((ranks[j], ranks[k])))

    counts = Counter(label(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    candidates: list[tuple] = []
    skipped: list[dict] = []
    for record in records:
        matches = record["matches"]
        reason, score = record["reason"], record["score"]
        bonds = {tuple(sorted(path[1:3])) for path in matches}
        record["bond"] = list(next(iter(bonds))) if len(bonds) == 1 else None
        if not reason:
            if score is None:
                reason = "No explicit parameter penalty"
            elif score <= threshold:
                reason = "Penalty does not exceed the threshold"
            else:
                try:
                    quartet = _representative(mol, matches, allow_paired)
                except ValueError as error:
                    reason = str(error)
                else:
                    if counts[label(*quartet[1:3])] > 1:
                        reason = "Symmetry-related central bonds require a joint assignment"
                    else:
                        hydrogens = sum(
                            mol.GetAtomWithIdx(i).GetAtomicNum() == 1 for i in quartet[::3]
                        )
                        candidates.append((-score, hydrogens, record["line"], quartet, record))
        if reason:
            skipped.append({**record, "reason": reason})

    selected: dict[tuple, tuple[int, ...]] = {}
    for _, _, _, quartet, record in sorted(candidates):
        bond = tuple(record["bond"])
        if bond in selected:
            skipped.append({**record, "reason": "Central bond already covered by another term"})
        else:
            selected[bond] = quartet
    return list(selected.values()), sorted(skipped, key=lambda r: r["line"])
