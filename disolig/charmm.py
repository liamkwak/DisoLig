"""Local CGenFF adapter for one additive CHARMM residue.

The MOL2 is a chemical structure. CGenFF assigns all partial charges itself.
Format and penalty conventions: https://docs.silcsbio.com/2026/cgenff/usage.html
"""

import hashlib
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from rdkit import Chem


def _mol2_type(atom: Chem.Atom) -> str:
    """Give CGenFF an element and conventional MOL2 type, never an MM type."""
    symbol = atom.GetSymbol()
    if symbol in {"H", "F", "Cl", "Br", "I"}:
        return symbol
    if symbol == "P":
        return "P.3"
    if symbol == "S":
        oxo = sum(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == "O"
            for b in atom.GetBonds()
        )
        if oxo:
            return "S.o2" if oxo == 2 else "S.o"
        return "S.2" if atom.GetDegree() == 1 else "S.3"
    if symbol == "O":
        return "O.2" if atom.GetDegree() == 1 and not atom.GetFormalCharge() else "O.3"
    if symbol == "N":
        if atom.GetDegree() == 4:
            return "N.4"
        if atom.GetDegree() == 3 and atom.GetTotalValence() == 3:
            for neighbor in atom.GetNeighbors():
                if neighbor.GetSymbol() == "C" and any(
                    b.GetBondType() == Chem.BondType.DOUBLE
                    and b.GetOtherAtom(neighbor).GetSymbol() in {"O", "S"}
                    for b in neighbor.GetBonds()
                ):
                    return "N.am"
            return "N.pl3" if atom.GetHybridization() == Chem.HybridizationType.SP2 else "N.3"
    if symbol in {"C", "N"}:
        hybrid = {"SP": "1", "SP2": "2", "SP3": "3"}.get(str(atom.GetHybridization()))
        if hybrid:
            return f"{symbol}.{hybrid}"
    raise ValueError(f"Unsupported MOL2 environment for {symbol} at atom {atom.GetIdx() + 1}")


def _graph(mol: Chem.Mol) -> tuple:
    atoms = [(a.GetSymbol(), a.GetFormalCharge()) for a in mol.GetAtoms()]
    bonds = {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())): b.GetBondType() for b in mol.GetBonds()
    }
    return atoms, bonds


def _mol2(mol: Chem.Mol) -> tuple[str, list[str]]:
    if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("CGenFF needs a single 3D conformer")
    if any(a.GetTotalNumHs() or a.GetIsotope() for a in mol.GetAtoms()):
        raise ValueError("CGenFF needs explicit hydrogen atoms and no isotope labels")
    # Explicit orders preserve aromatic heterocycles and exocyclic double bonds.
    kekule = Chem.Mol(mol)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    rows = [
        "@<TRIPOS>MOLECULE",
        "LIG",
        f"{mol.GetNumAtoms()} {mol.GetNumBonds()} 1 0 0",
        "SMALL",
        "NO_CHARGES",
        "",
        "@<TRIPOS>ATOM",
    ]
    names = []
    counts: Counter[str] = Counter()
    formal = []
    for i, atom in enumerate(kekule.GetAtoms(), 1):
        element = atom.GetSymbol().upper()
        counts[element] += 1
        name = f"{element}{counts[element]}"
        if len(name) > 4:
            raise ValueError(f"Atom name too long for CHARMM: {name}")
        names.append(name)
        x, y, z = mol.GetConformer().GetAtomPosition(i - 1)
        if not all(map(math.isfinite, (x, y, z))):
            raise ValueError(f"Invalid 3D coordinates at {name}")
        rows.append(
            f"{i:5d} {name:<4} {x:12.6f} {y:12.6f} {z:12.6f} {_mol2_type(atom):<6} 1 LIG 0.0000"
        )
        if q := atom.GetFormalCharge():
            # RDKit reads AtomExpr. Open Babel reads charge before the bond block.
            formal.extend([f"{i} 2", f"charge {q}", f"AtomExpr {q}"])
    if formal:
        rows.extend(["@<TRIPOS>UNITY_ATOM_ATTR", *formal])
    rows.append("@<TRIPOS>BOND")
    for i, bond in enumerate(kekule.GetBonds(), 1):
        order = bond.GetBondTypeAsDouble()
        if order not in {1, 2, 3}:
            raise ValueError(f"Unsupported MOL2 bond order at bond {i}")
        a, b = bond.GetBeginAtomIdx() + 1, bond.GetEndAtomIdx() + 1
        rows.append(f"{i:5d} {a:5d} {b:5d} {int(order)}")
    rows.extend(["@<TRIPOS>SUBSTRUCTURE", "1 LIG 1 RESIDUE 0 **** **** 0 ROOT", ""])
    text = "\n".join(rows)
    check = Chem.MolFromMol2Block(text, removeHs=False)
    if check is None or _graph(check) != _graph(mol):
        raise ValueError("MOL2 round trip changed atom identities, formal charges or bond orders")
    return text, names


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Nonfinite CGenFF charge or penalty")
    return value


def parse_stream(text: str) -> dict[str, Any]:
    """Read the topology and penalty records from a single additive LIG stream."""
    section = None
    sections = []
    residues = []
    charges: dict[str, float] = {}
    types: dict[str, str] = {}
    sites: dict[str, tuple[str, str]] = {}
    bonds: set[frozenset[str]] = set()
    impropers: list[tuple[str, ...]] = []
    scores: dict[str, list[dict]] = {"charge": [], "parameter": []}
    versions = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        content, _, comment = line.partition("!")
        fields = content.upper().split()
        if not fields:
            continue
        key = fields[0]
        if key.startswith("*"):
            version = re.search(
                r"(program|CGenFF)(?: topology and parameter files)? version\s+([\w.-]+)",
                content,
                re.IGNORECASE,
            )
            if version:
                versions[version[1].lower()] = version[2]
            continue
        if key == "READ":
            if section or len(fields) < 2:
                raise ValueError(f"Invalid CGenFF section at line {line_no}")
            section = fields[1][:4]
            sections.append(section)
            continue
        if key == "END":
            section = None
            continue
        if section == "RTF":
            if key in {"RESI", "PRES"}:
                if key != "RESI" or len(fields) < 3 or fields[1] != "LIG":
                    raise ValueError("Expected a single CGenFF residue named LIG")
                residues.append(_number(fields[2]))
            elif key == "ATOM":
                if len(fields) != 4 or fields[1] in charges or not residues:
                    raise ValueError(f"Invalid or duplicate CGenFF atom at line {line_no}")
                charges[fields[1]] = _number(fields[3])
                types[fields[1]] = fields[2]
                score = re.match(r"\s*([+\-.\d]\S*)", comment)
                if score:
                    scores["charge"].append(
                        {"line": line_no, "atom": fields[1], "score": _number(score[1])}
                    )
            elif key in {"BOND", "DOUB", "DOUBLE", "TRIP", "TRIPLE"}:
                if len(fields) < 3 or len(fields) % 2 == 0:
                    raise ValueError(f"Malformed CGenFF bond at line {line_no}")
                for a, b in zip(fields[1::2], fields[2::2]):
                    pair = frozenset((a, b))
                    if pair in bonds or a == b:
                        raise ValueError(f"Invalid or duplicate bond at line {line_no}")
                    bonds.add(pair)
            elif key in {"IMPH", "IMPR", "IMPROPER"}:
                if len(fields) < 5 or (len(fields) - 1) % 4:
                    raise ValueError(f"Malformed CGenFF improper at line {line_no}")
                impropers.extend(tuple(fields[i : i + 4]) for i in range(1, len(fields), 4))
            elif key == "LONEPAIR":
                if len(fields) < 5 or fields[1] != "COLI" or fields[2] in sites:
                    raise ValueError(f"Unsupported CGenFF lone pair at line {line_no}")
                sites[fields[2]] = (fields[3], fields[4])
        if section == "PARA" or key == "RESI":
            for label, value in re.findall(
                r"(?:(charge|param(?:eter)?)\s+)?penalty\s*=\s*([^\s;,]+)",
                comment,
                re.IGNORECASE,
            ):
                kind = "charge" if label.lower() == "charge" else "parameter"
                scores[kind].append(
                    {"line": line_no, "term": content.strip(), "score": _number(value)}
                )

    if sections != ["RTF", "PARA"] or section or len(residues) != 1 or not charges:
        raise ValueError("Expected one complete CGenFF topology and parameter stream")
    if any(name not in charges for row in [*bonds, *impropers] for name in row):
        raise ValueError("Unknown atom in CGenFF bond or improper")
    if abs(math.fsum(charges.values()) - residues[0]) > 0.001:
        raise ValueError("CGenFF atom charges differ from the residue charge")
    return {
        "charges": charges,
        "types": types,
        "residue_charge": residues[0],
        "sites": sites,
        "bonds": bonds,
        "impropers": impropers,
        "penalties": scores,
        "versions": versions,
    }


def _inspect(text: str, mol: Chem.Mol, names: list[str], charge: int) -> dict:
    """Check the atom map, connectivity and charge against the input ligand."""
    stream = parse_stream(text)
    charges, types, sites = stream["charges"], stream["types"], stream["sites"]
    bonds = stream["bonds"]
    scores = stream["penalties"]
    warnings = []
    if [a for a in charges if a not in sites] != names:
        raise ValueError("Stream atom names or order differ from LIG.mol2")
    elements = {name: atom.GetSymbol().upper() for name, atom in zip(names, mol.GetAtoms())}
    for name, symbol in elements.items():
        if not types[name].startswith(symbol) or (symbol == "C" and types[name].startswith("CL")):
            raise ValueError(f"Unexpected CGenFF element type for {name}: {types[name]}")
    expected = {
        frozenset((names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()])) for b in mol.GetBonds()
    }
    for site, (host, ref) in sites.items():
        if (
            types.get(site) != "LPH"
            or elements.get(host) not in {"CL", "BR", "I"}
            or frozenset((host, ref)) not in expected
        ):
            raise ValueError(f"Unrecognized CGenFF virtual site {site}")
        bonds.discard(frozenset((site, host)))
    if bonds != expected:
        raise ValueError("Stream bond connectivity differs from LIG.mol2")
    net = math.fsum(charges.values())
    if any(abs(q - charge) > 0.001 for q in (net, stream["residue_charge"])):
        raise ValueError(
            f"Stream charges (RESI {stream['residue_charge']}, sum {net:.6f}) differ from {charge}"
        )
    if sites:
        warnings.append(
            "Preserve the LPH virtual sites and their charges when constructing the system."
        )
    maxima = {}
    for kind, records in scores.items():
        highest = max((r["score"] for r in records), default=None)
        maxima[f"max_{kind}_penalty"] = highest
        if highest is None:
            warnings.append(f"No {kind} penalties found. Verify the stream manually.")
        elif highest > 50:
            warnings.append(
                f"High {kind} penalty ({highest:g}). Prioritize QM validation and refinement."
            )
        elif highest >= 10:
            warnings.append(f"Check {kind} assignments against QM data (penalty {highest:g}).")
    return {
        "net_charge_e": net,
        "virtual_sites": list(sites),
        "versions": stream["versions"],
        "penalties": scores,
        **maxima,
        "warnings": warnings,
    }


_HANDOFF = """# FFParam handoff for LIG

1. Work on a copy of `LIG.mol2` and the corresponding `LIG.str` after running or importing CGenFF.
   Check the stream header against the installed CGenFF force field version and inspect warnings.
   The stream needs the matching base topology and parameters.
2. Launch `ffparam-gui`. In InitializeSystemSetup → LoadTopology, load `LIG.str`, choose additive, enter
   `LIG` and click Load. Fetch MM Prerequisites. Check real atom names and order against
   `LIG.mol2`. Keep any LPH virtual sites in the MM topology only.
3. In CreateQMInput → Geometry Optimization, supply `LIG.mol2`. Verify the charge and
   multiplicity. The documented QM interfaces are Gaussian and Psi4. ORCA output needs
   a separate analysis. Compare optimized geometries before fitting.
4. Review charge penalties against water interactions and dipoles. For uncertain torsions,
   compare QM and MM scans. Test any refit on independent conformations.

For a separate ORCA comparison, DisoLig can export an OpenMM system via FFParam
using a matching single-residue LIG PSF and CHARMM toppar directory. This route
requires an additive topology without virtual sites or CMAP. Set
`DISOLIG_FFPARAM_PYTHON` to the Python interpreter with FFParam installed.

[FFParam setup](https://ffparam.silcsbio.com/manual/installation.html) ·
[FFParam workflow](https://ffparam.silcsbio.com/manual/workflow.html) ·
[CGenFF usage](https://docs.silcsbio.com/2026/cgenff/usage.html) ·
[Penalty guidance](https://kenno.org/pro/cgenff/program.php)
"""


def cgenff_binary() -> str | None:
    binary = shutil.which("cgenff")
    if not binary and os.getenv("SILCSBIODIR"):
        binary = shutil.which(str(Path(os.environ["SILCSBIODIR"]) / "cgenff/cgenff"))
    return binary


def run_charmm(
    workdir: Path,
    mol: Chem.Mol,
    charge: int,
    *,
    dry_run: bool = False,
    stream: Path | None = None,
) -> dict:
    """Prepare the CGenFF input and inspect a local assignment or supplied stream."""
    if any(
        (workdir / name).exists() for name in ("LIG.mol2", "FFParam.md", "LIG.str", "cgenff.log")
    ):
        raise ValueError("Select a new work directory for CGenFF to avoid overwriting results")
    if Chem.GetFormalCharge(mol) != charge:
        raise ValueError("Input formal charge differs from requested CGenFF charge")
    block, names = _mol2(mol)
    (workdir / "LIG.mol2").write_text(block)
    (workdir / "FFParam.md").write_text(_HANDOFF)
    dest = workdir / "LIG.str"
    binary = cgenff_binary()
    command = [str(Path(binary).resolve()) if binary else "cgenff", "LIG.mol2"]
    result: dict[str, Any] = {
        "force_field": "CGenFF",
        "status": "planned" if dry_run else "completed",
        "source": "import" if stream else "local",
        "command": None if stream else command,
        "stdout": None if stream else dest.name,
        "atom_names": names,
        "files": ["LIG.mol2", "FFParam.md"],
        "warnings": [],
    }
    if stream is not None:
        data = stream.read_bytes()
    elif dry_run:
        return result
    else:
        if not binary:
            raise FileNotFoundError(
                "Set PATH or SILCSBIODIR for a licensed CGenFF binary, or supply a stream for LIG.mol2"
            )
        with (workdir / "cgenff.log").open("wb") as log:
            proc = subprocess.run(
                command,
                check=False,
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
            )
        diagnostics = (workdir / "cgenff.log").read_text(errors="replace")
        if proc.returncode or re.search(r"\bfatal\b|\berror\s*:", diagnostics, re.IGNORECASE):
            raise RuntimeError(f"CGenFF failed (exit {proc.returncode}). See cgenff.log")
        data = proc.stdout
        result["files"].append("cgenff.log")
    result.update(_inspect(data.decode("utf-8"), mol, names, charge))
    result["stream_sha256"] = hashlib.sha256(data).hexdigest()
    if not dry_run:
        dest.write_bytes(data)
        result["files"].append(dest.name)
    if stream is None and (workdir / "cgenff.log").stat().st_size:
        result["warnings"].append("Inspect CGenFF diagnostics in cgenff.log.")
    return result
