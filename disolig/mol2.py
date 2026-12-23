"""Tripos MOL2 input and conservative source atom correspondence."""

import csv
from pathlib import Path

import numpy as np
from rdkit import Chem

# The organic subset of SYBYL atom types, plus sulfur capitalization variants.
# https://zhanggroup.org/DockRMSD/mol2.pdf#page=53
_TYPES = {
    "H",
    "F",
    "Cl",
    "Br",
    "I",
    "C.1",
    "C.2",
    "C.3",
    "C.ar",
    "C.cat",
    "N.1",
    "N.2",
    "N.3",
    "N.4",
    "N.ar",
    "N.am",
    "N.pl3",
    "O.2",
    "O.3",
    "O.co2",
    "P.3",
    "S.2",
    "S.3",
    "S.o",
    "S.o2",
    "S.O",
    "S.O2",
}


def _formal_charges(rows: list[list[str]], size: int) -> dict[int, int]:
    """Cross-check RDKit AtomExpr and Open Babel charge attributes."""
    charges: dict[int, int] = {}
    offset = 0
    while offset < len(rows):
        try:
            atom, count = map(int, rows[offset])
        except ValueError as exc:
            raise ValueError("Use an atom ID and attribute count in MOL2 UNITY_ATOM_ATTR") from exc
        offset += 1
        if not 1 <= atom <= size or count < 1 or count > len(rows) - offset:
            raise ValueError("Invalid MOL2 UNITY_ATOM_ATTR atom ID or count")
        for row in rows[offset : offset + count]:
            if row[0] in {"charge", "AtomExpr"}:
                if len(row) != 2:
                    raise ValueError("Expected one integer MOL2 formal charge")
                try:
                    charge = int(row[1])
                except ValueError as exc:
                    raise ValueError(f"Use integer formal charge at MOL2 atom {atom}") from exc
                if charges.setdefault(atom, charge) != charge:
                    raise ValueError(f"Conflicting MOL2 formal charges at atom {atom}")
        offset += count
    return charges


def read_mol2(file: Path) -> Chem.Mol:
    sections: dict[str, list[list[str]]] = {}
    section = ""
    lines = []
    for line in file.read_text().splitlines():
        token = line.strip()
        if not token or token.startswith("#"):
            continue
        if token.startswith("@<TRIPOS>"):
            section = token[len("@<TRIPOS>") :].upper()
            if section in sections:
                raise ValueError("Provide a single MOL2 molecule with one set of sections")
            sections[section] = []
            token = "@<TRIPOS>" + section
        elif section:
            sections[section].append(token.split())
        lines.append(token)
    try:
        na, nb = map(int, sections["MOLECULE"][1][:2])
        atoms = sections["ATOM"]
        bonds = sections["BOND"]
        ids = [int(a[0]) for a in atoms]
        coords = np.array([[float(a[j]) for j in (2, 3, 4)] for a in atoms])
        partial = [float(a[8]) for a in atoms if len(a) > 8]
        bond_ids = {int(b[0]) for b in bonds}
        edges = {tuple(sorted((int(b[1]), int(b[2])))) for b in bonds}
        orders = {b[3] for b in bonds}
        types = [a[5] for a in atoms]
    except (ValueError, IndexError, KeyError) as exc:
        raise ValueError("Invalid Tripos MOL2 header, atoms or bonds") from exc
    if (
        not na
        or len(atoms) != na
        or len(bonds) != nb
        or ids != list(range(1, na + 1))
        or not np.isfinite(coords).all()
        or not np.isfinite(partial).all()
    ):
        raise ValueError(
            "Check MOL2 counts, finite coordinates and charges, and sequential atom IDs starting at 1"
        )
    if len(edges) != nb or len(bond_ids) != nb or any(not 1 <= a < b <= na for a, b in edges):
        raise ValueError("Check unique MOL2 bond IDs and endpoints within the atom list")
    if not orders <= {"1", "2", "3", "ar", "am"}:
        raise ValueError("Use MOL2 bond orders 1, 2, 3, ar or am")
    unsupported = sorted(set(types) - _TYPES)
    if unsupported:
        raise ValueError(
            f"Unsupported Tripos MOL2 types {unsupported}. Convert force-field-typed MOL2 to SDF"
        )
    if "H" not in types:
        raise ValueError("MOL2 input requires explicit hydrogens. Use SDF or SMILES for implicit H")
    formal = _formal_charges(sections.get("UNITY_ATOM_ATTR", []), na)
    mol = Chem.MolFromMol2Block("\n".join(lines) + "\n", removeHs=False, sanitize=True)
    if mol is None or mol.GetNumAtoms() != na:
        raise ValueError("Could not read MOL2 chemistry. Use explicit H atoms and Tripos types")
    observed = {
        tuple(sorted((b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1))) for b in mol.GetBonds()
    }
    if observed != edges or not np.allclose(
        coords, mol.GetConformer().GetPositions(), rtol=0, atol=1e-6
    ):
        raise ValueError("MOL2 coordinates or bond graph changed during import")
    for i, atom in enumerate(mol.GetAtoms()):
        if (
            atom.GetSymbol() != types[i].split(".")[0]
            or atom.GetProp("_TriposAtomName") != atoms[i][1]
        ):
            raise ValueError("MOL2 element or atom order changed during import")
        charge = atom.GetFormalCharge()
        if formal.get(i + 1, charge) != charge or (types[i] == "N.4" and charge != 1):
            raise ValueError(
                f"MOL2 formal charge mismatch at atom {i + 1}. Check its type, H atoms and UNITY_ATOM_ATTR"
            )
        # RDKit can interpret a missing terminal H as a formal negative charge.
        # A carboxylate O.co2 or a nitro oxygen has a different local environment.
        if (
            atom.GetNumRadicalElectrons()
            or atom.GetTotalNumHs()
            or (
                i + 1 not in formal
                and charge < 0
                and types[i] in {"O.3", "S.3", "N.3"}
                and all(types[a.GetIdx()] == "C.3" for a in atom.GetNeighbors())
            )
        ):
            raise ValueError(
                f"Check explicit hydrogens or specify an integer formal charge in UNITY_ATOM_ATTR at MOL2 atom {i + 1}"
            )
    if np.linalg.matrix_rank(coords - coords.mean(axis=0), tol=1e-5) < 3:
        mol.GetConformer().Set3D(False)
    return mol


def _skeleton(mol: Chem.Mol) -> tuple[Chem.Mol, list[int]]:
    graph = Chem.RWMol()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    mapping = {i: graph.AddAtom(Chem.Atom(mol.GetAtomWithIdx(i).GetAtomicNum())) for i in heavy}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in mapping and j in mapping:
            graph.AddBond(mapping[i], mapping[j], Chem.BondType.SINGLE)
    return graph.GetMol(), heavy


def map_source(file: Path, original: Chem.Mol, prepared: Chem.Mol, *, rebuilt: bool) -> None:
    """Never infer a unique index for symmetric atoms after state enumeration."""
    destinations = {a.GetIdx(): [a.GetIdx() + 1] for a in original.GetAtoms()}
    if rebuilt:
        before, source = _skeleton(original)
        after, target = _skeleton(prepared)
        matches = after.GetSubstructMatches(before, uniquify=False, maxMatches=10001)
        if not matches or len(source) != len(target) or before.GetNumBonds() != after.GetNumBonds():
            raise ValueError("MOL2 heavy-atom connectivity changed")
        destinations = (
            {i: sorted({target[m[j]] + 1 for m in matches}) for j, i in enumerate(source)}
            if len(matches) <= 10000
            else {}
        )
    elif (
        original.GetNumAtoms() != prepared.GetNumAtoms()
        or not np.array_equal(
            Chem.GetAdjacencyMatrix(original, useBO=True),
            Chem.GetAdjacencyMatrix(prepared, useBO=True),
        )
        or any(
            a.GetAtomicNum() != b.GetAtomicNum()
            or a.GetFormalCharge() != b.GetFormalCharge()
            or not b.HasProp("_TriposAtomName")
            or a.GetProp("_TriposAtomName") != b.GetProp("_TriposAtomName")
            for a, b in zip(original.GetAtoms(), prepared.GetAtoms(), strict=True)
        )
    ):
        raise ValueError("MOL2 atom identities or order changed during as-is preparation")
    with file.open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["mol2_id", "mol2_name", "element", "possible_prepared_indices", "mapping"])
        for a in original.GetAtoms():
            ids = destinations.get(a.GetIdx(), [])
            status = "unique" if len(ids) == 1 else "ambiguous" if ids else "unassigned"
            rows.writerow(
                [
                    a.GetIdx() + 1,
                    a.GetProp("_TriposAtomName"),
                    a.GetSymbol(),
                    " ".join(map(str, ids)),
                    status,
                ]
            )
