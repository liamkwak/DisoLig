"""Read an exact, named CGenFF residue for an isolated ligand benchmark."""

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

import openmm as mm
from openmm import app
from rdkit import Chem

from .charmm import parse_stream
from .ffparam import BASE_FILES, _check_system, build_psf

# A deliberately narrow identity check for saturated, unpatched residues.
# Atom types, partial charges and bonded terms come from the local CHARMM files.
IDENTITIES = {
    "ETOH": "CCO",
    "PROH": "CCCO",
    "BUTA": "CCCC",
    "METE": "CCOC",
    "MEOH": "CO",
    "PRO2": "CC(O)C",
    "DMEE": "COC",
    "DETE": "CCOCC",
    "EAMM": "CC[NH3+]",
}


def _template(text: str, residue: str) -> tuple[dict, int]:
    matches = list(
        re.finditer(
            rf"^RESI[ \t]+{re.escape(residue)}[ \t]+.*?(?=^(?:RESI|PRES|END)\b|\Z)",
            text,
            re.MULTILINE | re.DOTALL | re.IGNORECASE,
        )
    )
    if len(matches) != 1:
        raise ValueError(f"Expected one native CGenFF residue named {residue}")
    records = ["READ RTF CARD APPEND"]
    for line in matches[0].group().splitlines():
        words = line.partition("!")[0].upper().split()
        if not words or words[0] in {"GROUP", "IC", "DONO", "ACCE"}:
            continue
        if words == ["PATC", "FIRS", "NONE", "LAST", "NONE"]:
            continue
        if words[0] == "RESI":
            words[1] = "LIG"
        elif words[0] not in {"ATOM", "BOND"}:
            raise ValueError(f"Unsupported {residue} topology directive: {words[0]}")
        records.append(" ".join(words))
    records.extend(["END", "READ PARAM CARD FLEX APPEND", "END"])
    return parse_stream("\n".join(records)), text.count("\n", 0, matches[0].start()) + 1


def _map_atoms(mol: Chem.Mol, template: dict, params: app.CharmmParameterSet) -> tuple[list, int]:
    """Enumerate every isomorphism. Accept only invariant per-atom parameters."""
    graph = Chem.RWMol()
    indices = {}
    for name, kind in template["types"].items():
        atom = Chem.Atom(params.atom_types_str[kind].atomic_number)
        atom.SetNoImplicit(True)
        # Ethylammonium is the only supported nitrogen compound.
        if atom.GetAtomicNum() == 7:
            atom.SetFormalCharge(1)
        indices[name] = graph.AddAtom(atom)
    for a, b in template["bonds"]:
        graph.AddBond(indices[a], indices[b], Chem.BondType.SINGLE)
    Chem.SanitizeMol(graph)
    if (
        graph.GetNumAtoms() != mol.GetNumAtoms()
        or graph.GetNumBonds() != mol.GetNumBonds()
        or Chem.MolToSmiles(graph) != Chem.MolToSmiles(mol)
    ):
        raise ValueError("CGenFF template does not match the explicit ligand graph")
    matches = mol.GetSubstructMatches(graph, uniquify=False, useChirality=True, maxMatches=10000)
    if not matches or len(matches) >= 10000:
        raise ValueError("Cannot exhaustively verify CGenFF atom mappings")
    assignments = []
    for match in matches:
        order = [""] * mol.GetNumAtoms()
        for name, index in zip(indices, match, strict=True):
            order[index] = name
        assignments.append(order)
    for alternatives in zip(*assignments, strict=True):
        labels = {(template["types"][n], template["charges"][n]) for n in alternatives}
        if len(labels) != 1:
            raise ValueError("Equivalent atom mappings vary in CGenFF charge or atom type")
    return min(assignments), len(assignments)


def build_reference(folder: Path, mol: Chem.Mol, toppar: Path, residue: str) -> dict:
    """Build a gas-phase reference from the native residue, in prepared atom order."""
    residue = residue.upper()
    if residue not in IDENTITIES:
        raise ValueError(f"Unsupported CGenFF benchmark residue {residue}")
    reference = Chem.MolFromSmiles(IDENTITIES[residue])
    if Chem.MolToSmiles(Chem.RemoveHs(mol)) != Chem.MolToSmiles(reference):
        raise ValueError(f"Expected {IDENTITIES[residue]} for CGenFF {residue}")
    rtf = (toppar / "top_all36_cgenff.rtf").read_text()
    prm = (toppar / "par_all36_cgenff.prm").read_text()
    versions = [re.search(r"General Force Field v\.\s*([\d.]+)", s[:1024]) for s in (rtf, prm)]
    if not versions[0] or not versions[1] or versions[0][1] != versions[1][1]:
        raise ValueError("Need matching CGenFF RTF and PRM versions")
    template, line = _template(rtf, residue)
    if not math.isclose(template["residue_charge"], Chem.GetFormalCharge(mol), abs_tol=1e-6):
        raise ValueError(f"CGenFF {residue} charge differs from the ligand formal charge")
    # Read protein, nucleic acid and carbohydrate files before CGenFF for NBFIX.
    files = [toppar / name for name in BASE_FILES]
    params = app.CharmmParameterSet(*(str(f) for f in files))
    names, multiplicity = _map_atoms(mol, template, params)
    types, charges = template["types"], template["charges"]
    ordered = ["READ RTF CARD APPEND", f"RESI LIG {template['residue_charge']}"]
    ordered.extend(f"ATOM {n} {types[n]} {charges[n]}" for n in names)
    ordered.extend("BOND " + " ".join(sorted(pair)) for pair in template["bonds"])
    ordered.extend(["END", "READ PARAM CARD FLEX APPEND", "END"])
    # The temporary stream carries topology only. All MM parameters come from
    # the original base files. No CGenFF executable or assignment by analogy.
    with tempfile.TemporaryDirectory() as tmp:
        stream = Path(tmp) / "LIG.str"
        stream.write_text("\n".join(ordered))
        psf = app.CharmmPsfFile(str(build_psf(Path(tmp), stream, toppar)))
    if [a.name for a in psf.atom_list] != names or {
        frozenset((b.atom1.idx, b.atom2.idx)) for b in psf.bond_list
    } != {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}:
        raise ValueError("Mapped PSF differs from input atom order or connectivity")
    system = psf.createSystem(
        params, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
    )
    xml = mm.XmlSerializer.serialize(system)
    _check_system(mm.XmlSerializer.deserialize(xml), psf)
    info = {
        "force_field": f"CGenFF {versions[0][1]} native template",
        "residue": residue,
        "rtf_line": line,
        "input_smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "atom_names": names,
        "atom_types": [types[n] for n in names],
        "charges_e": [charges[n] for n in names],
        "net_charge_e": math.fsum(charges.values()),
        "equivalent_mappings": multiplicity,
        "mapping": "Lexicographically first atom name sequence after checking type and charge invariance.",
        "base_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "system_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "openmm": mm.__version__,
        "cgenff_program_invoked": False,
        "files": ["system.xml", "reference.json"],
    }
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "system.xml").write_text(xml)
    (folder / "reference.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info
