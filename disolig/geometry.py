"""Prepare a single explicit chemical state, with a stable atom index convention."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers, rdMolDescriptors

from .mol2 import read_mol2
from .protonation import predict_state


def check_graph(mol: Chem.Mol) -> None:
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Provide one connected molecule, with salts and solvent removed")
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        raise ValueError("Expected an organic ligand containing carbon")
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}:
            raise ValueError(f"Unsupported element {atom.GetSymbol()}")
        if atom.GetNumRadicalElectrons() or atom.GetIsotope():
            raise ValueError("Only closed-shell, unlabeled molecules are supported")
        if atom.GetAtomMapNum():
            raise ValueError("Remove atom map labels before preparation")
    if mol.GetStereoGroups():
        raise ValueError("Specify a single stereoisomer without enhanced stereo groups")
    for item in Chem.FindPotentialStereo(mol):
        if item.specified != Chem.StereoSpecified.Specified:
            raise ValueError(
                f"Unspecified stereochemistry at {item.type} index {item.centeredOn + 1}. "
                "Provide an isomeric SMILES or a defined SDF."
            )


def read_input(smiles: str | None, sdf: Path | None, mol2: Path | None = None) -> Chem.Mol:
    if sum(value is not None for value in (smiles, sdf, mol2)) != 1:
        raise ValueError("Supply exactly one SMILES, SDF or MOL2")
    if mol2 is not None:
        mol = read_mol2(mol2)
    elif sdf is not None:
        reader = Chem.SDMolSupplier(str(sdf), removeHs=False)
        if len(reader) != 1:
            raise ValueError("Supply an SDF with exactly one molecule")
        mol = reader[0]
    else:
        if any(ch.isspace() for ch in (smiles or "")):
            raise ValueError("Provide a SMILES string without a name or whitespace")
        mol = Chem.MolFromSmiles(smiles or "")
    check_graph(mol)
    return mol


def check_geometry(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    """Reject gross bond changes, atomic overlaps and loss of specified stereochemistry."""
    if xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected one finite Cartesian position per atom")
    copy = Chem.Mol(mol)
    conf = copy.GetConformer()
    for index, point in enumerate(xyz):
        conf.SetAtomPosition(index, point)
    radii = np.array(
        [Chem.GetPeriodicTable().GetRcovalent(a.GetAtomicNum()) for a in mol.GetAtoms()]
    )
    i, j = np.triu_indices(len(radii), 1)
    ratios = np.linalg.norm(xyz[i] - xyz[j], axis=1) / (radii[i] + radii[j])
    bonded = Chem.GetAdjacencyMatrix(mol)[i, j].astype(bool)
    if (
        np.any(ratios[bonded] > 1.35)
        or np.any(ratios[bonded] < 0.65)
        or np.any(ratios[~bonded] < 1.1)
    ):
        raise ValueError("Possible broken bond, proton transfer or atomic overlap in 3D structure")
    # Discard inferred stereo at initially achiral sites (e.g. invertible nitrogen).
    Chem.AssignStereochemistryFrom3D(copy, replaceExistingTags=True)
    for atom in mol.GetAtoms():
        if (
            atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            and atom.GetChiralTag() != copy.GetAtomWithIdx(atom.GetIdx()).GetChiralTag()
        ):
            raise ValueError("3D coordinates changed the specified atom stereochemistry")
    if not copy.HasSubstructMatch(mol, useChirality=True):
        raise ValueError("3D coordinates changed the specified stereochemistry")
    # Return the requested bond and stereo annotations with the checked coordinates.
    result = Chem.Mol(mol)
    result.RemoveAllConformers()
    result.AddConformer(conf, assignId=True)
    return result


def embed(mol: Chem.Mol, count: int, seed: int) -> tuple[Chem.Mol, dict]:
    mol = Chem.AddHs(mol)
    # RDKit exposes writable numeric properties that some releases mistype as EmbedParameters.
    settings: Any = rdDistGeom.ETKDGv3()
    settings.randomSeed = seed
    settings.numThreads = 1
    settings.pruneRmsThresh = 0.25
    ids = list(rdDistGeom.EmbedMultipleConfs(mol, numConfs=count, params=settings))
    if not ids or not rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
        raise ValueError(
            "ETKDG embedding failed or MMFF parameters unavailable. Try a 3D SDF with --as-is."
        )
    optimized = Chem.Mol(mol)
    scores = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(
        optimized, numThreads=1, maxIters=1000, mmffVariant="MMFF94s"
    )
    candidates = [
        (energy, idx)
        for idx, (status, energy) in zip(ids, scores, strict=True)
        if status == 0 and np.isfinite(energy)
    ]
    if not candidates:
        raise ValueError("No MMFF94s conformer converged")
    energy, best = min(candidates)
    coords = optimized.GetConformer(best).GetPositions()
    # Reset to one conformer before checking coordinates.
    conf = mol.GetConformer(best)
    one = Chem.Mol(mol)
    one.RemoveAllConformers()
    one.AddConformer(conf, assignId=True)
    return check_geometry(one, coords), {
        "method": "ETKDGv3 / MMFF94s",
        "seed": seed,
        "requested": count,
        "embedded": len(ids),
        "converged": len(candidates),
        "selected_mmff_energy_kcal_mol": energy,
    }


def prepare(
    workdir: Path,
    original: Chem.Mol,
    *,
    ph: float | None,
    expected: int | None,
    count: int,
    seed: int,
) -> tuple[Chem.Mol, dict]:
    smi = Chem.MolToSmiles(Chem.RemoveHs(original))
    if ph is not None:
        state = predict_state(workdir, smi, ph)
        selected = Chem.MolFromSmiles(state["smiles"])
        check_graph(selected)
    else:
        selected = original
        state = {
            "method": "as-is",
            "smiles": smi,
            "charge": Chem.GetFormalCharge(selected),
            "warnings": [],
        }
    if expected is not None and state["charge"] != expected:
        raise ValueError(
            f"Selected charge {state['charge']} disagrees with --expected-charge {expected}"
        )
    have_3d = original.GetNumConformers() and original.GetConformer().Is3D()
    if ph is None and have_3d:
        mol = Chem.AddHs(original, addCoords=True)
        mol = check_geometry(mol, mol.GetConformer().GetPositions())
        geometry = {
            "method": "input 3D MOL2"
            if original.GetAtomWithIdx(0).HasProp("_TriposAtomName")
            else "input 3D SDF with missing hydrogens added"
        }
    else:
        mol, geometry = embed(selected, count, seed)
        if have_3d:
            state["warnings"].append(
                "pH mode rebuilt the coordinates. Review the new atom indices."
            )
    mol.SetProp("_Name", "LIG")
    write_structure(workdir, mol)
    return mol, {
        "input_smiles": smi,
        "state": state,
        "geometry": geometry,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "atom_count": mol.GetNumAtoms(),
        "charge": Chem.GetFormalCharge(mol),
        "multiplicity": 1,
    }


def write_structure(workdir: Path, mol: Chem.Mol) -> None:
    (workdir / "ligand.sdf").write_text(Chem.MolToMolBlock(mol) + "$$$$\n")
    (workdir / "ligand.xyz").write_text(Chem.MolToXYZBlock(mol, precision=10))
    with (workdir / "atoms.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "element", "formal_charge", "neighbors", "x_A", "y_A", "z_A"])
        for a, point in zip(mol.GetAtoms(), mol.GetConformer().GetPositions(), strict=True):
            writer.writerow(
                [
                    a.GetIdx() + 1,
                    a.GetSymbol(),
                    a.GetFormalCharge(),
                    " ".join(str(b.GetIdx() + 1) for b in a.GetNeighbors()),
                    *point,
                ]
            )
