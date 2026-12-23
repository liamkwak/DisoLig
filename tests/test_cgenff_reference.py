"""Reference template tests. Supply DISOLIG_TEST_TOPPAR for local CGenFF tests."""

import os
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import app
from rdkit import Chem

from disolig.cgenff_reference import _map_atoms, build_reference
from disolig.geometry import embed
from disolig.mechanics import _energies


def test_ambiguous_symmetric_hydrogen_charges_are_rejected(tmp_path: Path) -> None:
    # An artificial methane with different charges on two equivalent hydrogens.
    rtf = tmp_path / "synthetic.rtf"
    rtf.write_text("MASS 1 CX 12.011 C\nMASS 2 HX 1.008 H\n")
    params = app.CharmmParameterSet(str(rtf))
    template = {
        "types": {"A": "CX", "B": "HX", "C": "HX", "D": "HX", "E": "HX"},
        "bonds": [("A", h) for h in "BCDE"],
        "charges": {"A": 0, "B": 0.1, "C": -0.1, "D": 0, "E": 0},
    }
    with pytest.raises(ValueError, match="Equivalent atom mappings"):
        _map_atoms(Chem.AddHs(Chem.MolFromSmiles("C")), template, params)


def test_same_formula_wrong_connectivity(tmp_path: Path) -> None:
    ether = Chem.AddHs(Chem.MolFromSmiles("COC"))
    with pytest.raises(ValueError, match="Expected CCO"):
        build_reference(tmp_path / "reject", ether, tmp_path, "ETOH")


@pytest.mark.skipif(not os.getenv("DISOLIG_TEST_TOPPAR"), reason="Needs local CHARMM base files")
@pytest.mark.parametrize(
    "residue,smiles", [("ETOH", "CCO"), ("BUTA", "CCCC"), ("PROH", "CCCO"), ("METE", "CCOC")]
)
def test_native_energy_invariant_under_atom_reordering(
    tmp_path: Path, residue: str, smiles: str
) -> None:
    toppar = Path(os.environ["DISOLIG_TEST_TOPPAR"])
    mol, _ = embed(Chem.MolFromSmiles(smiles), 2, 19)
    reversed_mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    energies = []
    assignments = []
    for directory, ligand in (("original", mol), ("reversed", reversed_mol)):
        folder = tmp_path / directory
        info = build_reference(folder, ligand, toppar, residue)
        assignments.append(info["charges_e"])
        system = mm.XmlSerializer.deserialize((folder / "system.xml").read_text())
        energies.append(_energies(system, np.array([ligand.GetConformer().GetPositions()])))
    assert assignments[0] == assignments[1][::-1]
    np.testing.assert_allclose(energies[0], energies[1], atol=1e-8, rtol=0)
