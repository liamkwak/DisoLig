import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from disolig.cli import main
from disolig.geometry import check_geometry, embed, read_input
from disolig.qm import torsion_indices


@pytest.mark.parametrize("smiles", ["CC.[Na+]", "[CH3]", "C[13CH3]", "C[Fe]", "CC(F)Cl", "CC=CC"])
def test_unsupported_or_undefined_input(smiles: str) -> None:
    with pytest.raises(ValueError):
        read_input(smiles, None)


def test_3d_stereo_and_clash() -> None:
    mol, _ = embed(read_input("C[C@H](O)F", None), 4, 415)
    positions = mol.GetConformer().GetPositions()
    with pytest.raises(ValueError, match="stereochemistry"):
        check_geometry(mol, -positions)
    positions[1] = positions[0]
    with pytest.raises(ValueError, match="overlap"):
        check_geometry(mol, positions)


def test_pose_and_protonation_preserved_in_sdf_mode(tmp_path: Path) -> None:
    mol, _ = embed(read_input("C[C@H]([NH3+])C(=O)[O-]", None), 3, 712)
    path = tmp_path / "lig.sdf"
    path.write_text(Chem.MolToMolBlock(mol) + "$$$$\n")
    out = tmp_path / "results"
    assert main(["--sdf", str(path), "--as-is", "--out", str(out), "--ff", "none"]) == 0
    prepared = read_input(None, out / "ligand.sdf")
    assert Chem.MolToSmiles(prepared) == Chem.MolToSmiles(mol)
    assert np.allclose(
        prepared.GetConformer().GetPositions(), mol.GetConformer().GetPositions(), atol=0.0001
    )
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="exactly one"):
        read_input(None, path)


def test_plan_includes_amber_charmm_and_numbered_orca_input(tmp_path: Path) -> None:
    out = tmp_path / "space in path"
    args = [
        "--smiles",
        "CCO",
        "--as-is",
        "--ff",
        "both",
        "--dry-run",
        "--qm-engine",
        "orca",
        "--torsion",
        "1",
        "2",
        "3",
        "9",
        "--out",
        str(out),
    ]
    assert main(args) == 0
    before = (out / "manifest.json").read_text()
    report = json.loads(before)
    assert report["status"] == report["orca"]["status"] == "planned"
    assert "D 0 1 2 8 = -180" in (out / "orca" / "scan.inp").read_text()
    assert (out / "cgenff" / "LIG.mol2").is_file()
    assert (out / "gaff2" / "commands.json").is_file()
    assert not (out / "gaff2" / "ligand.prmtop").exists()
    assert main(args) == 1
    assert (out / "manifest.json").read_text() == before


def test_wrong_expected_charge_blocks_parameterization(tmp_path: Path) -> None:
    out = tmp_path / "wrong"
    assert (
        main(["--smiles", "CC[NH3+]", "--as-is", "--expected-charge", "0", "--out", str(out)]) == 1
    )
    assert not (out / "gaff2").exists()
    report = json.loads((out / "manifest.json").read_text())
    assert report["status"] == "failed" and "Selected charge 1" in report["error"]


@pytest.mark.parametrize(
    "smiles,atoms",
    [
        ("C1CCCCC1", [1, 2, 3, 4]),
        ("CCO", [1, 2, 3, 10]),
        ("CCO", [1, 3, 2, 4]),
        ("CCO", [4, 1, 2, 3]),
        ("C/C=C/C", [1, 2, 3, 4]),
    ],
)
def test_invalid_or_symmetry_breaking_scan(smiles: str, atoms: list[int]) -> None:
    with pytest.raises(ValueError):
        torsion_indices(Chem.AddHs(read_input(smiles, None)), atoms)
