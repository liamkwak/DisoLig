import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from disolig.charges import BOHR_ANGSTROM
from disolig.cli import main
from disolig.conformers import select_poses
from disolig.curvature import checked_curvature, internal_basis
from disolig.geometry import embed, read_input
from disolig.mechanics import HARTREE_TO_KCAL_MOL


def test_dry_combined_preserves_order_and_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISOLIG_PSI4_PYTHON", str(tmp_path / "absent"))
    folder = tmp_path / "planned"
    assert (
        main(
            [
                "--smiles",
                "CCO",
                "--as-is",
                "--ff",
                "openff",
                "--fit-bonded",
                "--esp-conformers",
                "3",
                "--conformers",
                "40",
                "--dry-run",
                "--out",
                str(folder),
            ]
        )
        == 0
    )
    esp = json.loads((folder / "psi4/esp/request.json").read_text())
    hess = json.loads((folder / "psi4/hessian/request.json").read_text())
    assert len(esp["positions_angstrom"]) == 3
    assert esp["positions_angstrom"][0] == hess["positions_angstrom"][0]
    assert hess["elements"] == esp["elements"] and hess["task"] == "hessian"
    poses = Chem.SDMolSupplier(str(folder / "psi4/esp/conformers.sdf"), removeHs=False)
    assert len(poses) == 3
    for pose, xyz, grid, held in zip(
        poses, esp["positions_angstrom"], esp["grids_angstrom"], esp["held_out"], strict=True
    ):
        np.testing.assert_allclose(pose.GetConformer().GetPositions(), xyz, atol=1e-4, rtol=0)
        assert len(grid) == len(held) > sum(held) > 0
    assert not list(folder.rglob("*.xml"))


def test_rigid_molecule_cannot_fill_ensemble_by_relabeling_hydrogens() -> None:
    mol, _ = embed(read_input("CO", None), 8, 193)
    with pytest.raises(ValueError, match="only 1 distinct"):
        select_poses(mol, 2, 10, 193)


@pytest.mark.parametrize(
    "flags",
    [
        ["--ff", "openff", "--esp-conformers", "0"],
        ["--ff", "gaff2", "--fit-bonded", "--qm-engine", "orca"],
        ["--ff", "gaff2", "--fit-bonded", "--fit-charges"],
        ["--ff", "openff", "--fit-bonded", "--qm-opt"],
        ["--ff", "cgenff", "--fit-bonded"],
    ],
)
def test_no_implicit_substitution_or_conflicting_baseline(tmp_path: Path, flags: list[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--smiles", "CCO", "--as-is", "--out", str(tmp_path / "job"), *flags])
    assert not (tmp_path / "job").exists()


def test_rigid_projection_units_and_saddle_screen() -> None:
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    basis = internal_basis(xyz)
    assert basis.shape == (9, 3)
    np.testing.assert_allclose(basis.T @ np.tile([1.0, -2.0, 3.0], 3), 0.0, atol=1e-14)
    np.testing.assert_allclose(basis.T @ np.cross(xyz, [1.0, 2.0, 3.0]).ravel(), 0.0, atol=1e-14)
    hessian = (basis * [0.1, 0.2, 0.4]) @ basis.T
    frame = {
        "positions_angstrom": xyz,
        "hessian_hartree_per_bohr2": hessian,
        "gradient_hartree_per_bohr": np.full_like(xyz, 1e-6),
    }
    data = checked_curvature(frame, BOHR_ANGSTROM)
    np.testing.assert_allclose(
        data.hessian, hessian * HARTREE_TO_KCAL_MOL / BOHR_ANGSTROM**2, atol=1e-12
    )
    np.testing.assert_allclose(data.gradient, 1e-6 * HARTREE_TO_KCAL_MOL / BOHR_ANGSTROM)
    with pytest.raises(ValueError, match="stationary"):
        checked_curvature({**frame, "gradient_hartree_per_bohr": np.ones_like(xyz)}, BOHR_ANGSTROM)
    with pytest.raises(ValueError, match="curvature"):
        checked_curvature(
            {
                **frame,
                "hessian_hartree_per_bohr2": hessian - 0.2 * np.outer(basis[:, 0], basis[:, 0]),
            },
            BOHR_ANGSTROM,
        )
    with pytest.raises(ValueError, match="Hessian"):
        checked_curvature({**frame, "hessian_hartree_per_bohr2": np.triu(hessian)}, BOHR_ANGSTROM)
