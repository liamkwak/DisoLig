"""Synthetic Coulomb potentials with deliberately different conformer grid sizes."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdMolTransforms

from disolig.charges import BOHR_ANGSTROM, fit_charges, make_grid
from disolig.ensemble import fit_ensemble


@pytest.fixture
def frames() -> tuple:
    mol = Chem.AddHs(Chem.MolFromSmiles("[NH3+]CCO"))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=77) == 0
    # Two different target charge distributions make the optimum depend on
    # the frame weights. The first distribution is also the baseline.
    baseline = np.array([-0.45, 0.15, 0.14, -0.64, 0.41, 0.41, 0.41, 0.01, 0.01, 0.03, 0.03, 0.49])
    xyz, grids, esp, masks = [], [], [], []
    for angle, stride in [(180.0, 1), (60.0, 9)]:
        pose = Chem.Mol(mol)
        rdMolTransforms.SetDihedralDeg(pose.GetConformer(), 0, 1, 2, 3, angle)
        positions = pose.GetConformer().GetPositions()
        grid, held = make_grid(pose)
        grid = grid[::stride]
        target = baseline.copy()
        if angle == 60.0:
            target[[0, 3]] += [0.3, -0.3]
        distance = np.linalg.norm(grid[:, None] - positions, axis=-1)
        xyz.append(positions)
        grids.append(grid)
        masks.append(held[::stride])
        esp.append((BOHR_ANGSTROM / distance) @ target)
    return mol, np.stack(xyz), grids, esp, masks, baseline


def test_equal_weight_optimum_and_conformer_diagnostics(tmp_path: Path, frames: tuple) -> None:
    result = fit_ensemble(tmp_path, *frames)
    json.dumps(result, allow_nan=False)
    mol, xyz, grids, esp, masks, baseline = frames
    q = np.array(result["charges"])
    assert q.sum() == pytest.approx(1.0, abs=1e-12)
    assert q[4] == q[5] == q[6]
    assert q[7] == q[8] and q[9] == q[10]
    assert result["conformer_count"] == 2
    assert result["train_count"] == sum(int((~m).sum()) for m in masks)
    assert result["held_count"] == sum(int(m.sum()) for m in masks)
    # Check stationarity directly: a unit charge transfer from any equivalence
    # class to any other class should have zero first derivative.
    grad = 1e-6 * q / mol.GetNumAtoms()
    mse: dict[str, list[float]] = {}
    for i, info in enumerate(result["per_conformer"]):
        assert info["index"] == i + 1 and info["weight"] == 0.5
        assert info["held_count"] == masks[i].sum()
        dist = np.linalg.norm(grids[i][:, None] - xyz[i], axis=-1)
        design = BOHR_ANGSTROM / dist
        train = design[~masks[i]]
        grad += train.T @ (train @ q - esp[i][~masks[i]]) / (2 * len(train))
        for model, charges in (("", q), ("baseline_", baseline)):
            for split, mask in (("held", masks[i]), ("train", ~masks[i])):
                key = f"{model}{split}_rmse_hartree_per_e"
                error = float(np.mean((design[mask] @ charges - esp[i][mask]) ** 2))
                assert info["metrics"][key] == pytest.approx(error**0.5)
                mse.setdefault(key, []).append(error)
    slopes = [
        grad[0],
        grad[1],
        grad[2],
        grad[3],
        grad[4:7].mean(),
        grad[7:9].mean(),
        grad[9:11].mean(),
        grad[11],
    ]
    np.testing.assert_allclose(slopes, slopes[0], atol=1e-13)
    for key, values in mse.items():
        assert result["metrics"][key] == pytest.approx(np.sqrt(np.mean(values)))
    assert any("did not improve" in message for message in result["warnings"])
    with (tmp_path / "esp_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(grids[0]) + len(grids[1])
    assert (rows[len(grids[0])]["conformer"], rows[len(grids[0])]["point"]) == ("2", "1")


def test_no_leakage_from_other_frames_held_points(tmp_path: Path, frames: tuple) -> None:
    mol, xyz, grids, esp, masks, _ = frames
    original = fit_ensemble(tmp_path, *frames)
    esp[1][masks[1]] += 1.0
    other = tmp_path / "perturbed"
    other.mkdir()
    changed = fit_ensemble(other, mol, xyz, grids, esp, masks)
    np.testing.assert_allclose(changed["charges"], original["charges"], atol=1e-14)
    assert changed["metrics"]["held_rmse_hartree_per_e"] > 0.5


def test_single_frame_uses_supplied_pose_and_original_schema(tmp_path: Path, frames: tuple) -> None:
    mol, xyz, grids, esp, masks, baseline = frames
    pose = Chem.Mol(mol)
    for i, point in enumerate(xyz[0]):
        pose.GetConformer().SetAtomPosition(i, point)
    old = fit_charges(tmp_path, pose, grids[0], esp[0], masks[0], baseline)
    other = tmp_path / "one"
    other.mkdir()
    new = fit_ensemble(other, mol, xyz[:1], grids[:1], esp[:1], masks[:1], baseline)
    assert new == old
    for name in old["files"]:
        assert (tmp_path / name).read_bytes() == (other / name).read_bytes()


@pytest.mark.parametrize("issue", ["length", "misordered", "holdout", "potential"])
def test_rejects_mismatched_second_conformer(tmp_path: Path, frames: tuple, issue: str) -> None:
    _, xyz, grids, esp, masks, _ = frames
    if issue == "length":
        grids.pop()
    elif issue == "misordered":
        xyz[1, [0, 3]] = xyz[1, [3, 0]]
    elif issue == "holdout":
        masks[1][:] = False
    else:
        esp[1][0] = np.nan
    with pytest.raises(ValueError, match="[Cc]onformer"):
        fit_ensemble(tmp_path, *frames)
    assert not list(tmp_path.iterdir())
