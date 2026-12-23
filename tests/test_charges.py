"""Synthetic electrostatic targets for numerical and chemical consistency tests."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from disolig.charges import _groups, fit_charges, make_grid


def _molecule(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=92) == 0
    return mol


def test_grid_is_exposed_and_follows_molecular_translation() -> None:
    mol = _molecule("CCO")
    grid, held = make_grid(mol)
    assert held.dtype == bool
    assert len(np.unique(grid, axis=0)) == len(grid)
    conf = mol.GetConformer()
    xyz = conf.GetPositions()
    radius = np.array([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    distance = np.linalg.norm(grid[:, None] - xyz, axis=-1)
    relative = (distance / radius).min(axis=1)
    np.testing.assert_allclose(relative[held], 1.7, atol=1e-10)
    assert set(np.round(relative[~held], 9)) == {1.4, 1.6, 1.8}
    shift = np.array([14.5, -3.1, 2.7])
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point + shift)
    translated, split = make_grid(mol)
    np.testing.assert_array_equal(held, split)
    np.testing.assert_allclose(translated, grid + shift, atol=1e-12)


def test_acetate_constrained_fit_and_optimality(tmp_path: Path) -> None:
    mol = _molecule("CC(=O)[O-]")
    grid, held = make_grid(mol)
    # Deliberately synthetic charges, with tied carboxylate and methyl groups.
    truth = np.array([-0.2, 0.6, -0.7, -0.7, 0.0, 0.0, 0.0])
    xyz = mol.GetConformer().GetPositions()
    distances_bohr = np.linalg.norm((grid[:, None] - xyz) / 0.529177210544, axis=-1)
    esp = (truth / distances_bohr).sum(axis=1)
    fit = fit_charges(tmp_path, mol, grid, esp, held, np.full(7, -1 / 7))
    json.dumps(fit, allow_nan=False)
    q = np.array(fit["charges"])
    assert q.sum() == pytest.approx(-1.0, abs=1e-12)
    assert q[2] == q[3]
    assert q[4] == q[5] == q[6]
    np.testing.assert_allclose(q, truth, atol=0.015)
    assert fit["train_count"] == (~held).sum()
    assert fit["held_count"] == held.sum()
    scores = fit["metrics"]
    assert scores["held_rmse_hartree_per_e"] < 5e-5
    assert scores["held_rmse_hartree_per_e"] < scores["baseline_held_rmse_hartree_per_e"]
    # Constrained optimum: moving one unit of total charge between any two
    # groups has zero first derivative, even after including the restraint.
    a = 1 / distances_bohr[~held]
    gradient = a.T @ (a @ q - esp[~held]) / len(a) + 1e-6 * q / len(q)
    slopes = np.array([gradient[0], gradient[1], gradient[2:4].mean(), gradient[4:].mean()])
    np.testing.assert_allclose(slopes, slopes[0], atol=1e-13)
    with (tmp_path / "charges.csv").open() as f:
        assert [float(row["charge_e"]) for row in csv.DictReader(f)] == q.tolist()
    with (tmp_path / "esp_predictions.csv").open() as f:
        errors = [
            float(row["residual_hartree_per_e"])
            for row in csv.DictReader(f)
            if row["split"] == "held"
        ]
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(scores["held_rmse_hartree_per_e"])


def test_held_values_and_baseline_have_no_influence_on_fit(tmp_path: Path) -> None:
    mol = _molecule("CO")
    grid, held = make_grid(mol)
    esp = np.linspace(-0.02, 0.03, len(grid))
    a = fit_charges(tmp_path, mol, grid, esp, held)
    other = tmp_path / "other"
    other.mkdir()
    esp[held] += 1
    b = fit_charges(other, mol, grid, esp, held, np.array([0, -1, 0, 0, 0, 1]))
    np.testing.assert_allclose(a["charges"], b["charges"], atol=1e-14)
    assert b["metrics"]["held_rmse_hartree_per_e"] > a["metrics"]["held_rmse_hartree_per_e"]


@pytest.mark.parametrize(
    "smiles, left, right, tied",
    [
        ("CC(=O)O", 2, 3, False),
        ("C[N+](=O)[O-]", 2, 3, True),
        ("CP(=O)([O-])O", 2, 3, True),
        ("CP(=O)([O-])O", 3, 4, False),
        ("CC(=[NH2+])N", 2, 3, True),
        ("CC(=[NH2+])NC", 2, 3, False),
        ("CC(=[NH2+])N[2H]", 2, 3, False),
        ("C[C@](F)(Cl)C(=O)[18O-]", 5, 6, False),
    ],
)
def test_local_resonance_classes(smiles: str, left: int, right: int, tied: bool) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    original = Chem.MolToSmiles(mol)
    groups = _groups(mol)
    assert (groups[left] == groups[right]) == tied
    assert Chem.MolToSmiles(mol) == original


@pytest.mark.parametrize("issue", ["missing", "bad", "leak", "nucleus", "rank", "baseline"])
def test_invalid_inputs_emit_no_candidate(tmp_path: Path, issue: str) -> None:
    mol = _molecule("CO")
    grid, held = make_grid(mol)
    esp = np.zeros(len(grid))
    baseline = None
    if issue == "missing":
        held[:] = False
    elif issue == "bad":
        esp[-1] = np.nan
    elif issue == "leak":
        grid[-1] = grid[0]
    elif issue == "nucleus":
        grid[0] = mol.GetConformer().GetPositions()[0]
    elif issue == "rank":
        held[1:] = True
    else:
        baseline = np.ones(mol.GetNumAtoms())
    with pytest.raises(ValueError):
        fit_charges(tmp_path, mol, grid, esp, held, baseline)
    assert not (tmp_path / "charges.csv").exists()
