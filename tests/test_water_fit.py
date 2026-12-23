"""Independent OpenMM cross-checks on synthetic ligand–water scans."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from rdkit import Chem
from scipy.optimize import minimize_scalar

from disolig.geometry import embed, read_input
from disolig.water_fit import _evaluate, _parameters, _Radial, fit_water
from disolig.water_models import MODELS

_BASE = np.array([0.15, -0.65, 0.04, 0.04, 0.04, 0.38])
_GOAL = np.array([0.20, -0.78, 0.04, 0.04, 0.04, 0.46])


def _fixture() -> tuple[Chem.Mol, mm.System, list[dict]]:
    mol, _ = embed(read_input("CO", None), 3, 193)
    system = mm.System()
    nb = mm.NonbondedForce()
    for a, q, sigma, epsilon in zip(
        mol.GetAtoms(),
        _BASE,
        [3.5, 3.1, 2.5, 2.5, 2.5, 0],
        [0.11, 0.17, 0.02, 0.02, 0.02, 0],
        strict=True,
    ):
        system.addParticle(a.GetMass())
        nb.addParticle(q, sigma * unit.angstrom, epsilon * unit.kilocalories_per_mole)
    system.addForce(nb)
    system.addForce(mm.CustomTorsionForce("0"))
    system.addForce(mm.HarmonicBondForce())
    system.addForce(mm.HarmonicBondForce())
    xyz = mol.GetConformer().GetPositions()
    oh, oc = xyz[-1] - xyz[1], xyz[0] - xyz[1]
    normal = np.cross(oc, oh)
    normal /= np.linalg.norm(normal)
    targets = []
    for role, vector in (("donor", oh), ("acceptor", -oc - oh)):
        axis = vector / np.linalg.norm(vector)
        oxygen = xyz[1] + 2.8 * axis
        if role == "donor":
            h1, h2 = 0.6 * axis + 0.76 * normal, 0.6 * axis - 0.76 * normal
        else:
            h1, h2 = -0.96 * axis, 0.24 * axis + 0.93 * normal
        water = np.array([oxygen, oxygen + h1, oxygen + h2])
        targets.append(
            {
                "id": f"methanol_{role}",
                "role": role,
                "atom_index": 1,
                "ligand_xyz_A": xyz,
                "water_xyz_A": water,
                "energy_kcal_mol": -5.0,
            }
        )
    return mol, system, targets


def _reference(
    system: mm.System, target: dict, model: str, charges: np.ndarray
) -> tuple[float, float]:
    """OpenMM sum of cross interactions only, minimized without analytic forces."""
    water = MODELS[model]
    n = len(charges)
    nb = mm.NonbondedForce()
    original = system.getForce(0)
    for i, q in enumerate(charges):
        _, sigma, epsilon = original.getParticleParameters(i)
        nb.addParticle(q, sigma, epsilon)
    for q, sigma, epsilon in zip(
        water.charges_e, water.sigma_A, water.epsilon_kcal_mol, strict=True
    ):
        nb.addParticle(q, sigma * unit.angstrom, epsilon * unit.kilocalories_per_mole)
    for fragment in (range(n), range(n, nb.getNumParticles())):
        for a, b in itertools.combinations(fragment, 2):
            nb.addException(a, b, 0.0, 1.0, 0.0)
    pair = mm.System()
    for _ in range(nb.getNumParticles()):
        pair.addParticle(1.0)
    pair.addForce(nb)
    ctx = mm.Context(pair, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    sites = water.sites(target["water_xyz_A"])
    ligand = target["ligand_xyz_A"]
    axis = sites[0] - ligand[target["atom_index"]]
    distance = np.linalg.norm(axis)

    def energy(radius: float) -> float:
        changed = sites + (radius / distance - 1) * axis
        ctx.setPositions(np.vstack([ligand, changed]) * unit.angstrom)
        value = ctx.getState(getEnergy=True).getPotentialEnergy()
        return value.value_in_unit(unit.kilocalories_per_mole)

    result = minimize_scalar(energy, bounds=(2.0, 4.5), method="bounded", options={"xatol": 1e-10})
    assert result.success and 2.01 < result.x < 4.49
    return result.fun, result.x


def _set_targets(system: mm.System, targets: list[dict], model: str, q: np.ndarray) -> None:
    for target in targets:
        e, r = _reference(system, target, model, q)
        target["energy_kcal_mol"] = e
        axis = target["water_xyz_A"][0] - target["ligand_xyz_A"][target["atom_index"]]
        target["water_xyz_A"] += (r / np.linalg.norm(axis) - 1) * axis


@pytest.mark.parametrize("model", sorted(MODELS))
def test_relaxed_interactions_against_openmm_and_charge_gradient(model: str) -> None:
    mol, system, targets = _fixture()
    baseline, sigma, epsilon = _parameters(mol, system)
    scans = [_Radial(t, mol, model, sigma, epsilon) for t in targets]
    _, analytic, minima = _evaluate(scans, _GOAL, baseline)
    for target, minimum in zip(targets, minima, strict=True):
        e, r = _reference(system, target, model, _GOAL)
        assert minimum.energy == pytest.approx(e, abs=1e-7)
        assert minimum.distance == pytest.approx(r, abs=1e-6)
    for i, step in enumerate(np.eye(len(_GOAL)) * 1e-5):
        hi = _evaluate(scans, _GOAL + step, baseline)[0]
        lo = _evaluate(scans, _GOAL - step, baseline)[0]
        assert analytic[i] == pytest.approx((hi - lo) / 2e-5, rel=1e-6, abs=1e-6)


def test_distinct_model_fits_have_common_charge_vector_and_audit(tmp_path: Path) -> None:
    mol, system, targets = _fixture()
    _set_targets(system, targets, "tip3p", _GOAL)
    original = mm.XmlSerializer.serialize(system)
    vectors = []
    for model in ("tip3p", "opc", "opc3-b"):
        folder = tmp_path / model
        report, q = fit_water(folder, mol, system, targets, model)
        assert report == json.loads((folder / "fit.json").read_text())
        assert report["status"] == "review_required", report["warnings"]
        assert sum(q) == pytest.approx(0, abs=1e-9)
        assert q[2] == q[3] == q[4]
        assert np.max(abs(q - _BASE)) <= 0.25
        scores = report["metrics"]
        assert scores["candidate_objective"] < scores["baseline_objective"]
        with (folder / "charges.csv").open() as handle:
            np.testing.assert_array_equal(
                [float(row["charge_e"]) for row in csv.DictReader(handle)], q
            )
        with (folder / "interactions.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert [r["role"] for r in rows] == ["donor", "acceptor"]
        for target, row in zip(targets, rows, strict=True):
            e, r = _reference(system, target, model, q)
            assert float(row["candidate_energy_kcal_mol"]) == pytest.approx(e, abs=1e-7)
            assert float(row["candidate_distance_A"]) == pytest.approx(r, abs=1e-6)
        vectors.append(q)
    assert not np.allclose(vectors[0], vectors[1])
    assert not np.allclose(vectors[1], vectors[2])
    assert original == mm.XmlSerializer.serialize(system)


def test_reject_no_gain_and_infeasible_symmetry_bounds(tmp_path: Path) -> None:
    mol, system, targets = _fixture()
    _set_targets(system, targets, "opc", _BASE)
    report, _ = fit_water(tmp_path / "perfect", mol, system, targets, "opc")
    assert report["status"] == "rejected"
    assert report["metrics"]["baseline_objective"] < 1e-10
    nb = system.getForce(0)
    for i, delta in ((2, 0.4), (3, -0.4)):
        _, sigma, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, _BASE[i] + delta, sigma, eps)
    report, _ = fit_water(tmp_path / "infeasible", mol, system, targets, "opc")
    assert report["status"] == "rejected"
    assert "infeasible" in report["warnings"][-1]
    assert not (tmp_path / "infeasible/charges.csv").exists()


def test_reject_ambiguous_targets_and_unsupported_mixing(tmp_path: Path) -> None:
    mol, system, targets = _fixture()
    with pytest.raises(ValueError, match="unique"):
        fit_water(tmp_path, mol, system, targets * 2, "tip3p")
    with pytest.raises(ValueError, match="heavy atom"):
        fit_water(tmp_path, mol, system, [{**targets[0], "atom_index": 5}], "tip3p")
    with pytest.raises(ValueError, match="distances differ"):
        fit_water(tmp_path, mol, system, [{**targets[0], "distance_A": 3.2}], "tip3p")
    system.addForce(mm.CustomNonbondedForce("0"))
    with pytest.raises(ValueError, match="NBFIX"):
        fit_water(tmp_path, mol, system, targets, "tip3p")
