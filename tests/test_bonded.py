import csv
import json
import math
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from rdkit import Chem

from disolig.bonded import DISPLACEMENT, _groups, _response, fit_bonded
from disolig.mechanics import KCAL


def _fixture() -> tuple[Chem.Mol, mm.System, np.ndarray, np.ndarray]:
    """Synthetic bent triatomic, with an independent analytical target Hessian."""
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    conf = Chem.Conformer(3)
    system = mm.System()
    for i, atom in enumerate(mol.GetAtoms()):
        conf.SetAtomPosition(i, xyz[i])
        system.addParticle(atom.GetMass())
    mol.AddConformer(conf)
    stretch = mm.HarmonicBondForce()
    for i in (1, 2):
        stretch.addBond(0, i, 0.99 * unit.angstrom, 650 * KCAL / unit.angstrom**2)
    bend = mm.HarmonicAngleForce()
    bend.addAngle(1, 0, 2, 1.59, 100 * KCAL / unit.radian**2)
    # A fixed, non-fitted term. Its curvature must stay in the MM response.
    extra = mm.CustomBondForce("0.5*k*(r-r0)^2")
    extra.addGlobalParameter(
        "k", (80 * KCAL / unit.angstrom**2).value_in_unit_system(unit.md_unit_system)
    )
    extra.addGlobalParameter("r0", math.sqrt(2) * 0.1)
    extra.addBond(1, 2)
    for force in (stretch, bend, extra):
        system.addForce(force)
    # Exactly at the synthetic minimum, each Hessian contribution is k * J^T J.
    jac = np.array(
        [
            [-1.0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0.0, -1, 0, 0, 0, 0, 0, 1, 0],
            [1.0, 1, 0, 0, -1, 0, -1, 0, 0],
            [0.0, 0, 0, 1, -1, 0, -1, 1, 0],
        ]
    )
    jac[-1] /= math.sqrt(2)
    return mol, system, xyz, jac.T @ np.diag([700, 700, 120, 80]) @ jac


def test_fit_recovers_tied_parameters_and_preserves_fixed_force(tmp_path: Path) -> None:
    mol, system, xyz, target = _fixture()
    original = mm.XmlSerializer.serialize(system)
    folder = tmp_path / "fit"
    report = fit_bonded(folder, mol, system, xyz, target, np.zeros_like(xyz))
    assert original == mm.XmlSerializer.serialize(system)
    assert json.loads((folder / "fit.json").read_text()) == report
    assert report["status"] == "review_required"
    assert report["groups"] == 2 and report["terms"] == 3
    for key in report["baseline"]:
        assert report["fitted"][key] < 0.05 * report["baseline"][key]
    candidate = mm.XmlSerializer.deserialize((folder / "candidate.xml").read_text())
    assert mm.XmlSerializer.serialize(candidate.getForce(2)) == mm.XmlSerializer.serialize(
        system.getForce(2)
    )
    bonds = candidate.getForce(0)
    assert bonds.getBondParameters(0)[2:] == bonds.getBondParameters(1)[2:]
    _, _, length, kb = bonds.getBondParameters(0)
    _, _, _, angle, ka = candidate.getForce(1).getAngleParameters(0)
    assert length.value_in_unit(unit.angstrom) == pytest.approx(1.0, abs=0.0005)
    assert kb.value_in_unit(KCAL / unit.angstrom**2) == pytest.approx(700, abs=2)
    assert angle.value_in_unit(unit.radian) == pytest.approx(math.pi / 2, abs=0.001)
    assert ka.value_in_unit(KCAL / unit.radian**2) == pytest.approx(120, abs=1)


@pytest.mark.parametrize("full", [False, True])
def test_bounds_limit_extreme_reference(tmp_path: Path, full: bool) -> None:
    mol, system, xyz, target = _fixture()
    folder = tmp_path / "fit"
    report = fit_bonded(folder, mol, system, xyz, 10 * target, np.zeros_like(xyz), full=full)
    assert report["groups_at_bounds"]
    with (folder / "parameters.csv").open() as handle:
        for row in csv.DictReader(handle):
            ratio = float(row["fitted_k_kcal_mol_per_unit2"]) / float(
                row["baseline_k_kcal_mol_per_unit2"]
            )
            assert 0.5 <= ratio <= 1.5
            bound = 0.05 if row["kind"] == "bond" else math.radians(5)
            assert (
                abs(float(row["fitted_equilibrium"]) - float(row["baseline_equilibrium"])) <= bound
            )


@pytest.mark.parametrize("diagnostic", [False, True])
def test_no_export_if_baseline_gradient_already_matches(tmp_path: Path, diagnostic: bool) -> None:
    mol, system, xyz, target = _fixture()
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(xyz * unit.angstrom)
    forces = context.getState(getForces=True).getForces(asNumpy=True)
    folder = tmp_path / "fit"
    report = fit_bonded(
        folder,
        mol,
        system,
        xyz,
        target,
        -forces.value_in_unit(KCAL / unit.angstrom),
        diagnostic=diagnostic,
    )
    assert report["status"] == "rejected"
    assert not (folder / "candidate.xml").exists()
    assert (folder / "rejected.xml").exists() == diagnostic
    if diagnostic:
        rejected = mm.XmlSerializer.deserialize((folder / "rejected.xml").read_text())
        assert rejected.getForce(0).getBondParameters(0) != system.getForce(0).getBondParameters(0)


def test_reject_malformed_hessian(tmp_path: Path) -> None:
    mol, system, xyz, target = _fixture()
    target[0, 1] += 100
    with pytest.raises(ValueError, match="symmetric"):
        fit_bonded(tmp_path / "fit", mol, system, xyz, target, np.zeros_like(xyz))


def test_penalty_scope_preserves_urey_bradley_and_unselected_terms(tmp_path: Path) -> None:
    mol, system, xyz, target = _fixture()
    # Replace the synthetic fixed 1-3 spring by the harmonic form used by CHARMM.
    system.removeForce(2)
    ub = mm.HarmonicBondForce()
    ub.addBond(1, 2, math.sqrt(2) * unit.angstrom, 80 * KCAL / unit.angstrom**2)
    system.addForce(ub)
    with pytest.raises(ValueError, match="symmetry"):
        fit_bonded(
            tmp_path / "partial",
            mol,
            system,
            xyz,
            target,
            np.zeros_like(xyz),
            selected_terms={(0, 1)},
        )
    folder = tmp_path / "stretch"
    fit = fit_bonded(
        folder, mol, system, xyz, target, np.zeros_like(xyz), selected_terms={(1, 0), (0, 2)}
    )
    assert fit["terms"] == 2 and fit["groups"] == 1
    assert fit["scope"] == "penalized" and fit["fixed_urey_bradley_terms"] == 1
    candidate = mm.XmlSerializer.deserialize((folder / "candidate.xml").read_text())
    for index in (1, 2):
        assert mm.XmlSerializer.serialize(candidate.getForce(index)) == mm.XmlSerializer.serialize(
            system.getForce(index)
        )
    with pytest.raises(ValueError, match="selected terms"):
        fit_bonded(
            tmp_path / "ambiguous",
            mol,
            system,
            xyz,
            target,
            np.zeros_like(xyz),
            full=True,
            selected_terms=set(),
        )


def _nitro() -> tuple[Chem.Mol, mm.System, np.ndarray]:
    """A heavy-atom nitro group with two equivalent oxygens in different formal states."""
    mol = Chem.MolFromSmiles("C[N+](=O)[O-]")
    xyz = np.array([[0, -1.46, 0], [0, 0, 0], [1.05, 0.62, 0], [-1.05, 0.62, 0]])
    conf = Chem.Conformer(4)
    system = mm.System()
    for i, atom in enumerate(mol.GetAtoms()):
        conf.SetAtomPosition(i, xyz[i])
        system.addParticle(atom.GetMass())
    mol.AddConformer(conf)
    stretch, bend, ub = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.HarmonicBondForce()
    stretch.addBond(0, 1, 0.146, 250000.0)
    for i in (2, 3):
        stretch.addBond(1, i, 0.1225, 480000.0)
        bend.addAngle(0, 1, i, 2.04, 340.0)
    bend.addAngle(2, 1, 3, 2.2, 400.0)
    ub.addBond(2, 3, 0.21, 4200.0)
    for force in (stretch, bend, ub):
        system.addForce(force)
    return mol, system, xyz


def test_full_fit_ties_resonance_partners_under_asymmetric_target(tmp_path: Path) -> None:
    mol, system, xyz = _nitro()
    original = mm.XmlSerializer.serialize(system)
    # Perturb only one N–O and one C–N–O in a synthetic target. The full
    # candidate should improve both derivative errors without breaking equivalence.
    perturbed = mm.XmlSerializer.deserialize(original)
    perturbed.getForce(0).setBondParameters(1, 1, 2, 0.121, 540000.0)
    perturbed.getForce(1).setAngleParameters(0, 0, 1, 2, 2.035, 400.0)
    target = _response(perturbed, xyz)
    folder = tmp_path / "full"
    report = fit_bonded(
        folder,
        mol,
        system,
        xyz,
        target[1:],
        target[0].reshape(xyz.shape) * DISPLACEMENT,
        full=True,
        diagnostic=True,
    )
    assert report["status"] == "review_required" and report["scope"] == "full"
    assert report["group_counts"] == {"bond": 2, "angle": 2}
    assert report["term_counts"] == {"bond": 3, "angle": 3}
    assert report["variables"] == 8 and len(report["resonance_tied_groups"]) == 2
    assert report["fixed_urey_bradley_terms"] == 1
    assert not (folder / "rejected.xml").exists()
    assert mm.XmlSerializer.serialize(system) == original
    candidate = mm.XmlSerializer.deserialize((folder / "candidate.xml").read_text())
    stretch, bend, ub = candidate.getForces()
    assert mm.XmlSerializer.serialize(ub) == mm.XmlSerializer.serialize(system.getForce(2))
    assert stretch.getBondParameters(1)[2:] == stretch.getBondParameters(2)[2:]
    assert bend.getAngleParameters(0)[3:] == bend.getAngleParameters(1)[3:]
    assert stretch.getBondParameters(1)[2:] != system.getForce(0).getBondParameters(1)[2:]
    assert bend.getAngleParameters(0)[3:] != system.getForce(1).getAngleParameters(0)[3:]


def test_resonance_ties_require_matching_priors_and_unmarked_partners() -> None:
    mol, system, _ = _nitro()
    assert len(_groups(mol, system)) == 6  # Legacy graph symmetry only.
    system.getForce(0).setBondParameters(1, 1, 2, 0.1225, 490000.0)
    assert len(_groups(mol, system, full=True)) == 5  # Only angles still equivalent.
    mol.GetAtomWithIdx(2).SetIsotope(18)
    assert len(_groups(mol, system, full=True)) == 6
