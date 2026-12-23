"""Compare rigid probes with independent OpenMM and GROMACS water definitions."""

import numpy as np
import openmm as mm
import pytest
from openmm import app, unit

from disolig.water_models import MODELS

# Different O–H lengths and a nonideal angle. The normalized bisector is +x.
POSE = np.array([[0.0, 0, 0], [0.8, 0.8, 0], [0.6, -0.6, 0]])


@pytest.mark.parametrize("model", MODELS.values(), ids=list(MODELS))
def test_rigid_pose_and_site_order(model):
    xyz = model.sites(POSE)
    n = len(model.charges_e)
    assert xyz.shape == (n, 3)
    assert len(model.sigma_A) == len(model.epsilon_kcal_mol) == n
    assert sum(model.charges_e) == pytest.approx(0)
    np.testing.assert_allclose(xyz[0], POSE[0])
    np.testing.assert_allclose(xyz[1], xyz[2] * [1, -1, 1])
    assert xyz[1, 0] > 0 and xyz[1, 1] > 0 and xyz[1, 2] == 0
    np.testing.assert_allclose(model.sites(POSE[[0, 2, 1]]), xyz[[0, 2, 1, *range(3, n)]])
    rotation = np.array([[0.6, 0.0, 0.8], [0.8, 0.0, -0.6], [0.0, 1.0, 0.0]])
    shift = [1.3, 8.9, -4.9]
    np.testing.assert_allclose(model.sites(POSE @ rotation + shift), xyz @ rotation + shift)


@pytest.mark.parametrize(
    "name,q,eps", [("a99sb-disp", 0.59, 0.998989), ("tip4p-d", 0.58, 0.9365507)]
)
def test_des_against_gromacs_settles_and_nonbonded(name, q, eps):
    model = MODELS[name]
    xyz = model.sites(POSE)
    np.testing.assert_allclose(model.charges_e, [0, q, q, -2 * q])
    np.testing.assert_allclose(np.array(model.sigma_A) / 10, [0.3165, 0, 0, 0])
    # The GROMACS files round ε in kJ/mol and the H–H distance in nm.
    np.testing.assert_allclose(np.array(model.epsilon_kcal_mol) * 4.184, [eps, 0, 0, 0], atol=5e-7)
    assert np.linalg.norm(xyz[1] - xyz[0]) / 10 == pytest.approx(0.09572)
    assert np.linalg.norm(xyz[1] - xyz[2]) / 10 == pytest.approx(0.15139, abs=1e-7)
    np.testing.assert_allclose(xyz[3], [0.1546, 0.0, 0.0])


def test_opc3_b_against_amber_op3_and_ligand_mixing():
    model = MODELS["opc3-b"]
    o, h1, h2 = model.sites(POSE)
    assert model.charges_e == (-0.895170, 0.447585, 0.447585)
    assert np.linalg.norm(h1 - o) == pytest.approx(0.978882)
    assert np.linalg.norm(h1 - h2) == pytest.approx(1.598507)
    assert model.epsilon_kcal_mol[1:] == (0.0, 0.0)
    # Compare the mixed LJ energy at the AMBER minimum for a ligand atom
    # with Rmin/2 = 1.9 Å and epsilon = 0.11 kcal/mol.
    sigma = (model.sigma_A[0] + 2 * 1.9 / 2 ** (1 / 6)) / 2
    x = (sigma / (1.9 + 1.781499)) ** 6
    energy = 4 * np.sqrt(0.11 * model.epsilon_kcal_mol[0]) * (x**2 - x)
    assert energy == pytest.approx(-np.sqrt(0.11 * 0.185188))
    assert model.sigma_A[0] == pytest.approx(3.17427035)


def test_ff03w_sc_changes_only_ligand_water_lj_well_depth():
    plain, scaled = MODELS["tip4p-2005"], MODELS["ff03w-sc"]
    assert plain.charges_e == scaled.charges_e == (0.0, 0.5564, 0.5564, -1.1128)
    assert plain.sigma_A == scaled.sigma_A == (3.15890, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(plain.sites(POSE), scaled.sites(POSE))
    np.testing.assert_allclose(plain.sites(POSE)[3], [0.1546, 0.0, 0.0])
    assert plain.epsilon_kcal_mol[0] * 4.184 == pytest.approx(0.774898)
    # A fresh ligand type mixes with the water oxygen via the geometric mean.
    for ligand_epsilon in (0.035, 0.21):
        normal = np.sqrt(ligand_epsilon * np.array(plain.epsilon_kcal_mol))
        enhanced = np.sqrt(ligand_epsilon * np.array(scaled.epsilon_kcal_mol))
        np.testing.assert_allclose(enhanced, 1.1 * normal)


@pytest.mark.parametrize(
    "name,xml",
    [("opc", "opc.xml"), ("tip3p", "tip3p.xml"), ("charmm-tip3p", "charmm36/water.xml")],
)
def test_dimer_energy_against_openmm(name, xml):
    model = MODELS[name]
    topology = app.Topology()
    chain = topology.addChain()
    for _ in range(2):
        water = topology.addResidue("HOH", chain)
        o = topology.addAtom("O", app.element.oxygen, water)
        for h in ("H1", "H2"):
            topology.addBond(o, topology.addAtom(h, app.element.hydrogen, water))
        if name == "opc":
            topology.addAtom("M", None, water)
    system = app.ForceField(xml).createSystem(topology)
    first = model.sites(POSE)
    second = model.sites(POSE[:, [2, 0, 1]] + [2.7, 0.9, 0.2])
    xyz = np.vstack((first, second))
    for k in range(system.getNumConstraints()):
        i, j, distance = system.getConstraintParameters(k)
        assert np.linalg.norm(xyz[i] - xyz[j]) == pytest.approx(
            distance.value_in_unit(unit.angstrom)
        )
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(xyz * unit.angstrom)
    context.computeVirtualSites()
    state = context.getState(getEnergy=True, getPositions=True)
    np.testing.assert_allclose(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), xyz)
    r = np.linalg.norm(first[:, None] - second[None, :], axis=2)
    sigma = np.add.outer(model.sigma_A, model.sigma_A) / 2
    epsilon = np.sqrt(np.multiply.outer(model.epsilon_kcal_mol, model.epsilon_kcal_mol))
    lj = 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
    coulomb = 332.0637133 * np.multiply.outer(model.charges_e, model.charges_e) / r
    energy = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    assert np.sum(lj + coulomb) == pytest.approx(energy, abs=2e-6)


@pytest.mark.parametrize(
    "bad_pose",
    [POSE[:2], POSE * np.nan, POSE[[0, 0, 2]], POSE[[0, 1, 1]], [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]],
)
def test_reject_undefined_orientation(bad_pose):
    with pytest.raises(ValueError):
        MODELS["opc"].sites(bad_pose)
