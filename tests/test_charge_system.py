import math
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from rdkit import Chem

from disolig.charge_system import export_charged_system, get_charges
from disolig.geometry import embed, read_input
from disolig.mechanics import _energies


def _fixture(charges: np.ndarray) -> tuple[Chem.Mol, mm.System, mm.NonbondedForce]:
    """Make an ethane fixture using OpenMM's independent pair generator."""
    mol, _ = embed(read_input("CC", None), 1, 192)
    xyz = mol.GetConformer().GetPositions() / 10
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    for i, atom in enumerate(mol.GetAtoms()):
        system.addParticle(atom.GetMass())
        # Exercise the case where both the old q product and LJ term are zero.
        nonbonded.addParticle(charges[i], 0.18 + i * 0.002, 0.0 if i == 2 else 0.1)
        adjacent = [a.GetIdx() for a in atom.GetNeighbors()]
        for pos, j in enumerate(adjacent):
            for k in adjacent[:pos]:
                angles.addAngle(j, i, k, math.radians(109.5), 300.0)
    for i, j in edges:
        bonds.addBond(i, j, np.linalg.norm(xyz[i] - xyz[j]), 300000.0)
    nonbonded.createExceptionsFromBonds(edges, 1 / 1.2, 0.5)
    for force in (bonds, angles, nonbonded):
        system.addForce(force)
    return mol, system, nonbonded


def test_rebuild_14_products_with_zero_charges(tmp_path: Path) -> None:
    original = np.array([-0.06, -0.09, 0, 0.03, 0.03, 0.03, 0.03, 0.03])
    mol, system, nb = _fixture(original)
    baseline = mm.XmlSerializer.serialize(system)
    charges = get_charges(system)
    charges[2], charges[3] = 0.03, 0
    report = export_charged_system(tmp_path, mol, system, charges)
    assert mm.XmlSerializer.serialize(system) == baseline
    assert report["scaled_14_pairs"] == 9
    assert report["candidate_smoke_test"]["steps"] == 20
    loaded = mm.XmlSerializer.deserialize((tmp_path / "charge_candidate.xml").read_text())
    np.testing.assert_array_equal(get_charges(loaded), charges)
    candidate = next(f for f in loaded.getForces() if isinstance(f, mm.NonbondedForce))
    for i in range(nb.getNumParticles()):
        assert candidate.getParticleParameters(i)[1:] == nb.getParticleParameters(i)[1:]
    for idx in range(nb.getNumExceptions()):
        i, j, qq, sigma, eps = candidate.getExceptionParameters(idx)
        a, b, _, old_sigma, old_eps = nb.getExceptionParameters(idx)
        assert (i, j, sigma, eps) == (a, b, old_sigma, old_eps)
        if {i, j} == {2, 5}:
            assert qq.value_in_unit(unit.elementary_charge**2) == pytest.approx(0.00075)
    # Compare to a fresh independent OpenMM construction at two geometries.
    _, expected, _ = _fixture(charges)
    xyz = mol.GetConformer().GetPositions()
    poses = np.array([xyz, xyz * 1.03])
    np.testing.assert_allclose(_energies(loaded, poses), _energies(expected, poses), atol=1e-10)


@pytest.mark.parametrize(
    "fault", ["offset", "exception_offset", "scaling", "lj", "excluded", "bond"]
)
def test_invalid_baselines_block_export(tmp_path: Path, fault: str) -> None:
    charges = np.array([-0.09, -0.09, *([0.03] * 6)])
    mol, system, nb = _fixture(charges)
    if fault == "offset":
        nb.addGlobalParameter("lambda", 0)
        nb.addParticleParameterOffset("lambda", 0, 1, 0, 0)
    elif fault == "exception_offset":
        nb.addGlobalParameter("lambda", 0)
        nb.addExceptionParameterOffset("lambda", 0, 1, 0, 0)
    elif fault == "bond":
        system.removeForce(0)
    else:
        distances = Chem.GetDistanceMatrix(mol)
        for idx in range(nb.getNumExceptions()):
            i, j, qq, sigma, eps = nb.getExceptionParameters(idx)
            target_distance = 1 if fault == "excluded" else 3
            if distances[i, j] != target_distance:
                continue
            if fault == "lj":
                eps = 0.2
            else:
                qq = 0.01
            nb.setExceptionParameters(idx, i, j, qq, sigma, eps)
            break
    with pytest.raises(ValueError, match="offsets|GAFF2"):
        export_charged_system(tmp_path, mol, system, charges)
    assert not (tmp_path / "charge_candidate.xml").exists()


@pytest.mark.parametrize("charges", [np.ones(8), np.full(8, np.nan), np.zeros((8, 1))])
def test_charge_constraints(tmp_path: Path, charges: np.ndarray) -> None:
    mol, system, _ = _fixture(np.zeros(8))
    with pytest.raises(ValueError, match="finite charges"):
        export_charged_system(tmp_path, mol, system, charges)
