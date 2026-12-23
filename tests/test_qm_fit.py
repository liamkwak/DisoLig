from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from disolig.geometry import embed, read_input
from disolig.mechanics import HARTREE_TO_KCAL_MOL, _regress, fit_torsion
from disolig.qm import Scan, read_scan, run_orca


def _synthetic() -> tuple[Chem.Mol, Scan]:
    """Known periodic target on an ethanol rotor with fixed covalent geometry."""
    mol, _ = embed(read_input("CCO", None), 3, 193)
    conf = Chem.Conformer(mol.GetConformer())
    indices = (0, 1, 2, 8)
    angles = np.arange(-180, 180, 15)
    frames = []
    for angle in angles:
        rdMolTransforms.SetDihedralDeg(conf, *indices, float(angle))
        frames.append(conf.GetPositions())
    radians = np.deg2rad(angles)
    target = 1.4 * np.cos(radians) - 0.7 * np.cos(3 * radians)
    return mol, Scan(indices, angles, target / HARTREE_TO_KCAL_MOL - 154, np.array(frames))


def test_holdout_cannot_affect_coefficients_or_offsets() -> None:
    _, scan = _synthetic()
    delta = scan.energies * HARTREE_TO_KCAL_MOL
    coef, test, stats = _regress(scan.angles, delta)
    delta[test] += 100
    altered, _, changed = _regress(scan.angles, delta)
    np.testing.assert_array_equal(coef, altered)
    assert stats["candidate_offset_kcal_mol"] == changed["candidate_offset_kcal_mol"]
    assert stats["training"] == changed["training"]
    assert changed["held_out"]["candidate_rmse_kcal_mol"] > 99


@pytest.mark.parametrize("degrade", [False, True])
def test_correction_serialization_and_rejection(tmp_path: Path, degrade: bool) -> None:
    mol, scan = _synthetic()
    system = mm.System()
    for a in mol.GetAtoms():
        system.addParticle(a.GetMass())
    # Preserve 1-2 and 1-3 distances during minimization while leaving the
    # scanned torsion free. These springs have zero energy on every QM frame.
    springs = mm.HarmonicBondForce()
    graph = Chem.GetDistanceMatrix(mol)
    for i, j in zip(*np.where(np.triu((graph > 0) & (graph <= 2))), strict=True):
        distance = np.linalg.norm(scan.positions[0, i] - scan.positions[0, j])
        springs.addBond(int(i), int(j), distance * 0.1, 300000.0)
    system.addForce(springs)
    if degrade:
        scan.energies[np.abs(scan.angles) < 45] = -154
    folder = tmp_path / "fit"
    stats = fit_torsion(folder, mol, system, scan)
    assert system.getNumForces() == 1
    candidate = folder / "candidate.xml"
    if degrade:
        assert stats["status"] == "rejected" and not candidate.exists()
    else:
        assert stats["status"] == "review_required" and candidate.is_file()
        # Ridge regularization shrinks even an exact synthetic signal. Require
        # recovery to within one percent of the uncorrected profile error.
        holdout = stats["held_out"]
        assert holdout["candidate_rmse_kcal_mol"] < 0.01 * holdout["baseline_rmse_kcal_mol"]
        assert stats["terms"][2]["phase_degrees"] == 180
        assert stats["terms"][2]["k_kcal_mol"] == pytest.approx(0.7, abs=0.005)


def test_scan_uses_actual_angles_and_cross_checks_energies(tmp_path: Path) -> None:
    mol, scan = _synthetic()
    frames = []
    for i, xyz in enumerate(scan.positions):
        rows = [str(mol.GetNumAtoms()), f"Relaxed Surface Scan Step {i + 1} E {scan.energies[i]}"]
        for atom, (x, y, z) in zip(mol.GetAtoms(), xyz, strict=True):
            rows.append(f"{atom.GetSymbol()} {x} {y} {z}")
        frames.append("\n".join(rows))
    file = tmp_path / "scan.allxyz"
    table = tmp_path / "scan.relaxscanact.dat"
    file.write_text("\n>\n".join(frames))
    np.savetxt(table, np.column_stack([scan.angles, scan.energies]))
    parsed = read_scan(tmp_path, mol, scan.indices, 24)
    np.testing.assert_allclose(parsed.positions, scan.positions)
    with pytest.raises(ValueError, match="torsion grid"):
        read_scan(tmp_path, mol, (3, 0, 1, 2), 24)
    np.savetxt(table, np.column_stack([scan.angles, scan.energies[::-1]]))
    with pytest.raises(ValueError, match="energies"):
        read_scan(tmp_path, mol, scan.indices, 24)
    file.write_text("\n".join(frames[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        read_scan(tmp_path, mol, scan.indices, 24)


def test_normal_termination_alone_is_insufficient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mol, _ = _synthetic()
    exe = tmp_path / "orca"
    exe.write_text("#!/bin/sh\necho 'ORCA TERMINATED NORMALLY'\n")
    exe.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="convergence"):
        run_orca(tmp_path, mol, "r2scan-3c")
