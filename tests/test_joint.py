import csv
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from disolig.geometry import embed, read_input
from disolig.joint import fit_joint
from disolig.mechanics import HARTREE_TO_KCAL_MOL, KCAL, _energies
from disolig.qm import Scan, paired_quartets, torsion_indices
from disolig.refinement import refine, select_torsions


def _profiles() -> tuple[Chem.Mol, mm.System, list[Scan]]:
    """Two interacting rotors, with analytic targets and arbitrary per-scan origins."""
    mol, _ = embed(read_input("CCCOC", None), 8, 193)
    conf = Chem.Conformer(mol.GetConformer())
    system = mm.System()
    for atom in mol.GetAtoms():
        system.addParticle(atom.GetMass())
    # These springs protect bonds and angles during the smoke test but store
    # no energy when only torsions rotate over the synthetic profiles.
    springs = mm.HarmonicBondForce()
    graph = Chem.GetDistanceMatrix(mol)
    xyz = conf.GetPositions()
    for i, j in zip(*np.where(np.triu((graph > 0) & (graph <= 2))), strict=True):
        springs.addBond(int(i), int(j), np.linalg.norm(xyz[i] - xyz[j]) / 10, 300000.0)
    system.addForce(springs)
    quartets = ((0, 1, 2, 3), (1, 2, 3, 4))
    grid = np.arange(-180.0, 180.0, 15.0)
    scans = []
    for i, quartet in enumerate(quartets):
        frames, targets = [], []
        for a in grid:
            # Deliberately displace the restrained geometry from its nominal
            # grid and correlate the other rotor with the angle being scanned.
            free = 150 + 24 * np.cos(np.deg2rad(2 * a))
            first, second = (a + 0.2, free) if i == 0 else (free, a + 0.2)
            rdMolTransforms.SetDihedralDeg(conf, *quartets[0], first)
            rdMolTransforms.SetDihedralDeg(conf, *quartets[1], second)
            frames.append(conf.GetPositions())
            x, y = np.deg2rad([first, second])
            targets.append(1.6 * np.cos(x) - 0.3 * np.cos(2 * x) + 0.6 * np.cos(3 * y))
        energies = np.array(targets) / HARTREE_TO_KCAL_MOL - 180 - i
        scans.append(Scan(quartet, grid + 0.2, energies, np.array(frames)))
    return mol, system, scans


def test_joint_recovers_contributions_and_exports_verified_candidate(tmp_path: Path) -> None:
    mol, system, scans = _profiles()
    folder = tmp_path / "joint"
    report = fit_joint(folder, mol, system, scans)
    assert report["status"] == "review_required", report["warnings"]
    assert report == json.loads((folder / "fit.json").read_text())
    assert report["held_out"]["n"] == 10
    assert report["held_out"]["candidate_rmse_kcal_mol"] < 0.02
    first, second = report["profiles"]
    assert first["terms"][0]["k_kcal_mol"] == pytest.approx(1.6, abs=0.01)
    assert first["terms"][1]["k_kcal_mol"] == pytest.approx(0.3, abs=0.01)
    assert first["terms"][1]["phase_degrees"] == 180
    assert second["terms"][2]["k_kcal_mol"] == pytest.approx(0.6, abs=0.01)
    assert system.getNumForces() == 1
    candidate = mm.XmlSerializer.deserialize((folder / "candidate.xml").read_text())
    assert candidate.getForce(1).getNumTorsions() == 6
    with (folder / "energies.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 48
    for profile in ("1", "2"):
        held = [r for r in rows if r["profile"] == profile and r["subset"] == "held_out"]
        assert [float(r["requested_deg"]) for r in held] == [-30, -15, 0, 15, 30]
        assert float(held[2][f"torsion_{profile}_deg"]) == pytest.approx(0.2)
        assert float(held[2][f"torsion_{3 - int(profile)}_deg"]) == pytest.approx(174)


def test_no_holdout_leakage_or_export_if_one_profile_worsens(tmp_path: Path) -> None:
    mol, system, scans = _profiles()
    original = fit_joint(tmp_path / "clean", mol, system, scans)
    target = scans[1].energies
    held = np.abs(np.arange(-180, 180, 15)) < 45
    target[held] = target[~held].mean()
    changed = fit_joint(tmp_path / "altered", mol, system, scans)
    assert changed["training"] == original["training"]
    for old, new in zip(original["profiles"], changed["profiles"], strict=True):
        assert old["terms"] == new["terms"]
        assert old["candidate_offset_kcal_mol"] == new["candidate_offset_kcal_mol"]
    pooled, second = changed["held_out"], changed["profiles"][1]["held_out"]
    assert pooled["candidate_rmse_kcal_mol"] < pooled["baseline_rmse_kcal_mol"]
    assert second["candidate_rmse_kcal_mol"] > second["baseline_rmse_kcal_mol"]
    assert changed["status"] == "rejected"
    assert not (tmp_path / "altered/candidate.xml").exists()


def test_reject_failed_smoke_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mol, system, scans = _profiles()

    def fail_smoke(*args: object) -> None:
        raise ValueError("bad minimized geometry")

    monkeypatch.setattr("disolig.joint.smoke_test", fail_smoke)
    report = fit_joint(tmp_path / "rejected", mol, system, scans)
    assert report["status"] == "rejected"
    assert report["candidate_smoke_test"]["error"] == "bad minimized geometry"
    assert not (tmp_path / "rejected/candidate.xml").exists()


def test_reject_reversed_same_bond_and_inconsistent_geometry(tmp_path: Path) -> None:
    mol, system, scans = _profiles()
    scans[1].indices = scans[0].indices[::-1]
    with pytest.raises(ValueError, match="distinct central bonds"):
        fit_joint(tmp_path / "repeated", mol, system, scans)
    scans[1].indices = (1, 2, 3, 4)
    scans[1].positions = scans[1].positions[::-1]
    with pytest.raises(ValueError, match="inconsistent"):
        fit_joint(tmp_path / "mixed", mol, system, scans)


def test_paired_selection_handles_resonance_and_excludes_methyl() -> None:
    biphenyl = Chem.AddHs(read_input("c1ccccc1-c1ccccc1", None))
    assert not select_torsions(biphenyl)[0]
    with pytest.raises(ValueError, match="Equivalent"):
        torsion_indices(biphenyl, [1, 6, 7, 8])
    quartet = torsion_indices(biphenyl, [1, 6, 7, 8], allow_paired=True)
    assert paired_quartets(biphenyl, quartet) == [
        (0, 5, 6, 7),
        (0, 5, 6, 11),
        (4, 5, 6, 7),
        (4, 5, 6, 11),
    ]
    nitro = Chem.AddHs(read_input("CC[N+](=O)[O-]", None))
    selected, _ = select_torsions(nitro, allow_paired=True)
    assert len(selected) == 1
    paired = paired_quartets(nitro, selected[0])
    assert paired[0] == selected[0]
    assert set(paired) == {(0, 1, 2, 3), (0, 1, 2, 4)}
    methyl = Chem.AddHs(read_input("C[N+](=O)[O-]", None))
    assert not select_torsions(methyl, allow_paired=True)[0]
    with pytest.raises(ValueError, match="Equivalent"):
        torsion_indices(methyl, [5, 1, 2, 3], allow_paired=True)


def _paired_scans(smiles: str, steps: int) -> tuple[Chem.Mol, mm.System, list[Scan]]:
    mol, _ = embed(read_input(smiles, None), 3, 193)
    quartets, _ = select_torsions(mol, allow_paired=True)
    groups = [paired_quartets(mol, q) for q in quartets]
    system = mm.System()
    # Hold the original conformation stable for the independent smoke test.
    restraints = mm.CustomExternalForce("10000*((x-a)^2+(y-b)^2+(z-c)^2)")
    for parameter in "abc":
        restraints.addPerParticleParameter(parameter)
    xyz = mol.GetConformer().GetPositions()
    for i, atom in enumerate(mol.GetAtoms()):
        system.addParticle(atom.GetMass())
        restraints.addParticle(i, xyz[i] / 10)
    system.addForce(restraints)
    scans = []
    grid = np.linspace(-180, 180, steps, endpoint=False)
    for quartet in quartets:
        frames, targets = [], []
        for angle in grid:
            conf = Chem.Conformer(mol.GetConformer())
            i, j, k, later = quartet
            rdMolTransforms.SetDihedralDeg(conf, i, j, k, later, float(angle))
            # Deliberately make one equivalent angle depart from a half-turn.
            terminal = groups[0][-1][0]
            assert terminal not in quartet
            conf.SetAtomPosition(terminal, conf.GetPositions()[terminal] + [0.2, -0.1, 0.1])
            target = 0.0
            for group in groups:
                theta = np.deg2rad([rdMolTransforms.GetDihedralDeg(conf, *q) for q in group])
                if len(group) > 1:
                    target += np.mean(0.6 * np.cos(2 * theta) - 0.3 * np.cos(4 * theta))
                else:
                    target += 0.8 * np.cos(theta[0])
            frames.append(conf.GetPositions())
            targets.append(target)
        energies = (_energies(system, np.asarray(frames)) + targets) / HARTREE_TO_KCAL_MOL - 300
        scans.append(Scan(quartet, grid, energies, np.asarray(frames)))
    return mol, system, scans


def test_single_profile_splits_force_and_holds_half_turns_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mol, system, scans = _paired_scans("c1ccccc1-c1ccccc1", 24)
    args = Namespace(
        out=tmp_path,
        qm_engine="psi4",
        qm_level="r2scan-3c",
        points=24,
        dry_run=False,
        torsion_level="geometry",
    )
    monkeypatch.setattr(
        "disolig.refinement.run_psi4", lambda *args, **kw: ({"method": "synthetic"}, scans[0])
    )
    report: dict = {"test": {"force_field": "synthetic"}}
    (tmp_path / "test").mkdir()
    refine(args, mol, {"test": system}, report, [scans[0].indices])
    folder = tmp_path / "test/fit"
    fit = report["test"]["fit"]
    assert fit["status"] == "review_required", fit["warnings"]
    profile = fit["profiles"][0]
    assert profile["equivalent_quartets"] == report["torsion_scans"][0]["equivalent_quartets"]
    assert [t["periodicity"] for t in profile["terms"]] == [2, 4]
    np.testing.assert_allclose([t["k_kcal_mol"] for t in profile["terms"]], [0.6, 0.3], atol=0.004)
    assert fit["held_out"]["candidate_rmse_kcal_mol"] < 0.01
    candidate = mm.XmlSerializer.deserialize((folder / "candidate.xml").read_text())
    correction = candidate.getForce(1)
    assert correction.getNumTorsions() == 8
    for j in range(8):
        *indices, order, phase, k = correction.getTorsionParameters(j)
        assert [i + 1 for i in indices] == profile["equivalent_quartets"][j % 4]
        assert order == (2 if j < 4 else 4)
        assert phase.value_in_unit(mm.unit.radian) == pytest.approx(0 if order == 2 else np.pi)
        assert k.value_in_unit(KCAL) == pytest.approx(profile["terms"][j // 4]["k_kcal_mol"] / 4)
    with (folder / "energies.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    held = np.array([r["subset"] == "held_out" for r in rows])
    assert held.sum() == 6 and held[0] and held[12]
    np.testing.assert_array_equal(held[:12], held[12:])
    scans[0].energies[held] -= 1.0
    altered = fit_joint(tmp_path / "changed", mol, system, scans, allow_paired=True)
    assert altered["status"] == "rejected"
    assert altered["training"] == fit["training"]
    for key in ("terms", "baseline_offset_kcal_mol", "candidate_offset_kcal_mol"):
        assert altered["profiles"][0][key] == profile[key]


def test_mixed_profile_masks_and_harmonics(tmp_path: Path) -> None:
    mol, system, scans = _paired_scans("c1ccccc1CO", 12)
    fit = fit_joint(tmp_path / "mixed", mol, system, scans, allow_paired=True)
    assert fit["status"] == "review_required", fit["warnings"]
    paired, ordinary = fit["profiles"]
    assert [t["periodicity"] for t in paired["terms"]] == [2, 4]
    assert [t["periodicity"] for t in ordinary["terms"]] == [1, 2, 3]
    assert paired["held_out"]["n"] == 2
    assert ordinary["held_out"]["n"] == 3
    assert fit["held_out"]["n"] == 5
