"""Synthetic systems with known local derivatives and torsion corrections."""

import json

import numpy as np
import openmm as mm
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from disolig.bonded_benchmark import score_model
from disolig.geometry import embed, read_input
from disolig.joint import fit_joint
from disolig.mechanics import HARTREE_TO_KCAL_MOL, _energies
from disolig.qm import Scan


def _reference(smiles):
    mol, _ = embed(read_input(smiles, None), 3, 193)
    xyz = mol.GetConformer().GetPositions()
    system = mm.System()
    spring = mm.CustomExternalForce("5000*((x-a)^2+(y-b)^2+(z-c)^2)")
    for param in "abc":
        spring.addPerParticleParameter(param)
    for i, atom in enumerate(mol.GetAtoms()):
        system.addParticle(atom.GetMass())
        spring.addParticle(i, xyz[i] / 10)
    system.addForce(spring)
    return mol, system, xyz, np.eye(xyz.size) * (10000 / 100 / 4.184)


def _scans(mol, system, paired):
    quartets = [(0, 1, 2, 3)] if paired else [(0, 1, 2, 3), (1, 2, 3, 4)]
    scans = []
    for i, quartet in enumerate(quartets):
        # The measured -45° point crosses the nominal holdout boundary.
        angles = np.arange(-180, 180, 15) + 0.2
        frames = []
        for angle in angles:
            conf = Chem.Conformer(mol.GetConformer())
            rdMolTransforms.SetDihedralDeg(conf, *quartet, float(angle))
            frames.append(conf.GetPositions())
        positions = np.asarray(frames)
        correction = (1 + i) * np.cos(np.deg2rad(angles * (2 if paired else 1)))
        energies = (_energies(system, positions) + correction) / HARTREE_TO_KCAL_MOL - 250 - i
        scans.append(Scan(quartet, angles, energies, positions))
    return scans


def test_local_derivatives_and_minimum_use_supplied_qm_start():
    mol, system, rest, hessian = _reference("CO")
    # Only one bond and angle differ from the independently supplied QM pose.
    conf = Chem.Conformer(mol.GetConformer())
    hydrogen = mol.GetNumAtoms() - 1
    length = rdMolTransforms.GetBondLength(conf, 1, hydrogen)
    angle = rdMolTransforms.GetAngleDeg(conf, 0, 1, hydrogen)
    rdMolTransforms.SetBondLength(conf, 1, hydrogen, length + 0.035)
    rdMolTransforms.SetAngleDeg(conf, 0, 1, hydrogen, angle + 4.0)
    xyz = conf.GetPositions()
    result = score_model(mol, system, xyz, hessian, np.zeros_like(xyz), [])
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["torsions"] is None
    assert result["smoke_test"]["status"] == "passed"
    assert result["local"]["hessian_rmse_kcal_mol_angstrom2"] < 1e-8
    expected = np.sqrt(np.mean((xyz - rest) ** 2)) * hessian[0, 0]
    assert result["local"]["gradient_rmse_kcal_mol_angstrom"] == pytest.approx(expected)
    geometry = result["geometry"]
    assert (geometry["n_bonds"], geometry["n_angles"]) == (5, 7)
    assert geometry["bond_rmse_angstrom"] == pytest.approx(0.035 / np.sqrt(5), abs=1e-6)
    assert geometry["angle_rmse_deg"] == pytest.approx(4 / np.sqrt(7), abs=1e-4)
    np.testing.assert_allclose(mol.GetConformer().GetPositions(), rest)


@pytest.mark.parametrize("smiles,paired,count", [("CCCOC", False, 10), ("CC[N+](=O)[O-]", True, 6)])
def test_benchmark_matches_joint_fit_without_offset_leakage(tmp_path, smiles, paired, count):
    mol, system, xyz, hessian = _reference(smiles)
    scans = _scans(mol, system, paired)
    joint = fit_joint(tmp_path / "joint", mol, system, scans, allow_paired=True)
    candidate = mm.XmlSerializer.deserialize((tmp_path / "joint/candidate.xml").read_text())

    def score(model):
        report = score_model(mol, model, xyz, hessian, np.zeros_like(xyz), scans)
        assert report == json.loads(json.dumps(report, allow_nan=False))
        return report["torsions"]

    baseline = score(system)
    fitted = score(candidate)
    for label, metrics in (("baseline", baseline), ("candidate", fitted)):
        assert metrics["held_out"]["n"] == count
        for split in ("training", "held_out"):
            assert metrics[split]["rmse_kcal_mol"] == pytest.approx(
                joint[split][label + "_rmse_kcal_mol"]
            )
        for ours, theirs in zip(metrics["profiles"], joint["profiles"], strict=True):
            assert ours["offset_kcal_mol"] == pytest.approx(theirs[label + "_offset_kcal_mol"])
            assert ours["atom_indices"] == theirs["atom_indices"]
            assert len(ours["points"]) == 24

    # Perturb one excluded energy, including the first point on a paired profile.
    held_index = 0 if paired else 12
    assert baseline["profiles"][0]["points"][held_index]["subset"] == "held_out"
    scans[0].energies[held_index] += 0.02
    altered = score(system)
    assert altered["training"] == baseline["training"]
    assert altered["profiles"][0]["offset_kcal_mol"] == baseline["profiles"][0]["offset_kcal_mol"]
    assert altered["held_out"]["rmse_kcal_mol"] > baseline["held_out"]["rmse_kcal_mol"]


def test_invalid_reference_or_scan_cannot_be_silently_omitted():
    mol, system, xyz, hessian = _reference("CCCOC")
    scans = _scans(mol, system, False)
    grad = np.zeros_like(xyz)
    with pytest.raises(ValueError, match="symmetric Cartesian"):
        score_model(mol, system, xyz, hessian[:-1], grad, scans)
    with pytest.raises(ValueError, match="distinct central"):
        score_model(mol, system, xyz, hessian, grad, scans * 2)
    scans[1].positions = scans[1].positions[::-1]
    with pytest.raises(ValueError, match="inconsistent"):
        score_model(mol, system, xyz, hessian, grad, scans)


def _three_models():
    """A controlled fixture with known valence changes and two independent scan profiles."""
    from openmm import unit

    from disolig.bonded import DISPLACEMENT, _response
    from disolig.curvature import Curvature

    mol, original, xyz, _ = _reference("CCCOC")
    bonds = mm.HarmonicBondForce()
    for edge in mol.GetBonds():
        i, j = edge.GetBeginAtomIdx(), edge.GetEndAtomIdx()
        bonds.addBond(i, j, np.linalg.norm(xyz[i] - xyz[j]) / 10 + 0.0005, 230000.0)
    angles = mm.HarmonicAngleForce()
    for a in [(0, 1, 2), (2, 3, 4)]:
        theta = rdMolTransforms.GetAngleRad(mol.GetConformer(), *a)
        angles.addAngle(*a, theta + 0.02, 300.0)
    nb = mm.NonbondedForce()
    for i in range(len(xyz)):
        nb.addParticle({0: 0.02, 3: -0.02}.get(i, 0.0), 0.15, 0.0001)
    for force in [bonds, angles, nb]:
        original.addForce(force)
    charged = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(original))
    for i in (0, 3):
        charged.getForce(3).setParticleParameters(i, 0, 0.15, 0.0001)
    truth = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(charged))
    stretching = truth.getForce(1)
    for j in range(stretching.getNumBonds()):
        a, b, rest, k = stretching.getBondParameters(j)
        stretching.setBondParameters(j, a, b, rest - 0.0005 * unit.nanometer, k * 1.05)
    bending = truth.getForce(2)
    for j in range(bending.getNumAngles()):
        a, b, c, rest, k = bending.getAngleParameters(j)
        bending.setAngleParameters(j, a, b, c, rest - 0.02 * unit.radian, k * 1.1)
    response = _response(truth, xyz)
    target = Curvature(xyz, response[0].reshape(xyz.shape) * DISPLACEMENT, response[1:], {})
    scans = _scans(mol, truth, False)
    water = {
        "status": "review_required",
        "charges": [0.0] * len(xyz),
        "metrics": {
            f"{key}_{metric}": v
            for key, v in [("baseline", 0.25), ("candidate", 0.15)]
            for metric in ["energy_rmse_kcal_mol", "distance_rmse_A"]
        },
    }
    return mol, original, charged, target, water, scans


def test_compare_bonded_control_and_complete_protocol(tmp_path):
    from disolig.compare_bonded import compare_bonded

    mol, original, charged, target, water, scans = _three_models()
    selection: set[tuple[int, ...]] = {(0, 1, 2)}
    inputs = (mol, original, target, selection)
    raw = mm.XmlSerializer.serialize(original)
    shared = mm.XmlSerializer.serialize(charged)
    control = compare_bonded(tmp_path / "control", *inputs)
    assert control["status"] == "scored"
    assert all(entry["scores"]["torsions"] is None for entry in control["models"].values())
    folder = tmp_path / "final"
    report = compare_bonded(folder, *inputs, charged=charged, water_report=water, scans=scans)
    assert json.loads((folder / "comparison.json").read_text()) == report
    assert report["status"] == "scored" and not report["rejected"]
    models = report["models"]
    assert set(models) == {"cgenff", "penalized", "full"}
    assert (folder / models["cgenff"]["evaluated_xml"]).read_text() == raw
    assert (
        models["full"]["bonded_fit"]["variables"]
        > models["penalized"]["bonded_fit"]["variables"]
        == 2
    )
    assert models["full"]["water"] == models["penalized"]["water"] != models["cgenff"]["water"]
    assert all(m["scores"]["torsions"]["held_out"]["n"] == 10 for m in models.values())
    assert (
        mm.XmlSerializer.serialize(original) == raw
        and mm.XmlSerializer.serialize(charged) == shared
    )
    for key in ("full", "penalized"):
        assert (folder / models[key]["candidate"]).is_file()
    assert len((folder / "comparison.csv").read_text().splitlines()) == 4


def test_comparison_keeps_rejections_out_of_export(tmp_path):
    from disolig.compare_bonded import compare_bonded

    mol, original, charged, target, water, scans = _three_models()
    selection: set[tuple[int, ...]] = {(0, 1, 2)}
    inputs = (mol, original, target, selection)
    with pytest.raises(ValueError, match="together"):
        compare_bonded(tmp_path / "partial", *inputs, scans=scans)
    with pytest.raises(ValueError, match="rejected charge"):
        compare_bonded(
            tmp_path / "bad",
            *inputs,
            scans=scans,
            charged=charged,
            water_report={**water, "status": "rejected"},
        )
    for scan in scans:
        scan.energies[np.abs(scan.angles) < 40] -= 0.1
    folder = tmp_path / "reject"
    report = compare_bonded(folder, *inputs, charged=charged, water_report=water, scans=scans)
    assert set(report["rejected"]) == {"penalized", "full"}
    for key in report["rejected"]:
        row = report["models"][key]
        assert "candidate" not in row
        assert row["scores"]["torsions"]["held_out"]["n"] == 10
        assert (folder / row["evaluated_xml"]).name == "rejected.xml"
        assert not (folder / key / "torsions/candidate.xml").exists()
