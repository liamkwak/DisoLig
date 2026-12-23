"""Protocol-level checks. The miniature potential tests geometry independently of Psi4."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from disolig.cli import main
from disolig.geometry import embed, read_input
from disolig.mechanics import HARTREE_TO_KCAL_MOL
from disolig.water_targets import make_request, validated_targets
from disolig.water_worker import place_water, search


def test_separate_water_models_and_scan_levels(tmp_path: Path) -> None:
    root = tmp_path / "plan"
    flags = [
        "--smiles",
        "CCO",
        "--as-is",
        "--ff",
        "openff",
        "--water-model",
        "OPC",
        "--water-model",
        "OPC3-B",
        "--water-model",
        "TIP4P-D",
        "--water-starts",
        "2",
        "--esp-level",
        "wb97m-v-def2-tzvpp",
        "--dry-run",
        "--out",
        str(root),
    ]
    assert main(flags) == 0
    state = json.loads((root / "manifest.json").read_text())
    assert state["status"] == state["water"]["status"] == "planned"
    assert state["water"]["selected"] == "opc"
    assert set(state["water"]["probe_parameters"]) == {"opc", "opc3-b", "tip4p-d"}
    req = json.loads((root / "water/qm/request.json").read_text())
    assert req["method"] == state["hessian"]["method"] == "r2scan3c/def2-mtzvpp"
    assert state["hessian"]["dft_grid"] == [175, 1454]
    assert state["esp"]["method"] == "wb97m-v/def2-tzvpp"
    sites = req["frames"][0]["sites"]
    assert {s["id"] for s in sites} == {"conf-01:acceptor:3", "conf-01:donor:3:9"}
    assert all(len(s["initial_twists_rad"]) == 2 for s in sites)
    scan = state["torsion_scans"][0]
    assert scan["method"] == req["method"]
    assert scan["single_points"]["method"] == "wb97m-v/def2-tzvpp"
    plan = json.loads((root / scan["root"] / "psi4/scan/request.json").read_text())
    np.testing.assert_allclose(np.diff(plan["targets_deg"]), 15)
    assert not (root / "water/targets.json").exists()


def test_charmm_plan_defers_penalties_until_stream(tmp_path: Path) -> None:
    root = tmp_path / "preview"
    assert (
        main(
            [
                "--smiles",
                "CCO",
                "--as-is",
                "--ff",
                "cgenff",
                "--dry-run",
                "--out",
                str(root),
            ]
        )
        == 0
    )
    state = json.loads((root / "manifest.json").read_text())
    assert state["water"]["selected"] == "charmm-tip3p"
    assert any("pending" in w for w in state["cgenff"]["warnings"])
    assert (root / "cgenff/LIG.mol2").is_file()
    assert "torsion_scans" not in state and "esp" not in state


@pytest.mark.parametrize(
    "extra",
    [
        ["--water-model", "opc", "--skip-optimization"],
        ["--water-model", "tip3p", "--qm-level", "hf-3-21g"],
        ["--no-water-fit", "--water-site", "acceptor:2"],
        ["--no-water-fit", "--water-model", "opc"],
        ["--water-model", "opc", "--water-model", "OPC"],
        ["--water-model", "opc", "--ff", "gaff2", "--esp-conformers", "2"],
    ],
)
def test_incompatible_settings_stop_before_jobs(tmp_path: Path, extra: list[str]) -> None:
    out = tmp_path / "job"
    with pytest.raises(SystemExit):
        main(["--smiles", "CO", "--as-is", "--dry-run", "--out", str(out), *extra])
    assert not out.exists()


@pytest.mark.parametrize(
    ("flags", "stages"),
    [
        (["--no-water-fit"], {"hessian", "torsion_scans"}),
        (["--no-fit-bonded"], {"optimization", "water", "torsion_scans"}),
        (["--no-torsions"], {"hessian", "water"}),
        (["--qm-opt"], {"optimization"}),
        (["--skip-optimization", "--no-torsions"], set()),
        (["--qm-level", "hf-3-21g"], {"optimization", "torsion_scans"}),
        (["--fit-charges"], {"optimization", "esp"}),
        (["--ff", "none"], set()),
        (["--ff", "both"], {"optimization", "torsion_scans"}),
    ],
)
def test_explicit_stage_controls(tmp_path: Path, flags: list[str], stages: set[str]) -> None:
    root = tmp_path / "plan"
    assert main(["--smiles", "CCO", "--as-is", "--dry-run", "--out", str(root), *flags]) == 0
    report = json.loads((root / "manifest.json").read_text())
    assert {"optimization", "hessian", "water", "esp", "torsion_scans"} & report.keys() == stages


def test_site_selection_uses_profile_without_repeating_water_model(tmp_path: Path) -> None:
    out = tmp_path / "water"
    flags = ["--protein-ff", "a99sb-disp", "--water-site", "acceptor:2"]
    assert main(["--smiles", "CO", "--as-is", "--dry-run", "--out", str(out), *flags]) == 0
    state = json.loads((out / "manifest.json").read_text())
    assert state["water"]["selected"] == "a99sb-disp"
    request = json.loads((out / "water/qm/request.json").read_text())
    assert [s["role"] for s in request["frames"][0]["sites"]] == ["acceptor"]


def test_nonpolar_ligand_keeps_other_fits_unless_water_explicitly_requested(tmp_path: Path) -> None:
    out = tmp_path / "implicit"
    args = ["--smiles", "c1ccccc1-c1ccccc1", "--as-is", "--ff-family", "amber", "--dry-run"]
    assert main([*args, "--out", str(out)]) == 0
    report = json.loads((out / "manifest.json").read_text())
    assert report["water"]["status"] == "skipped" and not (out / "water").exists()
    assert report["force_field_selection"]["fitted_water"] is None
    assert report["hessian"]["dft_grid"] == [175, 1454]
    (scan,) = report["torsion_scans"]
    assert len(scan["equivalent_quartets"]) == 4
    assert scan["periodicities"] == [2, 4]
    explicit = tmp_path / "explicit"
    assert main([*args, "--out", str(explicit), "--water-model", "opc"]) == 1
    assert "No eligible" in json.loads((explicit / "manifest.json").read_text())["error"]
    assert not (explicit / "psi4").exists()


def test_selection_requires_real_sites_and_rejects_acidic_hydroxyl() -> None:
    acid, _ = embed(read_input("CC(=O)O", None), 3, 193)
    with pytest.raises(ValueError, match="ineligible"):
        make_request([acid], ["acceptor:4"], 1)
    req = make_request([acid, acid], ["acceptor:3"], 1)
    assert [frame["sites"][0]["id"] for frame in req["frames"]] == [
        "conf-01:acceptor:3",
        "conf-02:acceptor:3",
    ]


@pytest.mark.parametrize("role", ["donor", "acceptor"])
def test_rigid_search_and_result_reconstruction(role: str) -> None:
    mol, _ = embed(read_input("CO", None), 3, 193)
    request = make_request([mol], [f"{role}:2"], 1)
    frame = request["frames"][0]
    xyz = np.array(frame["ligand_xyz_A"])
    site = frame["sites"][0]
    axis = np.array(site["axis"])
    side = np.array(site["perpendicular"])
    lengths = np.array([0.96, 0.96])
    angle = np.deg2rad(104.5)
    target = place_water(
        xyz[1], axis, side, role, 2.754, site["initial_twists_rad"][0] + 0.65, lengths, angle
    )
    if role == "donor":
        oh = xyz[-1] - xyz[1]
        assert (target[0] - xyz[1]) @ oh == pytest.approx(2.754 * np.linalg.norm(oh))
    else:
        np.testing.assert_allclose(target[0] - target[1], 0.96 * axis)
    item = search(site, xyz, lengths, angle, lambda w: -5 + 4 * np.sum((w - target) ** 2))
    assert item["distance_A"] == pytest.approx(2.754, abs=1e-4)
    np.testing.assert_allclose(item["water_xyz_A"], target, atol=1e-4)
    corr = {"d4_hartree": -0.001, "gcp_hartree": 0.001}
    item.update(
        id=site["id"],
        corrections=corr,
        dimer_hartree=-190 + item["energy_kcal_mol"] / HARTREE_TO_KCAL_MOL,
    )
    data = {
        "method": request["method"],
        "version": "test",
        "dftd4": "test",
        "gcp": "test",
        "water_xyz_A": target.tolist(),
        "water_hartree": -75,
        "water_corrections": corr,
        "frames": [{"ligand_hartree": -115, "ligand_corrections": corr, "sites": [item]}],
    }
    result = validated_targets(request, data)
    assert result[0]["energy_kcal_mol"] == pytest.approx(-5)
    for key, bad in (
        ("dimer_hartree", -190.0),
        ("twist_rad", item["twist_rad"] + 0.3),
        ("derivatives", [0, 0.4]),
        ("diagonal_curvatures", [2, -3]),
        ("mixed_curvature", 50.0),
        ("corrections", dict(corr, gcp_hartree=0)),
    ):
        damaged = copy.deepcopy(data)
        damaged["frames"][0]["sites"][0][key] = bad
        with pytest.raises(ValueError):
            validated_targets(request, damaged)
    with pytest.raises(ValueError, match="interior"):
        search(site, xyz, lengths, angle, lambda w: -np.linalg.norm(w[0] - xyz[1]))
