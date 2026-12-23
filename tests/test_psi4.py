"""Psi4 protocol tests and optional integration with a real quantum calculation."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from disolig.charges import BOHR_ANGSTROM
from disolig.cli import main
from disolig.geometry import embed, read_input
from disolig.psi_backend import _check_results, _request, _run, _scan


@pytest.fixture()
def ethanol() -> Chem.Mol:
    return embed(read_input("CCO", None), 2, 193)[0]


def test_open_workflow_plan_is_offline_and_has_independent_torsion_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "new ligand"
    monkeypatch.setenv("DISOLIG_PSI4_PYTHON", str(tmp_path / "missing"))
    monkeypatch.setenv("DISOLIG_OPENFF_PYTHON", str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", "")
    args = [
        "--smiles",
        "CCO",
        "--as-is",
        "--ff",
        "openff",
        "--dry-run",
        "--points",
        "12",
        "--torsion",
        "1",
        "2",
        "3",
        "9",
        "--out",
        str(out),
    ]
    assert main(args) == 0
    report = json.loads((out / "manifest.json").read_text())
    assert all(report[section]["status"] == "planned" for section in ("psi4", "esp", "openff"))
    assert not {"gaff2", "ambertools", "cgenff", "orca"} & report.keys()
    assert not list(out.rglob("*.xml"))
    esp = json.loads((out / "psi4/esp/request.json").read_text())
    scan = json.loads((out / "psi4/scan/request.json").read_text())
    assert esp["method"] == "hf/6-31g*"
    assert len(esp["grid_angstrom"]) == len(esp["held_out"]) > sum(esp["held_out"]) > 0
    assert scan["atom_indices"] == [1, 2, 3, 9]
    assert len(esp["positions_angstrom"]) == 1
    coords = np.array(scan["positions_angstrom"])
    # The only atom beyond the C–O bond is H9.
    np.testing.assert_allclose(
        coords[:, :8], np.tile(esp["positions_angstrom"], (12, 1, 1))[:, :8], atol=1e-8
    )
    assert np.unique(coords[:, 8, :], axis=0).shape[0] == 12
    assert scan["targets_deg"] == list(range(-180, 180, 30))


@pytest.mark.parametrize(
    "flags",
    [
        ["--ff", "openff", "--qm-engine", "orca"],
        ["--ff", "cgenff", "--fit-charges"],
        ["--ff", "none", "--qm-opt", "--skip-optimization"],
        ["--ff", "none", "--qm-opt", "--qm-engine", "orca", "--qm-level", "pbe0-def2-svp"],
    ],
)
def test_incompatible_jobs_stop_before_calculation(tmp_path: Path, flags: list[str]) -> None:
    out = tmp_path / "new"
    with pytest.raises(SystemExit) as exc:
        main(["--as-is", "--smiles", "CO", "--out", str(out), *flags])
    assert exc.value.code == 2 and not out.exists()


def test_esp_failure_does_not_trigger_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "failed"
    monkeypatch.setenv("DISOLIG_PSI4_PYTHON", "/usr/bin/false")
    args = ["--smiles", "CO", "--as-is", "--ff", "openff", "--skip-optimization"]
    assert main([*args, "--out", str(out)]) == 1
    report = json.loads((out / "manifest.json").read_text())
    assert report["status"] == "failed" and "Psi4 failed" in report["error"]
    assert (out / "psi4/esp/request.json").is_file()
    assert not (out / "openff").exists() and not list(out.rglob("charges.csv"))


def test_esp_rejects_reoriented_or_unphysical_output(ethanol: Chem.Mol) -> None:
    req = _request(ethanol, "hf-6-31g-star", "esp")
    frame = {
        "number": 1,
        "charge": 0,
        "multiplicity": 1,
        "energy_hartree": -150.0,
        "elements": req["elements"],
        "positions_angstrom": req["positions_angstrom"][0],
    }
    out = {
        "task": "esp",
        "method": req["method"],
        "version": "fixture",
        "frames": [frame],
        "bohr_angstrom": BOHR_ANGSTROM,
    }
    _check_results(ethanol, req, out)
    for key, wrong in [
        ("charge", 1),
        ("energy_hartree", float("nan")),
        ("number", 2),
        ("elements", req["elements"][::-1]),
        ("positions_angstrom", np.asarray(frame["positions_angstrom"]) + 2),
    ]:
        with pytest.raises(ValueError, match="Psi4"):
            _check_results(ethanol, req, dict(out, frames=[{**frame, key: wrong}]))
    with pytest.raises(ValueError, match="mismatched"):
        _check_results(ethanol, req, dict(out, frames=[]))


def test_wrong_dihedral_rejected_even_if_energy_is_finite(ethanol: Chem.Mol) -> None:
    frame = {"energy_hartree": -150.0, "positions_angstrom": ethanol.GetConformer().GetPositions()}
    with pytest.raises(ValueError, match="grid"):
        _scan(ethanol, (0, 1, 2, 8), np.array([-180.0, 0.0]), [frame, frame])


@pytest.mark.skipif(
    not os.getenv("DISOLIG_PSI4_PYTHON")
    and not (Path(__file__).resolve().parents[1] / ".psi4-env/bin/python").exists(),
    reason="Psi4 is an optional isolated environment",
)
def test_psi4_esp_units_and_translation_against_far_field_of_a_single_ion(tmp_path: Path) -> None:
    # A spherical +1 ion has V = 1/r at distances well outside its electron cloud.
    ion = Chem.MolFromSmiles("[Li+]")
    conf = Chem.Conformer(1)
    conf.SetAtomPosition(0, (3.0, 0.0, 0.0))
    ion.AddConformer(conf)
    request = _request(ion, "hf-6-31g-star", "esp")
    request["grid_angstrom"] = [[53.0, 0.0, 0.0], [103.0, 0.0, 0.0]]
    job, data = _run(tmp_path / "ion", ion, request, False)
    assert data is not None and job["status"] == "completed"
    np.testing.assert_allclose(
        data["esp_hartree_per_e"], BOHR_ANGSTROM / np.array([50.0, 100.0]), rtol=1e-8
    )


@pytest.mark.parametrize(
    ("level", "method"),
    [
        ("wb97m-v-def2-tzvpp", "wb97m-v/def2-tzvpp"),
        ("wb97m-v-def2-tzvppd", "wb97m-v/def2-tzvppd"),
    ],
)
def test_high_level_esp_is_independent_of_optimization_and_torsion(
    tmp_path: Path, level: str, method: str
) -> None:
    out = tmp_path / "job"
    assert (
        main(
            [
                "--ff",
                "openff",
                "--smiles",
                "CCO",
                "--as-is",
                "--esp-level",
                level,
                "--esp-conformers",
                "3",
                "--conformers",
                "40",
                "--dry-run",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    root = out / "psi4"
    spec = json.loads((root / "esp/request.json").read_text())
    assert spec["method"] == method
    assert len(spec["positions_angstrom"]) == len(spec["grids_angstrom"]) == 3
    for stage in ("hessian", "esp_opt", "scan"):
        job = json.loads((root / stage / "request.json").read_text())
        assert job["method"] == "r2scan3c/def2-mtzvpp"
    assert (
        json.loads((root / "single_points/plan.json").read_text())["method"] == "wb97m-v/def2-tzvpp"
    )


def test_explicit_esp_level_activates_charge_fit_in_charge_only_mode(tmp_path: Path) -> None:
    out = tmp_path / "job"
    assert (
        main(
            [
                "--smiles",
                "CC(=O)[O-]",
                "--as-is",
                "--ff",
                "none",
                "--esp-level",
                "wb97m-v-def2-tzvppd",
                "--dry-run",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    request = json.loads((out / "psi4/esp/request.json").read_text())
    assert request["method"] == "wb97m-v/def2-tzvppd"
    assert request["charge"] == -1 and request["task"] == "esp"


@pytest.mark.parametrize(
    "flags",
    [
        ["--ff", "cgenff", "--esp-level", "wb97m-v-def2-tzvpp"],
        ["--ff", "openff", "--qm-level", "wb97m-v-def2-tzvppd"],
        ["--ff", "gaff2", "--fit-bonded", "--esp-level", "wb97m-v-def2-tzvpp"],
        ["--ff", "gaff2", "--fit-charges", "--auto-torsions"],
    ],
)
def test_unsupported_esp_combinations_stop_without_an_implicit_substitution(
    tmp_path: Path, flags: list[str]
) -> None:
    out = tmp_path / "job"
    with pytest.raises(SystemExit):
        main(["--smiles", "CCO", "--as-is", "--dry-run", "--out", str(out), *flags])
    assert not out.exists()


def test_density_and_vv10_checked_for_every_esp_conformer(ethanol: Chem.Mol) -> None:
    req = _request(ethanol, "wb97m-v-def2-tzvppd", "esp")
    req["positions_angstrom"] *= 2
    frames = [
        {
            "number": i + 1,
            "energy_hartree": -150.0,
            "charge": 0,
            "multiplicity": 1,
            "elements": req["elements"],
            "positions_angstrom": xyz,
            "density_method": req["method"],
            "vv10_hartree": 0.1,
        }
        for i, xyz in enumerate(req["positions_angstrom"])
    ]
    output = {
        "method": req["method"],
        "task": "esp",
        "version": "fixture",
        "bohr_angstrom": BOHR_ANGSTROM,
        "frames": frames,
    }
    _check_results(ethanol, req, output)
    frames[1]["density_method"] = "wb97m-v/def2-tzvpp"
    with pytest.raises(ValueError, match="basis"):
        _check_results(ethanol, req, output)
    frames[1]["density_method"] = req["method"]
    frames[1]["vv10_hartree"] = 0.0
    with pytest.raises(ValueError, match="VV10"):
        _check_results(ethanol, req, output)
