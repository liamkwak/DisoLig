"""Standalone ligand preparation, planned calculations and input validation."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from disolig.charmm import _mol2
from disolig.cli import main
from disolig.geometry import embed, read_input
from disolig.refinement import select_torsions


@pytest.mark.parametrize("source", ["smiles", "sdf", "mol2"])
def test_all_inputs_plan_same_chemistry_and_methods(tmp_path: Path, source: str) -> None:
    mol, _ = embed(read_input("CCO", None), 4, 193)
    path = tmp_path / f"my ligand.{source}"
    if source == "sdf":
        path.write_text(Chem.MolToMolBlock(mol) + "$$$$\n")
    if source == "mol2":
        path.write_text(_mol2(mol)[0])
    out = tmp_path / "plan"
    arg = "CCO" if source == "smiles" else str(path)
    assert main([f"--{source}", arg, "--as-is", "--dry-run", "--out", str(out)]) == 0
    record = json.loads((out / "manifest.json").read_text())
    assert record["status"] == record["gaff2"]["status"] == "planned"
    assert record["ligand"]["state"]["smiles"] == "CCO"
    assert record["ligand"]["state"]["charge"] == record["ligand"]["charge"] == 0
    assert record["water"]["selected"] == "tip3p"
    assert not {"idp", "protocol"} & record["options"].keys()
    assert not {"parameterizations", "start_count", "esp"} & record.keys()
    assert record["torsion_selection"]["included"] == [[1, 2, 3, 9]]
    for stage in ("psi4/hessian", "psi4/scan", "water/qm"):
        spec = json.loads((out / stage / "request.json").read_text())
        assert spec["method"] == "r2scan3c/def2-mtzvpp"
    assert record["hessian"]["dft_grid"] == [175, 1454]
    sp = json.loads((out / "psi4/single_points/plan.json").read_text())
    assert sp["method"] == "wb97m-v/def2-tzvpp" and sp["points"] == 24
    assert "positions_angstrom" not in sp
    assert not list(out.rglob("*.xml")) and not list(out.rglob("*.tpr"))
    if source == "mol2":
        rows = list(csv.DictReader((out / "input_atoms.csv").read_text().splitlines()))
        assert rows[2]["mol2_name"] == "O1"
        assert all(r["mol2_id"] == r["possible_prepared_indices"] for r in rows)
        assert "MOL2" in record["ligand"]["geometry"]["method"]
    if source != "smiles":
        np.testing.assert_allclose(
            read_input(None, out / "ligand.sdf").GetConformer().GetPositions(),
            mol.GetConformer().GetPositions(),
            atol=0.00011,
            rtol=0,
        )


def test_plan_multi_scans_keep_independent_inputs(tmp_path: Path) -> None:
    out = tmp_path / "job"
    assert (
        main(["--smiles", "CCCO", "--as-is", "--points", "12", "--dry-run", "--out", str(out)]) == 0
    )
    report = json.loads((out / "manifest.json").read_text())
    assert len(report["torsion_scans"]) == 2
    for i, scan in enumerate(report["torsion_scans"], 1):
        assert scan["root"] == f"torsions/scan-{i:02}"
        root = out / scan["root"] / "psi4"
        request = json.loads((root / "scan/request.json").read_text())
        plan = json.loads((root / "single_points/plan.json").read_text())
        assert (
            plan["atom_indices"]
            == request["atom_indices"]
            == report["torsion_selection"]["included"][i - 1]
        )
        assert plan["points"] == len(request["targets_deg"]) == 12
    quartets, skipped = select_torsions(Chem.AddHs(read_input("OCCO", None)))
    assert len(quartets) == 1
    assert len(skipped) == 2
    assert all("symmetry" in item["reason"] for item in skipped)


@pytest.mark.parametrize(
    "flags",
    [
        ["idp"],
        ["--protocol", "heller"],
        ["--protein", "a99sb-disp"],
        ["--protein-top", "dry.top"],
        ["--solvent-box", "water.gro"],
        ["--replicas", "3"],
    ],
)
def test_removed_arguments_fail_before_output(
    tmp_path: Path, flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "invalid"
    with pytest.raises(SystemExit) as exc:
        main([*flags, "--smiles", "CCO", "--as-is", "--dry-run", "--out", str(out)])
    assert exc.value.code == 2
    assert f"unrecognized arguments: {flags[0]}" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("flag", ["--mol2", "--sdf"])
def test_multiple_input_sources_are_rejected(tmp_path: Path, flag: str) -> None:
    out = tmp_path / "invalid"
    with pytest.raises(SystemExit):
        main(["--smiles", "CCO", flag, "other", "--as-is", "--dry-run", "--out", str(out)])
    assert not out.exists()


def test_missing_psi4_blocks_fitting_without_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "failed"
    monkeypatch.setenv("DISOLIG_PSI4_PYTHON", str(tmp_path / "absent"))
    assert main(["--smiles", "CCO", "--ff", "openff", "--as-is", "--out", str(out)]) == 1
    report = json.loads((out / "manifest.json").read_text())
    assert report["status"] == "failed" and "absent" in report["error"]
    assert not (out / "psi4").exists() and not list(out.rglob("*.xml"))
