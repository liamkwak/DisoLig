"""Protein force field preferences select the ligand baseline and water probe."""

import json
from pathlib import Path

import pytest

from disolig.cli import main


def _plan(out: Path, *flags: str) -> tuple[dict, dict]:
    args = ["--smiles", "CO", "--as-is", "--dry-run", "--out", str(out), *flags]
    assert main(args) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    return manifest["options"], manifest


@pytest.mark.parametrize(
    ("protein", "family", "ligand", "water"),
    [
        ("ff03w-sc", "amber", "gaff2", "ff03w-sc"),
        ("a99SB-disp", "amber", "gaff2", "a99sb-disp"),
        ("DES-Amber", "amber", "gaff2", "tip4p-d"),
        ("DES-Amber-SF1.0", "amber", "gaff2", "tip4p-d"),
        ("CHARMM36m", "charmm", "cgenff", "charmm-tip3p"),
        ("CHARMM22*", "charmm", "cgenff", "charmm-tip3p"),
    ],
)
def test_profile_applies_assignment_and_default_water_probe(
    tmp_path: Path, protein: str, family: str, ligand: str, water: str
) -> None:
    opts, record = _plan(tmp_path / "plan", "--protein-ff", protein)
    chosen = record["force_field_selection"]
    assert opts["ff_family"] == chosen["family"] == family
    assert opts["protein_ff"] == chosen["protein_ff"] == protein.lower()
    assert opts["ff"] == chosen["ligand_ff"] == ligand
    assert opts["water_model"] == [water]
    assert record["water"]["selected"] == chosen["profile_water"] == chosen["fitted_water"] == water
    assert record["hessian"]["dft_grid"] == [175, 1454]
    assert record[ligand]["status"] == "planned"
    assert "esp" not in record and "openff" not in record
    if ligand == "gaff2":
        assert (tmp_path / "plan/gaff2/commands.json").is_file()
    else:
        assert (tmp_path / "plan/cgenff/LIG.mol2").is_file()


@pytest.mark.parametrize(
    ("family", "ligand", "water"),
    [("AMBER", "gaff2", "tip3p"), ("CHARMM", "cgenff", "charmm-tip3p")],
)
def test_family_alone_selects_ligand_and_default_probe(
    tmp_path: Path, family: str, ligand: str, water: str
) -> None:
    opts, record = _plan(tmp_path / "job", "--ff-family", family)
    assert opts["ff"] == ligand and record["water"]["selected"] == water
    assert record["force_field_selection"]["protein_ff"] is None
    assert record[ligand]["status"] == "planned"


def test_water_override_keeps_ligand_and_explicit_order(tmp_path: Path) -> None:
    opts, record = _plan(
        tmp_path / "plan",
        "--protein-ff",
        "charmm22-star",
        "--ff-family",
        "CHARMM",
        "--ff",
        "CGenFF",
        "--water-model",
        "OPC",
        "--water-model",
        "tip3p",
    )
    assert opts["protein_ff"] == "charmm22*" and opts["ff"] == "cgenff"
    assert opts["water_model"] == ["opc", "tip3p"]
    assert record["water"]["selected"] == "opc"
    assert any("overrides" in w for w in record["warnings"])


@pytest.mark.parametrize(
    "flags",
    [
        ["--ff-family", "AMBER", "--ff", "cgenff"],
        ["--protein-ff", "CHARMM36m", "--ff", "gaff2"],
        ["--protein-ff", "a99sb-disp", "--ff", "openff"],
        ["--protein-ff", "ff03w-sc", "--ff-family", "CHARMM"],
        ["--protein-ff", "ff03ws"],
        ["--protein-ff", "charmm22-star", "--esp-level", "wb97m-v-def2-tzvpp"],
    ],
)
def test_invalid_selection_fails_before_start(tmp_path: Path, flags: list[str]) -> None:
    out = tmp_path / "job"
    with pytest.raises(SystemExit):
        main(["--smiles", "CO", "--as-is", "--dry-run", "--out", str(out), *flags])
    assert not out.exists()


def test_unavailable_assignments_fail_before_qm(tmp_path: Path, monkeypatch, capsys) -> None:
    from disolig import cli

    args = ["--smiles", "CO", "--as-is", "--ff-family"]
    monkeypatch.setattr(cli, "cgenff_binary", lambda: None)
    with pytest.raises(SystemExit):
        main([*args, "charmm", "--toppar", str(tmp_path), "--out", str(tmp_path / "charmm")])
    assert "--cgenff-stream" in capsys.readouterr().err
    assert not (tmp_path / "charmm").exists()
    monkeypatch.setattr(cli, "_amber_environment", lambda: {"executables": {"antechamber": None}})
    assert main([*args, "amber", "--out", str(tmp_path / "amber")]) == 1
    report = json.loads((tmp_path / "amber/manifest.json").read_text())
    assert report["status"] == "failed" and "antechamber" in report["error"]
    assert not (tmp_path / "amber/psi4").exists()
