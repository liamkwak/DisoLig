import json
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from disolig.charmm import parse_stream, run_charmm
from disolig.cli import main

# Artificial stream to exercise record parsing. No force-field data are distributed.
_STREAM = """* CHARMM General Force Field (CGenFF) program version X
* For use with CGenFF version Y
*
read rtf card append
* LIG
*
36 1
RESI LIG 0.000 ! param penalty= 54.000 ; charge penalty=  12.250
GROUP
ATOM C1 CG331 -0.300 ! 12.250
ATOM H1 HGA3 0.075 ! 0.0
ATOM H2 HGA3 0.075 ! 0.0
ATOM H3 HGA3 0.075 ! 0.0
ATOM H4 HGA3 0.075 ! 0.0
BOND C1 H1 C1 H2
BOND C1 H3 C1 H4
END
read param card flex append
* LIG
*
BONDS
CG331 HGA3 200.00 1.0000 ! LIG , from A B, penalty= 54
END
RETURN
"""


def _embed(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=17) == 0
    return mol


@pytest.mark.parametrize(
    "smiles", ["C[C@H]([NH3+])C(=O)[O-]", "NC(=O)c1cc[nH+]cc1", "CC(=O)[O-]", "FC=C"]
)
def test_mol2_roundtrip(tmp_path: Path, smiles: str) -> None:
    mol = _embed(smiles)
    report = run_charmm(tmp_path, mol, Chem.GetFormalCharge(mol), dry_run=True)
    parsed = Chem.MolFromMol2File(str(tmp_path / "LIG.mol2"), removeHs=False)
    assert Chem.MolToSmiles(parsed) == Chem.MolToSmiles(mol)
    assert [a.GetProp("_TriposAtomName") for a in parsed.GetAtoms()] == report["atom_names"]
    assert parsed.GetConformer().GetPositions() == pytest.approx(
        mol.GetConformer().GetPositions(), abs=1e-6
    )
    assert report["status"] == "planned"
    assert not (tmp_path / "LIG.str").exists()


def test_import_extracts_versions_and_penalties(tmp_path: Path) -> None:
    source = tmp_path / "supplied.str"
    source.write_text(_STREAM)
    report = run_charmm(tmp_path, _embed("C"), 0, stream=source)
    assert report["status"] == "completed"
    assert report["versions"] == {"program": "X", "cgenff": "Y"}
    assert report["max_charge_penalty"] == 12.25
    assert report["max_parameter_penalty"] == 54
    assert report["penalties"]["charge"][1]["atom"] == "C1"
    assert report["net_charge_e"] == pytest.approx(0)
    assert any("High parameter penalty" in w for w in report["warnings"])
    assert (tmp_path / "LIG.str").read_bytes() == source.read_bytes()


def test_default_plan_matches_supplied_penalties(tmp_path: Path) -> None:
    source = tmp_path / "methane.str"
    source.write_text(_STREAM)
    out = tmp_path / "plan"
    options = ["--protein-ff", "charmm36m", "--cgenff-stream", str(source)]
    assert main(["--smiles", "C", "--as-is", *options, "--dry-run", "--out", str(out)]) == 0
    report = json.loads((out / "manifest.json").read_text())
    (row,) = report["cgenff"]["penalty_evidence"]
    assert row["kind"] == "bond" and row["score"] == 54 and len(row["matches"]) == 4
    assert report["torsion_selection"]["included"] == []
    assert report["water"]["status"] == "skipped" and "hessian" in report


def test_topology_records_for_ffparam() -> None:
    text = _STREAM.replace("CGenFF version Y", "CGenFF topology and parameter files version Y")
    parsed = parse_stream(text.replace("END\nread", "IMPR C1 H1 H2 H3 C1 H3 H2 H4\nEND\nread"))
    assert parsed["versions"]["cgenff"] == "Y"
    assert parsed["impropers"] == [("C1", "H1", "H2", "H3"), ("C1", "H3", "H2", "H4")]
    assert list(parsed["types"]) == ["C1", "H1", "H2", "H3", "H4"]


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("H1 HGA3", "H2 HGA3", "duplicate"),
        ("BOND C1 H1", "BOND H3 H1", "connectivity"),
        ("C1 CG331", "C1 NG311", "element"),
        ("-0.300", "-0.400", "charges"),
        ("0.075", "NaN", "Nonfinite"),
        ("END\nRETURN", "", "complete"),
        ("RESI LIG", "RESI OTHER", "LIG"),
    ],
)
def test_invalid_import(tmp_path: Path, old: str, new: str, match: str) -> None:
    source = tmp_path / "supplied.str"
    source.write_text(_STREAM.replace(old, new))
    with pytest.raises(ValueError, match=match):
        run_charmm(tmp_path, _embed("C"), 0, stream=source)
    assert not (tmp_path / "LIG.str").exists()


def test_chlorine_virtual_site_includes_charge(tmp_path: Path) -> None:
    source = tmp_path / "supplied.str"
    source.write_text(
        _STREAM.replace("ATOM H1 HGA3 0.075", "ATOM CL1 CLGR1 0.025")
        .replace("ATOM H2 ", "ATOM H1 ")
        .replace("ATOM H3 ", "ATOM H2 ")
        .replace("ATOM H4 ", "ATOM H3 ")
        .replace("BOND C1 H1", "ATOM LP1 LPH 0.050\nBOND C1 H1")
        .replace("C1 H4", "C1 CL1\nBOND CL1 LP1\nLONEPAIR COLI LP1 CL1 C1 DIST 1.64 SCAL 0")
    )
    report = run_charmm(tmp_path, _embed("CCl"), 0, stream=source)
    assert report["virtual_sites"] == ["LP1"]
    assert report["net_charge_e"] == pytest.approx(0)


def test_local_failure_despite_zero_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    binary = tmp_path / "cgenff"
    binary.write_text("#!/bin/sh\necho 'error: molecule skipped' >&2\nexit 0\n")
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="cgenff.log"):
        run_charmm(tmp_path, _embed("C"), 0)
    assert "molecule skipped" in (tmp_path / "cgenff.log").read_text()
