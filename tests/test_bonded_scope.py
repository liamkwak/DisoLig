"""CGenFF bond and angle selection with synthetic topology and target data."""

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from disolig import cli
from disolig.curvature import Curvature, internal_basis
from disolig.ffparam import BASE_FILES


def _stream(path: Path, smiles: str, parameters: str) -> Path:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    nc = len(smiles)
    names = [f"C{i + 1}" if i < nc else f"H{i + 1 - nc}" for i in range(mol.GetNumAtoms())]
    rows = ["read rtf card append", "RESI LIG 0", "GROUP"]
    for name in names:
        rows.append(f"ATOM {name} {name if name.startswith('C') else 'H1'} 0")
    for bond in mol.GetBonds():
        rows.append(f"BOND {names[bond.GetBeginAtomIdx()]} {names[bond.GetEndAtomIdx()]}")
    rows.extend(["END", "read param card flex append", parameters, "END", "RETURN"])
    path.write_text("\n".join(rows) + "\n")
    return path


@pytest.mark.parametrize(
    "flags",
    [
        ["--ff", "gaff2"],
        ["--ff", "openff"],
        ["--ff", "both"],
        ["--ff-family", "charmm", "--no-fit-bonded"],
        ["--ff", "cgenff", "--qm-opt"],
    ],
)
def test_scope_requires_active_cgenff_hessian(tmp_path: Path, flags: list[str], capsys) -> None:
    out = tmp_path / "job"
    args = ["--smiles", "C", "--as-is", "--dry-run", "--out", str(out)]
    with pytest.raises(SystemExit):
        cli.main([*args, *flags, "--bonded-scope", "full"])
    assert "--bonded-scope" in capsys.readouterr().err
    assert not out.exists()


def test_scope_reuses_identical_qm_plan_and_preserves_penalty_audit(tmp_path: Path) -> None:
    stream = _stream(
        tmp_path / "butane.str",
        "CCCC",
        "BONDS\nC1 C2 200 1.5 ! penalty= 10\nDIHEDRALS\nC1 C2 C3 C4 1 2 180 ! penalty= 5",
    )
    args = ["--smiles", "CCCC", "--as-is", "--dry-run", "--protein-ff", "charmm22-star"]
    records = []
    for name, flags in [("penalized", []), ("full", ["--bonded-scope", "full"])]:
        out = tmp_path / name
        assert cli.main([*args, "--out", str(out), "--cgenff-stream", str(stream), *flags]) == 0
        report = json.loads((out / "manifest.json").read_text())
        assert report["options"]["bonded_scope"] == name
        assert report["bonded"] == {"status": "planned", "scope": name}
        assert report["torsion_selection"]["included"] == [[1, 2, 3, 4]]
        records.append(report)
    assert records[0]["cgenff"]["penalty_evidence"] == records[1]["cgenff"]["penalty_evidence"]
    assert records[0]["sha256"] == records[1]["sha256"]


def test_full_scope_fits_unpenalized_bonds_and_angles(tmp_path: Path, monkeypatch) -> None:
    """Only the QM source is synthetic. Exercise actual PSF generation, MM fitting and export."""
    stream = _stream(tmp_path / "methane.str", "C", "")
    toppar = tmp_path / "toppar"
    toppar.mkdir()
    for filename in BASE_FILES:
        (toppar / filename).write_text("* test\n")
    masses = "MASS 1 C1 12.011 C\nMASS 2 H1 1.008 H\n"
    (toppar / "top_all36_cgenff.rtf").write_text(masses)
    (toppar / "par_all36_cgenff.prm").write_text(
        f"ATOMS\n{masses}BONDS\nC1 H1 260 1.07\nANGLES\nH1 C1 H1 40 109.5\n"
        "NONBONDED\nC1 0.0 -0.10 2.0\nH1 0.0 -0.03 1.0\nEND\n"
    )

    def target(folder, mol, level, **kwargs):
        xyz = mol.GetConformer().GetPositions()
        modes = internal_basis(xyz)
        return {}, Curvature(xyz, np.zeros_like(xyz), 300 * modes @ modes.T, {})

    monkeypatch.setattr(cli, "run_hessian", target)
    args = ["--smiles", "C", "--as-is", "--ff", "cgenff", "--no-water-fit", "--no-torsions"]
    args += ["--cgenff-stream", str(stream), "--toppar", str(toppar)]
    for scope in ("penalized", "full"):
        out = tmp_path / scope
        assert cli.main([*args, "--out", str(out), "--bonded-scope", scope]) == 0
        report = json.loads((out / "manifest.json").read_text())
        fit = report["bonded"]
        assert fit["scope"] == scope
        if scope == "penalized":
            assert fit["status"] == "skipped"
            assert report["parameters"] == "cgenff/LIG.str"
        else:
            assert fit["status"] == "review_required"
            assert fit["term_counts"] == {"bond": 4, "angle": 6}
            assert fit["group_counts"] == {"bond": 1, "angle": 1}
            assert report["parameters"] == "cgenff/bonded/candidate.xml"
            assert (out / report["parameters"]).is_file()
