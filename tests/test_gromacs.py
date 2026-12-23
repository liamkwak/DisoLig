import json
import shutil
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from rdkit import Chem

from disolig.geometry import embed, read_input
from disolig.gromacs import export_gromacs, export_ligand


def _model(scale: float) -> tuple[Chem.Mol, mm.System]:
    """Test ring shortcuts, an unconstrained side chain and multiple torsion forces."""
    mol, _ = embed(read_input("CCOC1CC1", None), 2, 313)
    xyz = mol.GetConformer().GetPositions() / 10
    system = mm.System()
    nb = mm.NonbondedForce()
    bonds = mm.HarmonicBondForce()
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    charges = np.linspace(-0.18, 0.18, mol.GetNumAtoms())
    for i, atom in enumerate(mol.GetAtoms()):
        system.addParticle(atom.GetMass())
        nb.addParticle(charges[i], 0.20 + i * 0.002, 0.15 + i * 0.005)
    for i, j in edges:
        bonds.addBond(i, j, np.linalg.norm(xyz[i] - xyz[j]), 250000)
    nb.createExceptionsFromBonds(edges, scale, 0.5)
    angles = mm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, 1.89, 300.0)
    for force in (nb, bonds, angles):
        system.addForce(force)
    for n in (1, 3):
        torsion = mm.PeriodicTorsionForce()
        torsion.addTorsion(0, 1, 2, 3, n, 0.12 * n, 1.2)
        system.addForce(torsion)
    return mol, system


@pytest.mark.parametrize("family, scale", [("openff", 0.8333333333), ("gaff2", 1 / 1.2)])
def test_topology_preserves_all_torsions_and_exact_pairs(
    tmp_path: Path, family: str, scale: float
) -> None:
    mol, system = _model(scale)
    folder = tmp_path / "ligand export"
    report = export_gromacs(folder, mol, system, family)
    assert report == json.loads((folder / "export.json").read_text())
    assert report["atom_names"][:4] == ["C1", "C2", "O3", "C4"]
    assert report["grompp"] is None
    assert report["counts"]["dihedrals"] == 2
    assert len(report["readback"]["source_kcal_mol"]) == 5
    assert report["readback"]["max_abs_error_kcal_mol"] < 1e-8
    defaults = (folder / "ligand.top").read_text().splitlines()[1].split()
    assert defaults[:4] == ["1", "2", "yes", "0.5"] and float(defaults[4]) == scale
    itp = (folder / "ligand.itp").read_text()
    assert "LIG 3" in itp and "[ atomtypes ]" not in itp
    # OpenMM generates 1-4 pairs from bonds on readback, so inspect the actual pair list.
    rows = itp.split("[ pairs ]", 1)[1].strip().splitlines()
    distances = Chem.GetDistanceMatrix(mol)
    expected = {frozenset((i + 1, j + 1)) for i, j in zip(*np.where(distances == 3), strict=True)}
    assert len(rows) == len(expected)
    assert {frozenset(map(int, row.split()[:2])) for row in rows} == expected
    assert all(len(row.split()) == 5 for row in rows)


@pytest.mark.parametrize("bad_force", [False, True])
def test_reject_incompatible_force_or_scaling(tmp_path: Path, bad_force: bool) -> None:
    mol, system = _model(1 / 1.2 if bad_force else 1.0)
    if bad_force:
        system.addForce(mm.CustomExternalForce("0"))
    with pytest.raises(ValueError, match="Unexpected force|1-4"):
        export_gromacs(tmp_path / "failed", mol, system, "gaff2")
    assert not (tmp_path / "failed").exists()


@pytest.mark.skipif(not shutil.which("gmx"), reason="GROMACS is optional")
def test_preprocess_with_gromacs(tmp_path: Path) -> None:
    mol, system = _model(0.8333333333)
    folder = tmp_path / "gromacs"
    report = export_gromacs(folder, mol, system, "openff", gmx="gmx")
    assert report["grompp"][1] == "grompp"
    assert (folder / "check.tpr").stat().st_size > 0


@pytest.mark.parametrize(
    "water,bonded,torsion,expected",
    [
        ("skipped", "rejected", "rejected", "openff/system.xml"),
        ("review_required", "rejected", "rejected", "water/opc/charge_candidate.xml"),
        ("review_required", "review_required", "rejected", "openff/bonded/candidate.xml"),
        ("review_required", "review_required", "review_required", "openff/fit/candidate.xml"),
    ],
)
def test_export_uses_last_successful_fit(
    tmp_path: Path, water: str, bonded: str, torsion: str, expected: str
) -> None:
    mol, system = _model(0.8333333333)
    report: dict = {
        "openff": {"fit": {"status": torsion}},
        "water": {"status": water},
        "bonded": {"status": bonded},
    }
    if water != "skipped":
        report["water"]["parameters"] = "water/opc/charge_candidate.xml"
    source = tmp_path / expected
    source.parent.mkdir(parents=True)
    source.write_text(mm.XmlSerializer.serialize(system))

    export_ligand(tmp_path, mol, "openff", report, gmx=None)

    assert report["parameters"] == expected
    assert report["gromacs"]["readback"]["max_abs_error_kcal_mol"] < 1e-8
    assert any("Torsion candidate rejected" in w for w in report["warnings"]) == (
        torsion == "rejected"
    )


def test_missing_selected_charges_cannot_silently_export_baseline(tmp_path: Path) -> None:
    mol, _ = _model(1 / 1.2)
    report: dict = {"gaff2": {}, "water": {"status": "rejected"}}
    with pytest.raises(ValueError, match="water fit"):
        export_ligand(tmp_path, mol, "gaff2", report, gmx=None)
    assert not (tmp_path / "gromacs").exists()


def test_charmm_reports_corrections_without_gromacs_conversion(tmp_path: Path) -> None:
    mol, system = _model(1.0)
    source = tmp_path / "cgenff/fit/candidate.xml"
    source.parent.mkdir(parents=True)
    source.write_text(mm.XmlSerializer.serialize(system))
    report: dict = {
        "cgenff": {"fit": {"status": "review_required"}},
        "bonded": {"status": "review_required"},
    }
    export_ligand(tmp_path, mol, "cgenff", report, gmx="unused")
    assert report["parameters"] == "cgenff/fit/candidate.xml"
    assert any("bonded correction" in w for w in report["warnings"])
    assert any("torsion correction" in w for w in report["warnings"])
    assert "gromacs" not in report and not (tmp_path / "gromacs").exists()
