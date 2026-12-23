"""Exercise the PSF and serialized OpenMM checks without installing FFParam."""

import json
import subprocess
from pathlib import Path

import openmm
import pytest
from openmm import app

from disolig.ffparam import BASE_FILES, build_psf, export_system

# Artificial four-atom chain. Values serve only as identity checks.
STREAM = """* For use with CGenFF topology and parameter files version 5.0
READ RTF CARD APPEND
RESI LIG 0
ATOM H1 HGA1 0.31
ATOM O1 OG301 -0.31
ATOM O2 OG301 -0.31
ATOM H2 HGA1 0.31
BOND H1 O1 O1 O2 O2 H2
END
READ PARAM CARD FLEX APPEND
END
"""

PSF = """PSF

1 !NTITLE
 REMARKS Illustrative test data

4 !NATOM
1 LIG 1 LIG H1 HGA1 0.31 1.008 0
2 LIG 1 LIG O1 OG301 -0.31 15.999 0
3 LIG 1 LIG O2 OG301 -0.31 15.999 0
4 LIG 1 LIG H2 HGA1 0.31 1.008 0

3 !NBOND
1 2 2 3 3 4

2 !NTHETA
1 2 3 2 3 4

1 !NPHI
1 2 3 4

0 !NIMPHI

"""


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    psf = tmp_path / "LIG.psf"
    stream = tmp_path / "LIG.str"
    psf.write_text(PSF)
    stream.write_text(STREAM)
    toppar = tmp_path / "toppar"
    toppar.mkdir()
    for name in BASE_FILES:
        (toppar / name).write_text("* Charmm General Force Field v. 5.0\n")
    return tmp_path / "out", stream, psf, toppar


@pytest.mark.parametrize(
    "before,after,error",
    [
        ("LIG H1", "LIG H3", "atom names"),
        ("OG301", "OG302", "atom type"),
        ("-0.31", "-0.32", "charge"),
        ("2 3 3 4", "2 3 2 4", "bonds"),
        ("1 !NPHI\n1 2 3 4", "0 !NPHI\n", "dihedrals"),
    ],
)
def test_rejects_mismatched_psf(inputs, before, after, error) -> None:
    inputs[2].write_text(PSF.replace(before, after, 1))
    with pytest.raises(ValueError, match=error):
        export_system(*inputs)


def test_rejects_cgenff_version_mismatch(inputs) -> None:
    inputs[1].write_text(STREAM.replace("5.0", "4.6"))
    with pytest.raises(ValueError, match="version mismatch"):
        export_system(*inputs)


def test_generate_psf_branch_improper_and_order(inputs) -> None:
    output, stream, _, toppar = inputs
    stream.write_text(STREAM.replace("O2 H2", "O1 H2\nIMPR O1 H2 O2 H1"))
    (toppar / "top_all36_cgenff.rtf").write_text("MASS 1 HGA1 1.008 H\nMASS 2 OG301 15.999 O\n")
    generated = build_psf(output, stream, toppar)
    psf = app.CharmmPsfFile(str(generated))
    assert [a.name for a in psf.atom_list] == ["H1", "O1", "O2", "H2"]
    assert len(psf.angle_list) == 3
    assert len(psf.dihedral_list) == 0
    assert len(psf.improper_list) == 1
    imp = psf.improper_list[0]
    assert [a.name for a in (imp.atom1, imp.atom2, imp.atom3, imp.atom4)] == [
        "O1",
        "H2",
        "O2",
        "H1",
    ]


def test_generation_rejects_unhandled_rtf_directive(inputs) -> None:
    output, stream, _, toppar = inputs
    stream.write_text(STREAM.replace("BOND", "CMAP H1 O1 O2 H2 H1 O1 O2 H2\nBOND"))
    with pytest.raises(ValueError, match="CMAP"):
        build_psf(output, stream, toppar)
    assert not (output / "LIG.psf").exists()


def test_direct_openmm_combines_base_and_ligand_terms(inputs) -> None:
    output, stream, _, toppar = inputs
    (toppar / "par_all36_cgenff.prm").write_text(
        """* Charmm General Force Field v. 5.0
ATOMS
MASS 1 HGA1 1.008 H
MASS 2 OG301 15.999 O
BONDS
HGA1 OG301 100.0 1.0
OG301 OG301 100.0 1.5
ANGLES
HGA1 OG301 OG301 40.0 105.0
NONBONDED
HGA1 0.0 -0.04 1.0
OG301 0.0 -0.12 1.6
END
"""
    )
    stream.write_text(
        STREAM.rstrip().removesuffix("END") + "DIHEDRALS\nHGA1 OG301 OG301 HGA1 0.45 2 180\nEND\n"
    )
    (toppar / "top_all36_cgenff.rtf").write_text("MASS 1 HGA1 1.008 H\nMASS 2 OG301 15.999 O\n")
    generated = build_psf(output, stream, toppar)
    info = export_system(output, stream, generated, toppar, engine="openmm")
    assert info["engine"] == "openmm"
    system = openmm.XmlSerializer.deserialize((output / "system.xml").read_text())
    torsion = next(f for f in system.getForces() if isinstance(f, openmm.PeriodicTorsionForce))
    *_, n, phase, k = torsion.getTorsionParameters(0)
    assert n == 2
    assert phase.value_in_unit(openmm.unit.degree) == pytest.approx(180)
    assert k.value_in_unit(openmm.unit.kilocalorie_per_mole) == pytest.approx(0.45)


@pytest.mark.parametrize("first_charge", [0.31, 0.33])
def test_reads_serialized_system_and_verifies_charges(inputs, monkeypatch, first_charge) -> None:
    def simulate_export(args, *, cwd, **kwargs):
        system = openmm.System()
        nb = openmm.NonbondedForce()
        bonds = openmm.HarmonicBondForce()
        for mass, q in [(1.008, first_charge), (15.999, -0.31), (15.999, -0.31), (1.008, 0.31)]:
            system.addParticle(mass)
            nb.addParticle(q, 0.2, 0.1)
        for i in range(3):
            bonds.addBond(i, i + 1, 0.15, 100)
        system.addForce(nb)
        system.addForce(bonds)
        (cwd / "export.xml").write_text(openmm.XmlSerializer.serialize(system))
        metadata = {
            "ffparam": "test",
            "openmm": openmm.__version__,
            "atom_names": ["H1", "O1", "O2", "H2"],
        }
        (cwd / "versions.json").write_text(json.dumps(metadata))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", simulate_export)
    xml = inputs[0] / "system.xml"
    if first_charge != 0.31:
        with pytest.raises(ValueError, match="mass or charge"):
            export_system(*inputs)
        assert not xml.exists()
    else:
        info = export_system(*inputs)
        assert info["net_charge_e"] == 0
        assert openmm.XmlSerializer.deserialize(xml.read_text()).getNumParticles() == 4
