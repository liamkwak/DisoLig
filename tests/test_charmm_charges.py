"""Artificial ligand systems. No force field parameters are distributed."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from disolig.charmm import parse_stream
from disolig.charmm_charges import check_water_nbfix, export_charmm_charges
from disolig.ffparam import BASE_FILES
from disolig.geometry import embed, read_input
from disolig.mechanics import _energies

_OLD = np.array([-0.09, 0.21, -0.24, 0.0, 0.03, 0.03, 0.06])
_NEW = np.array([-0.09, 0.21, -0.24, 0.040000369, 0.0, 0.020000344, 0.059999287])


def _model(mol: Chem.Mol, charges: np.ndarray) -> tuple[mm.System, mm.NonbondedForce]:
    system = mm.System()
    nb = mm.NonbondedForce()
    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    ub = mm.HarmonicBondForce()
    improper = mm.CustomTorsionForce("k*sin(theta)^2")
    improper.addPerTorsionParameter("k")
    improper.addTorsion(1, 0, 2, 6, [45])
    coords = mol.GetConformer()
    ub.addBond(0, 2, rdMolTransforms.GetBondLength(coords, 0, 2) / 10, 1500)
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    for i, atom in enumerate(mol.GetAtoms()):
        system.addParticle(atom.GetMass())
        nb.addParticle(charges[i], 0.25, 0.1)
        for a, b in combinations((n.GetIdx() for n in atom.GetNeighbors()), 2):
            angles.addAngle(a, i, b, rdMolTransforms.GetAngleRad(coords, a, i, b), 300)
    for i, j in edges:
        bonds.addBond(i, j, rdMolTransforms.GetBondLength(coords, i, j) / 10, 250000)
    nb.createExceptionsFromBonds(edges, 1, 1)
    # Optional 1-4 LJ terms differ from the standard mixing rules. One pair
    # starts with *both* zero LJ and zero electrostatics, yet must be updated.
    for index in range(nb.getNumExceptions()):
        i, j, product, _, _ = nb.getExceptionParameters(index)
        if Chem.GetDistanceMatrix(mol)[i, j] == 3:
            nb.setExceptionParameters(index, i, j, product, 0.227, 0 if {i, j} == {2, 3} else 0.055)
    for force in (bonds, angles, ub, improper, mm.CMAPTorsionForce(), nb):
        system.addForce(force)
    return system, nb


def _fixture(folder: Path) -> tuple[Chem.Mol, Path, list[str]]:
    mol, _ = embed(read_input("CC=O", None), 1, 421)
    names = ["C1", "C2", "O3", "H4", "H5", "H6", "H7"]
    stream = folder / "LIG.str"
    stream.write_text(
        "read rtf card append\nRESI LIG 0\n"
        + "".join(
            f"  atom {atom} {atom[0]}T   {q} ! 2.3\n" for atom, q in zip(names, _OLD, strict=True)
        )
        + "BOND C1 C2 C1 H4 C1 H5 C1 H6 C2 H7\nDOUB C2 O3\n"
        + "IMPR C2 C1 O3 H7\nEND\nread param card flex append\n"
        + "BONDS\nCT HT 10.0 1.1 ! penalty= 6\nEND\nRETURN\n"
    )
    return mol, stream, names


def test_charge_export_matches_independent_construction_and_preserves_source(
    tmp_path: Path,
) -> None:
    mol, stream, names = _fixture(tmp_path)
    source = stream.read_text()
    system, nb = _model(mol, _OLD)
    baseline = mm.XmlSerializer.serialize(system)
    report = export_charmm_charges(tmp_path, mol, system, _NEW, stream, names)
    assert report == json.loads((tmp_path / "charge_candidate.json").read_text())
    assert report["status"] == "review_required" and report["candidate_smoke_test"]["steps"] == 20
    assert report["unscaled_14_pairs"] == 6
    assert report["excluded_pairs"] == nb.getNumExceptions() - 6
    assert report["net_charge_if_rounded_to_6_decimals_e"] == pytest.approx(-1e-6)
    assert stream.read_text() == source and mm.XmlSerializer.serialize(system) == baseline
    revised = (tmp_path / report["stream"]).read_text()
    assert revised.endswith(source[source.index("BOND C1") :])
    assert revised.count("! 2.3") == len(names)
    assert parse_stream(revised)["charges"] == dict(zip(names, _NEW, strict=True))
    loaded = mm.XmlSerializer.deserialize((tmp_path / report["file"]).read_text())
    expected, _ = _model(mol, _NEW)
    assert mm.XmlSerializer.serialize(expected) == mm.XmlSerializer.serialize(loaded)
    xyz = mol.GetConformer().GetPositions()
    poses = np.array([xyz, xyz * 1.04])
    np.testing.assert_allclose(_energies(loaded, poses), _energies(expected, poses), atol=1e-10)
    assert not np.allclose(_energies(system, poses), _energies(loaded, poses))


@pytest.mark.parametrize(
    "fault",
    ["custom", "offset", "exception_offset", "mass", "exclusion", "1-4", "bond", "source", "path"],
)
def test_unsafe_inputs_block_charge_export(tmp_path: Path, fault: str) -> None:
    mol, stream, names = _fixture(tmp_path)
    system, nb = _model(mol, _OLD)
    if fault == "custom":
        system.addForce(mm.CustomNonbondedForce("0"))
    elif fault in ("offset", "exception_offset"):
        nb.addGlobalParameter("parameter", 0)
        if fault == "offset":
            nb.addParticleParameterOffset("parameter", 0, 0.1, 0, 0)
        else:
            nb.addExceptionParameterOffset("parameter", 0, 0.1, 0, 0)
    elif fault == "mass":
        system.setParticleMass(1, 15.0)
    elif fault == "bond":
        system.removeForce(0)
    elif fault == "source":
        stream.write_text(stream.read_text().replace("-0.09", "-0.08").replace("0.21", "0.20"))
    elif fault == "path":
        names.reverse()
    else:
        for idx in range(nb.getNumExceptions()):
            i, j, qq, sigma, epsilon = nb.getExceptionParameters(idx)
            if fault == "1-4" and qq.value_in_unit(unit.elementary_charge**2) != 0:
                nb.setExceptionParameters(idx, i, j, qq / 1.2, sigma, epsilon)
                break
            if fault == "exclusion" and Chem.GetDistanceMatrix(mol)[i, j] == 2:
                nb.setExceptionParameters(idx, i, j, qq, sigma, 0.01)
                break
    with pytest.raises(ValueError, match="CHARMM|atom names"):
        export_charmm_charges(tmp_path, mol, system, _NEW, stream, names)
    assert not list(tmp_path.glob("charge_candidate.*"))


@pytest.mark.parametrize("charges", [np.full(7, np.nan), np.ones(7), np.zeros(6)])
def test_wrong_charge_set_is_rejected(tmp_path: Path, charges: np.ndarray) -> None:
    mol, stream, names = _fixture(tmp_path)
    system, _ = _model(mol, _OLD)
    with pytest.raises(ValueError, match="formal charge"):
        export_charmm_charges(tmp_path, mol, system, charges, stream, names)


def _water_fixture(folder: Path) -> Path:
    """Tiny CHARMM files parsed by OpenMM, including late water type definitions."""
    for name in BASE_FILES:
        (folder / name).write_text("! Empty fixture\n")
    (folder / "top_all36_cgenff.rtf").write_text(
        "MASS 1 CX 12 C\nMASS 2 CXA 12 C\nMASS 3 ION 23 NA\nEND\n"
    )
    (folder / "par_all36_cgenff.prm").write_text(
        "NONBONDED\nCX 0 -0.25 1.0\nCXA 0 -0.25 1.1\nION 0 -0.3 1.1\n"
        "NBFIX\nION CX -0.12 1.7\nOT CXA -0.2 1.8\n! CX OT -0.8 4.5\nEND\n"
    )
    (folder / "toppar_water_ions.str").write_text(
        "READ RTF CARD APPEND\nMASS 4 OT 16 O\nMASS 5 HT 1 H\nEND\n"
        "READ PARAM CARD FLEX APPEND\nNONBONDED\nOT 0 -0.16 2.0\nHT 0 -0.04 0.25\n"
        "NBFIX\nOT ION -0.24 1.9\nEND\nRETURN\n"
    )
    # This unrelated stream is not part of the active force field.
    (folder / "other.str").write_text("READ PARAM CARD APPEND\nNBFIX\nCX HT -0.9 2.0\nEND\n")
    stream = folder / "ligand input.txt"
    stream.write_text(
        "READ RTF CARD APPEND\nRESI LIG 0\nATOM C1 CX 0\nATOM C2 CX 0\nBOND C1 C2\nEND\n"
        "READ PARAM CARD FLEX APPEND\nNBFIX\nCX OT -0.2 3.0 -0.8 4.0\nEND\nRETURN\n"
    )
    return stream


def test_only_actual_intermolecular_override_matters(tmp_path: Path) -> None:
    stream = _water_fixture(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = check_water_nbfix(tmp_path, stream)
    assert report["ligand_types"] == ["CX"] and report["checked_pairs"] == 2
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize(
    "source,record,water",
    [
        ("par_all36_cgenff.prm", "HT CX -0.18 1.25", "HT"),
        ("toppar_water_ions.str", "CX HT -0.1 1.9", "HT"),
        ("ligand input.txt", "ot cx -0.3 3.0", "OT"),
    ],
)
def test_block_mismatched_ligand_water_mixing(
    tmp_path: Path, source: str, record: str, water: str
) -> None:
    stream = _water_fixture(tmp_path)
    path = tmp_path / source
    prefix, end = path.read_text().rsplit("END\n", 1)
    path.write_text(prefix + record + "\nEND\n" + end)
    with pytest.raises(ValueError, match=f"NBFIX.*CX/{water}"):
        check_water_nbfix(tmp_path, stream)
