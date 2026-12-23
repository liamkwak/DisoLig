import json
import shutil
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem.rdDistGeom import EmbedMolecule

from disolig.amber import (
    _check_parameters,
    _normalize_mol2,
    _validate_topology,
    run_amber,
)


@pytest.fixture
def ethylammonium() -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles("CC[NH3+]"))
    assert EmbedMolecule(mol, randomSeed=42) == 0
    return mol


def test_plan_preserves_state_without_executables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ethylammonium: Chem.Mol
) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ValueError, match="charge"):
        run_amber(tmp_path, ethylammonium, 0, dry_run=True)
    report = run_amber(tmp_path, ethylammonium, 1, dry_run=True)
    assert report["status"] == "planned"
    assert not (tmp_path / "ligand.prmtop").exists()
    saved = Chem.MolFromMolFile(str(tmp_path / "input.sdf"), removeHs=False)
    assert Chem.MolToSmiles(saved) == Chem.MolToSmiles(ethylammonium)
    command = json.loads((tmp_path / "commands.json").read_text())[0]
    assert command[command.index("-nc") + 1] == "1"


def test_reject_placeholder_frcmod(tmp_path: Path) -> None:
    params = tmp_path / "ligand.frcmod"
    params.write_text(
        "remark\nMASS\nBOND\nc3-o  0.0  0.0  ATTN, need revision\nANGLE\nDIHE\nIMPROPER\nNONBON\n"
    )
    with pytest.raises(RuntimeError, match="Unresolved GAFF2"):
        _check_parameters(params)


def test_small_residual_preserves_equivalent_charges(tmp_path: Path) -> None:
    raw = (
        "@<TRIPOS>ATOM\n"
        "1 O1 0 0 0 oh 1 LIG -0.801\n"
        "2 H1 0 0 1 ho 1 LIG 0.400\n"
        "3 H2 0 1 0 ho 1 LIG 0.400\n"
        "@<TRIPOS>BOND\n"
    )
    path = tmp_path / "ligand.mol2"
    path.write_text(raw)
    with pytest.raises(RuntimeError, match="inconsistent"):
        _normalize_mol2(tmp_path, 3, -1)
    info = _normalize_mol2(tmp_path, 3, 0)
    assert info["raw_net_charge_e"] == pytest.approx(-0.001)
    assert (tmp_path / "ligand.raw.mol2").read_text() == raw
    charges = [float(row.split()[8]) for row in path.read_text().splitlines()[1:4]]
    assert sum(charges) == pytest.approx(0, abs=1e-9)
    assert charges[1] == charges[2]


@pytest.mark.skipif(
    not all(shutil.which(name) for name in ("antechamber", "parmchk2", "tleap")),
    reason="AmberTools is optional",
)
def test_real_gaff2_and_detect_swapped_atoms(tmp_path: Path, ethylammonium: Chem.Mol) -> None:
    result = run_amber(tmp_path, ethylammonium, 1)
    assert result["checks"]["net_charge_e"] == pytest.approx(1, abs=1e-5)
    assert result["checks"]["bond_count"] == ethylammonium.GetNumBonds()
    # Swap two carbons without changing the net charge or element order.
    order = [1, 0, *range(2, ethylammonium.GetNumAtoms())]
    with pytest.raises(RuntimeError, match="atom order"):
        _validate_topology(tmp_path, Chem.RenumberAtoms(ethylammonium, order), 1)
