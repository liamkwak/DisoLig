import json
import os
from pathlib import Path

import numpy as np
import openmm
import pytest
from rdkit import Chem

from disolig.geometry import embed
from disolig.openff import run_openff


@pytest.fixture
def acetate() -> Chem.Mol:
    mol, _ = embed(Chem.MolFromSmiles("CC(=O)[O-]"), 2, 17)
    return mol


def test_plan_needs_neither_charges_nor_openff(tmp_path, acetate, monkeypatch) -> None:
    monkeypatch.setenv("DISOLIG_OPENFF_PYTHON", str(tmp_path / "unavailable"))
    plan = run_openff(tmp_path, acetate, None, dry_run=True)
    assert plan["status"] == "planned"
    assert not (tmp_path / "system.xml").exists()


@pytest.mark.parametrize("charges", [None, np.zeros(6), np.zeros(7), np.full(7, float("nan"))])
def test_incomplete_or_inconsistent_esp_charges(tmp_path, acetate, charges) -> None:
    with pytest.raises(ValueError, match="ESP charge"):
        run_openff(tmp_path, acetate, charges)
    assert not (tmp_path / "system.xml").exists()


@pytest.mark.skipif(
    not os.getenv("DISOLIG_OPENFF_PYTHON")
    and not (Path(__file__).resolve().parents[1] / ".openff-env/bin/python").exists(),
    reason="OpenFF is an optional isolated environment",
)
def test_openff_readback_atom_order_and_custom_charges(tmp_path, acetate) -> None:
    # Deliberately use distinct test charges even for equivalent methyl hydrogens.
    charges = np.array([-0.25, 0.65, -0.81, -0.83, 0.07, 0.08, 0.09])
    run_openff(tmp_path, acetate, charges)
    info = json.loads((tmp_path / "openff.json").read_text())
    assert info["atom_names"] == ["C1", "C2", "O3", "O4", "H5", "H6", "H7"]
    assert info["net_charge_e"] == pytest.approx(-1)
    np.testing.assert_allclose(info["coordinates_angstrom"], acetate.GetConformer().GetPositions())
    system = openmm.XmlSerializer.deserialize((tmp_path / "system.xml").read_text())
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    actual = [
        nb.getParticleParameters(i)[0].value_in_unit(openmm.unit.elementary_charge)
        for i in range(nb.getNumParticles())
    ]
    np.testing.assert_allclose(actual, charges)
