"""State screening against synthetic populations with known stereochemistry."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from disolig.states import select_states


@pytest.fixture
def candidates(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    # Deliberately unsorted. The two net-neutral microstates differ chemically.
    states = [
        {"smiles": "C[C@H](N)C(=O)O", "charge": 0, "probability": 0.15},
        {"smiles": "C[C@H]([NH3+])C(=O)[O-]", "charge": 0, "probability": 0.5},
        {"smiles": "C[C@H](N)C(=O)[O-]", "charge": -1, "probability": 0.3},
        {"smiles": "C[C@H]([NH3+])C(=O)O", "charge": 1, "probability": 0.05},
    ]

    def predict(folder: Path, smiles: str, ph: float) -> dict:
        return {
            "method": "pKasso",
            "model": "MolGpKa",
            "ph": ph,
            "version": "fixture",
            "tautomer_search": False,
            "warnings": ["solution only"],
            "states": states,
        }

    monkeypatch.setattr("disolig.states.predict_state", predict)
    return states


def test_threshold_limit_and_population_accounting(tmp_path: Path, candidates: list[dict]) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))
    out = tmp_path / "states"
    selected, report = select_states(out, mol, 9.6, min_population=0.15, max_states=2)
    assert [s["id"] for s in selected] == ["state-01", "state-02"]
    assert [s["probability"] for s in selected] == [0.5, 0.3]
    assert [s["charge"] for s in selected] == [0, -1]
    assert report["retained_probability"] == pytest.approx(0.8)
    assert report["omitted_probability"] == pytest.approx(0.2)
    assert report["truncated"]
    assert any("max_states" in w for w in report["warnings"])
    assert "solution only" in report["warnings"]
    assert json.loads((out / "summary.json").read_text()) == report
    with (out / "states.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["reason"] for row in rows] == [
        "retained",
        "retained",
        "max_states",
        "below_threshold",
    ]
    assert rows[0]["charge"] == rows[2]["charge"] == "0"
    assert rows[0]["hbd"] == "1" and rows[2]["hbd"] == "2"
    assert rows[0]["tpsa_angstrom2"] != rows[2]["tpsa_angstrom2"]


def test_fallback_preserves_unfiltered_probability(tmp_path: Path, candidates: list[dict]) -> None:
    states, meta = select_states(
        tmp_path / "states",
        Chem.MolFromSmiles("C[C@H](N)C(=O)O"),
        6.0,
        min_population=0.7,
        max_states=3,
    )
    assert len(states) == 1 and states[0]["probability"] == 0.5
    assert meta["omitted_probability"] == 0.5
    assert any("most probable" in w for w in meta["warnings"])


def test_repeated_isomeric_smiles_do_not_duplicate_work(
    tmp_path: Path, candidates: list[dict]
) -> None:
    candidates[0]["smiles"] = "C[C@@H](C(=O)[O-])[NH3+]"
    selected, meta = select_states(
        tmp_path / "states",
        Chem.MolFromSmiles("C[C@H](N)C(=O)O"),
        6.0,
        min_population=0,
        max_states=3,
    )
    assert len(selected) == 3 and selected[0]["probability"] == pytest.approx(0.65)
    assert not meta["truncated"] and meta["omitted_probability"] == 0
    assert any("combined" in w for w in meta["warnings"])


@pytest.mark.parametrize(
    "bad",
    [
        {"smiles": "C[C@@H]([NH3+])C(=O)O"},
        {"smiles": "C[NH2+]CC(=O)O"},
        {"smiles": "CC([NH3+])C(=O)O"},
        {"charge": 0},
        {"probability": float("nan")},
    ],
)
def test_invalid_minor_state_is_detected_before_filtering(
    tmp_path: Path, candidates: list[dict], bad: dict
) -> None:
    candidates[-1].update(bad)
    with pytest.raises(ValueError):
        select_states(
            tmp_path / "states",
            Chem.MolFromSmiles("C[C@H](N)C(=O)O"),
            7.4,
            min_population=0.3,
            max_states=1,
        )
    assert not (tmp_path / "states/states.csv").exists()


def test_explicit_state_preserves_original_pose_without_prediction(tmp_path: Path) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)NCC[NH3+]"))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=42) == 0
    positions = mol.GetConformer().GetPositions().copy()
    result, report = select_states(tmp_path / "states", mol, None, min_population=1, max_states=1)
    assert report["method"] == "as-is"
    assert report["retained_probability"] is report["omitted_probability"] is None
    assert result[0]["probability"] is None and result[0]["charge"] == 1
    assert result[0]["hba"] == 1 and result[0]["rotatable_bonds"] == 2
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), positions)


@pytest.mark.parametrize(
    "ph, threshold, limit", [(7, -0.1, 1), (7, 1.01, 1), (7, 0, 0), (float("nan"), 0.1, 2)]
)
def test_invalid_selection_options(tmp_path: Path, ph: float, threshold: float, limit: int) -> None:
    with pytest.raises(ValueError):
        select_states(
            tmp_path / "invalid",
            Chem.MolFromSmiles("CCO"),
            ph,
            min_population=threshold,
            max_states=limit,
        )
    assert not (tmp_path / "invalid").exists()
