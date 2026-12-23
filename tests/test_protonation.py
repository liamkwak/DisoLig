import json
import os
from importlib.util import find_spec
from pathlib import Path

import pytest
from rdkit import Chem

from disolig.cli import main
from disolig.protonation import _select


@pytest.mark.parametrize("smiles", ["C[C@@H]([NH3+])CO", "CC([NH3+])CO", "CCC([NH3+])O"])
def test_rejects_changed_stereo_or_structure(smiles: str) -> None:
    original = Chem.MolFromSmiles("C[C@H](N)CO")
    states = [{"smiles": smiles, "probability": 1, "charge": 1}]
    with pytest.raises(ValueError, match="structure and stereochemistry"):
        _select(original, states)


@pytest.mark.parametrize("probability, charge", [(0.25, -1), (float("nan"), -1), (1.0, 0)])
def test_rejects_inconsistent_predictions(probability: float, charge: int) -> None:
    original = Chem.MolFromSmiles("CC(=O)O")
    states = [{"smiles": "CC(=O)[O-]", "probability": probability, "charge": charge}]
    with pytest.raises(ValueError):
        _select(original, states)


def test_population_ranking_preserves_chiral_zwitterion() -> None:
    original = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
    states = [
        {"smiles": "C[C@H](N)C(=O)[O-]", "probability": 0.2, "charge": -1},
        {"smiles": "C[C@H]([NH3+])C(=O)[O-]", "probability": 0.8, "charge": 0},
    ]
    assert _select(original, states) == states[1]


@pytest.mark.parametrize("flags, ph", [([], 7.4), (["--ph", "0"], 0.0), (["--as-is"], None)])
def test_protonation_choice_reaches_preparation(tmp_path: Path, monkeypatch, flags, ph) -> None:
    calls = []

    def predict(folder, smiles, requested_ph):
        calls.append(requested_ph)
        return {"smiles": "CC(=O)[O-]", "charge": -1, "method": "pKasso"}

    monkeypatch.setattr("disolig.geometry.predict_state", predict)
    out = tmp_path / "plan"
    assert main(["--smiles", "CC(=O)O", "--dry-run", "--out", str(out), *flags]) == 0
    report = json.loads((out / "manifest.json").read_text())
    assert report["options"]["ph"] == ph
    assert calls == ([] if ph is None else [ph])
    assert report["ligand"]["charge"] == (0 if ph is None else -1)


def test_explicit_ph_conflicts_with_as_is(tmp_path: Path) -> None:
    out = tmp_path / "invalid"
    with pytest.raises(SystemExit) as exc:
        main(["--smiles", "CO", "--ph", "7.4", "--as-is", "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()


@pytest.mark.skipif(
    not os.getenv("DISOLIG_PKASSO_PYTHON") and find_spec("pkasso") is None,
    reason="pKasso is optional",
)
def test_real_pkasso_acetic_acid(tmp_path: Path) -> None:
    out = tmp_path / "acetate"
    assert main(["--smiles", "CC(=O)O", "--dry-run", "--out", str(out)]) == 0
    prediction = json.loads((out / "manifest.json").read_text())["ligand"]["state"]
    assert prediction["method"] == "pKasso" and prediction["ph"] == 7.4
    assert prediction["smiles"] == "CC(=O)[O-]"
    assert prediction["charge"] == -1
    assert {s["charge"] for s in prediction["states"]} >= {0, -1}
    assert json.loads((out / "protonation.json").read_text()) == prediction
