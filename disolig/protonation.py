"""Predict solution protonation states locally with pKasso and MolGpKa."""

import json
import math
import os
import subprocess
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def _predict(smiles: str, ph: float) -> dict:
    from pkasso import protonate

    strings, mols = protonate(
        smiles,
        pH=ph,
        name="LIG",
        model={"molgpka": {}},
        nthreads=1,
        cutoff_export=0.0,
        strip_fragments=False,
        tautomer_search=False,
    )
    states = []
    for smi, mol in zip(strings, mols, strict=True):
        charge = Chem.GetFormalCharge(mol)
        if charge != float(mol.GetProp("net_charge")):
            raise ValueError("pKasso charge disagrees with the molecular graph")
        states.append(
            {
                "smiles": smi,
                "charge": charge,
                "probability": float(mol.GetProp("Probability")),
            }
        )
    return {"version": version("pkasso"), "states": states}


def _neutral_form(mol: Chem.Mol) -> str:
    """Compare isomeric SMILES after the same normalization used by pKasso."""
    mol = rdMolStandardize.Normalize(mol)
    mol = rdMolStandardize.Uncharger(force=True).uncharge(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _select(original: Chem.Mol, states: list[dict]) -> dict:
    probabilities = [s["probability"] for s in states]
    if not all(0 <= p <= 1 for p in probabilities) or not math.isclose(
        math.fsum(probabilities), 1.0, abs_tol=1e-6
    ):
        raise ValueError("Missing or invalid pKasso probability distribution")
    best = max(states, key=lambda s: s["probability"])
    selected = Chem.MolFromSmiles(best["smiles"])
    if selected is None or Chem.GetFormalCharge(selected) != best["charge"]:
        raise ValueError("Invalid pKasso SMILES or inconsistent formal charge")
    if _neutral_form(original) != _neutral_form(selected):
        raise ValueError(
            "Cannot verify retention of molecular structure and stereochemistry "
            "after protonation. Supply an explicit microstate for review."
        )
    return best


def predict_state(workdir: Path, smiles: str, ph: float) -> dict:
    """Retain all reported microstates and select the most probable for MD."""
    if not math.isfinite(ph):
        raise ValueError("pH must be finite")
    original = Chem.MolFromSmiles(smiles)
    if original is None or len(Chem.GetMolFrags(original)) != 1:
        raise ValueError("pKasso requires one connected molecule")
    # Isolate the ML dependencies from the MD stack, including when both are
    # installed in the same interpreter. Pass SMILES via stdin, never a shell.
    python = os.environ.get("DISOLIG_PKASSO_PYTHON", sys.executable)
    workdir.mkdir(parents=True, exist_ok=True)
    log = workdir / "pkasso.log"
    with log.open("w", encoding="utf-8") as stderr:
        run = subprocess.run(
            [python, "-B", str(Path(__file__).resolve())],
            check=False,
            cwd=workdir,
            input=json.dumps([smiles, ph]),
            text=True,
            stdout=subprocess.PIPE,
            stderr=stderr,
        )
    if run.returncode:
        raise RuntimeError(
            f"pKasso failed. See {log}. Install pkasso or set "
            "DISOLIG_PKASSO_PYTHON to the Python executable with pKasso installed."
        )
    data = json.loads(run.stdout)
    best = _select(original, data["states"])
    warnings = [
        "pKasso predicts solution populations. Review binding-site effects and alternative tautomers."
    ]
    if best["probability"] <= 0.5:
        warnings.append("No predicted state has a majority of the population.")
    result = {
        "method": "pKasso",
        "model": "MolGpKa",
        "ph": ph,
        "input_smiles": smiles,
        "tautomer_search": False,
        "cutoff_export": 0.0,
        "warnings": warnings,
        **data,
        **best,
    }
    (workdir / "protonation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        prediction = _predict(*json.load(sys.stdin))
    json.dump(prediction, sys.stdout, allow_nan=False)
