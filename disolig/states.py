"""Rank molecular protonation states before independent MD parameterizations."""

import csv
import json
import math
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from .geometry import check_graph
from .protonation import _neutral_form, predict_state


def _describe(mol: Chem.Mol, probability: float | None) -> dict:
    """Use RDKit's default N/O TPSA and strict rotatable bond definition."""
    return {
        "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "charge": Chem.GetFormalCharge(mol),
        "probability": probability,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "tpsa_angstrom2": rdMolDescriptors.CalcTPSA(mol, includeSandP=False),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol, strict=True),
    }


def _rank(original: Chem.Mol, candidates: list[dict], warnings: list[str]) -> list[dict]:
    """Validate all predictions before filtering, including low-population states."""
    expected = _neutral_form(original)
    unique: dict[str, dict] = {}
    for index, state in enumerate(candidates, 1):
        mol = Chem.MolFromSmiles(state["smiles"])
        check_graph(mol)
        if Chem.GetFormalCharge(mol) != state["charge"]:
            raise ValueError(f"pKasso state {index} has an inconsistent formal charge")
        if _neutral_form(mol) != expected:
            raise ValueError(
                f"pKasso state {index} changed the molecular structure or stereochemistry"
            )
        p = state["probability"]
        if not 0 <= p <= 1:
            raise ValueError(f"Invalid pKasso probability for state {index}")
        key = Chem.MolToSmiles(mol, isomericSmiles=True)
        if key in unique:
            unique[key]["probability"] += p
        else:
            unique[key] = _describe(mol, p)
    if not math.isclose(math.fsum(s["probability"] for s in unique.values()), 1.0, abs_tol=1e-6):
        raise ValueError("Incomplete pKasso probability distribution")
    if len(unique) < len(candidates):
        warnings.append("Identical isomeric SMILES were combined by adding their probabilities.")
    return sorted(unique.values(), key=lambda s: -s["probability"])


def select_states(
    folder: Path,
    original: Chem.Mol,
    ph: float | None,
    *,
    min_population: float,
    max_states: int,
) -> tuple[list[dict], dict]:
    """Return retained states and an audit of the full solution-state distribution.

    The threshold includes equality. The limit is applied after filtering. Each
    reported fraction uses the original solution population as its denominator.
    In as-is mode the caller should pass the original molecule on for preparation
    because the SMILES field records identity only and cannot preserve a pose.
    """
    if not 0 <= min_population <= 1:
        raise ValueError("min_population must be a fraction between 0 and 1")
    if not isinstance(max_states, int) or isinstance(max_states, bool) or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    if ph is not None and not 0 <= ph <= 14:
        raise ValueError("pH must be finite and between 0 and 14")
    check_graph(original)
    graph = Chem.RemoveHs(original)
    folder.mkdir(parents=True, exist_ok=False)
    files = ["states.csv", "summary.json"]
    warnings: list[str] = []
    if ph is None:
        meta: dict = {"method": "as-is", "model": None, "ph": None}
        ranked = [_describe(graph, None)]
        warnings.append(
            "Using the supplied protonation and tautomer. Solution and bound populations are unknown."
        )
    else:
        prediction = predict_state(folder, Chem.MolToSmiles(graph), ph)
        meta = {
            k: v
            for k, v in prediction.items()
            if k not in {"states", "smiles", "charge", "probability", "warnings"}
        }
        warnings.extend(prediction["warnings"])
        ranked = _rank(graph, prediction["states"], warnings)
        files.extend(["protonation.json", "pkasso.log"])
        if original.GetNumConformers() and original.GetConformer().Is3D():
            warnings.append(
                "The pH workflow rebuilds each state from SMILES. Check new atom indices."
            )

    eligible = sum(ph is None or state["probability"] >= min_population for state in ranked)
    if not eligible:
        warnings.append("No state met min_population. Retained the most probable state for review.")
    if eligible > max_states:
        warnings.append(f"max_states omitted {eligible - max_states} qualifying state(s).")
    count = min(max(1, eligible), max_states)
    rows = []
    for rank, state in enumerate(ranked, 1):
        if rank <= count:
            reason = "retained" if eligible else "below_threshold_fallback"
        else:
            reason = "max_states" if rank <= eligible else "below_threshold"
        rows.append(
            {"id": f"state-{rank:02d}", **state, "retained": rank <= count, "reason": reason}
        )
    selected = rows[:count]
    report = {
        **meta,
        "rdkit": rdBase.rdkitVersion,
        "input_smiles": Chem.MolToSmiles(graph),
        "min_population": min_population,
        "max_states": max_states,
        "state_count": len(rows),
        "retained_count": count,
        "truncated": count < len(rows),
        "retained_probability": math.fsum(r["probability"] for r in selected)
        if ph is not None
        else None,
        "omitted_probability": math.fsum(r["probability"] for r in rows[count:])
        if ph is not None
        else None,
        "states": selected,
        "warnings": warnings,
        "files": files,
    }
    if report["truncated"]:
        warnings.append(
            f"Omitted solution population {report['omitted_probability']:.6g}. "
            "Retained probabilities use the full distribution."
        )
    with (folder / "states.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return selected, report
