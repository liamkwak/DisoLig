"""Compare unmodified CGenFF with two bonded fits to the same validated QM data.

The bonded control leaves charges and torsions alone. A complete comparison
uses one common water fit and reoptimizes torsions separately for each branch.
No electronic structure program is launched by this module.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import openmm as mm
from rdkit import Chem

from .bonded import fit_bonded
from .bonded_benchmark import score_model
from .curvature import Curvature
from .geometry import check_geometry
from .joint import fit_joint
from .qm import Scan
from .water_fit import _parameters

LABELS = {
    "cgenff": "Original CGenFF",
    "penalized": "Penalized terms",
    "full": "Full regularized fit",
}


def _read_fit(folder: Path, report: dict) -> tuple[Path, mm.System]:
    if report["status"] not in {"review_required", "rejected"}:
        raise ValueError("Unknown fit status")
    name = "candidate.xml" if report["status"] == "review_required" else "rejected.xml"
    path = folder / name
    return path, mm.XmlSerializer.deserialize(path.read_text())


def _score_row(key: str, entry: dict) -> dict:
    row = {"model": key, "status": entry["status"], "error": entry.get("error", "")}
    if "scores" not in entry:
        return row
    scores = entry["scores"]
    torsions = scores["torsions"]
    fit = entry.get("bonded_fit", {})
    row.update(
        variables=fit.get("variables", 0),
        bound_hits=len(fit.get("groups_at_bounds", [])),
        **scores["local"],
        bond_rmse_A=scores["geometry"]["bond_rmse_angstrom"],
        angle_rmse_deg=scores["geometry"]["angle_rmse_deg"],
        smoke=scores["smoke_test"]["status"],
        **entry.get("water", {}),
    )
    if torsions:
        for split in ("training", "held_out"):
            row[f"{split}_n"] = torsions[split]["n"]
            row[f"{split}_rmse_kcal_mol"] = torsions[split]["rmse_kcal_mol"]
        for p in torsions["profiles"]:
            row[f"profile_{p['profile']}_held_out_rmse_kcal_mol"] = p["held_out"]["rmse_kcal_mol"]
    return row


def _summarize(folder: Path, report: dict) -> None:
    rows = [_score_row(k, entry) for k, entry in report["models"].items()]
    with (folder / "comparison.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    full = report["stage"] == "complete_protocol"
    text = [
        "# Ligand parameter comparison",
        "",
        (
            "Both fits share the same water charges and use separate joint torsion fits."
            if full
            else "Bonded control with unchanged CGenFF charges and torsions for all three models."
        ),
        "",
        "The values below are root mean square errors. The Hessian and gradient are evaluated at the QM minimum. Bond lengths and angles use independent vacuum minimizations starting there.",
        "",
        "| Model | Status | Hessian (kcal/mol/Å²) | Gradient (kcal/mol/Å) | Bond (Å) | Angle (°) |"
        + (" Held-out torsions (kcal/mol) |" if full else ""),
        "|---|---|---:|---:|---:|---:|" + ("---:|" if full else ""),
    ]
    keys = [
        "hessian_rmse_kcal_mol_angstrom2",
        "gradient_rmse_kcal_mol_angstrom",
        "bond_rmse_A",
        "angle_rmse_deg",
    ]
    if full:
        keys.append("held_out_rmse_kcal_mol")
    for row in rows:
        cells = [LABELS[row["model"]], row["status"].replace("_", " ")]
        cells.extend(f"{row[k]:.5g}" if k in row else "—" for k in keys)
        text.append("| " + " | ".join(cells) + " |")
    text.extend(
        [
            "",
            "The derivative errors are training diagnostics at one structure. The geometry comparison is local to that structure.",
        ]
    )
    if full:
        text.extend(
            [
                "",
                "The two refined models have identical rigid water predictions because they share their fitted charges and Lennard-Jones terms. See comparison.csv for water training errors and torsion errors per profile.",
                "",
                "Energy offsets were fitted on training points separately for each torsion. Held-out grid points can include similar conformations across scans. These measurements do not establish binding accuracy.",
            ]
        )
    text.extend(
        [
            "",
            "Rejected results are retained only for diagnosis. Every accepted fit still requires review. Inspect groups at bounds and all warnings in comparison.json before use.",
        ]
    )
    for key, item in report["models"].items():
        if "error" in item:
            text.extend(["", f"**{LABELS[key]} failed**", item["error"]])
    (folder / "REPORT.md").write_text("\n".join(text) + "\n")
    (folder / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def compare_bonded(
    folder: Path,
    mol: Chem.Mol,
    original: mm.System,
    target: Curvature,
    selected_terms: set[tuple[int, ...]],
    *,
    charged: mm.System | None = None,
    water_report: dict | None = None,
    scans: list[Scan] | None = None,
    provenance: dict | None = None,
) -> dict:
    """Fit and rescore three models. Supply all or none of charged, water_report and scans.

    For evaluation only, rejected bonded fits may continue into a torsion fit.
    A rejection at either step disqualifies the resulting model for use.
    """
    if not selected_terms:
        raise ValueError("Expected a nonempty penalty selection for a three-way comparison")
    use_water = charged is not None
    if (
        (scans is not None and not scans)
        or use_water != bool(scans)
        or use_water != (water_report is not None)
    ):
        raise ValueError("Provide the common charge model, water fit and scans together")
    mol = check_geometry(mol, target.xyz)
    source = original if charged is None else charged
    if water_report is not None:
        if water_report["status"] != "review_required":
            raise ValueError("A rejected charge fit cannot be used for parameterization")
        q, sigma, epsilon = _parameters(mol, source)
        q0, s0, e0 = _parameters(mol, original)
        if (
            not np.array_equal(q, water_report["charges"])
            or not np.array_equal(sigma, s0)
            or not np.array_equal(epsilon, e0)
            or len(q) != len(q0)
        ):
            raise ValueError("The shared charge system does not match its water fit and baseline")
    folder.mkdir(parents=True, exist_ok=False)
    models: dict = {}
    report = {
        "stage": "complete_protocol" if use_water else "bonded_control",
        "input": provenance or {},
        "models": models,
        "selection_one_based": [[i + 1 for i in term] for term in sorted(selected_terms)],
        "curvature_checks": target.checks,
        "water_fit": water_report,
    }
    source_xml = mm.XmlSerializer.serialize(source)
    for key in LABELS:
        entry: dict = {"status": "reference" if key == "cgenff" else "review_required"}
        models[key] = entry
        path = folder / key
        path.mkdir()
        try:
            if key == "cgenff":
                file = path / "system.xml"
                file.write_text(mm.XmlSerializer.serialize(original))
                model = mm.XmlSerializer.deserialize(file.read_text())
            else:
                start = mm.XmlSerializer.deserialize(source_xml)
                fitted = fit_bonded(
                    path / "bonded",
                    mol,
                    start,
                    target.xyz,
                    target.hessian,
                    target.gradient,
                    selected_terms=selected_terms if key == "penalized" else None,
                    full=key == "full",
                    diagnostic=True,
                )
                entry["bonded_fit"] = fitted
                entry["status"] = fitted["status"]
                file, model = _read_fit(path / "bonded", fitted)
                if scans:
                    # A failed upstream check must never generate a publishable final candidate.
                    loc = path / (
                        "torsions" if entry["status"] != "rejected" else "diagnostic_torsions"
                    )
                    torsions = fit_joint(loc, mol, model, scans, allow_paired=True, diagnostic=True)
                    entry["torsion_fit"] = torsions
                    file, model = _read_fit(loc, torsions)
                    if "rejected" in (entry["status"], torsions["status"]):
                        entry["status"] = "rejected"
                        if file.name == "candidate.xml":
                            file = file.rename(loc / "rejected.xml")
            entry["evaluated_xml"] = str(file.relative_to(folder))
            entry["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            if water_report is not None:
                label = "baseline" if key == "cgenff" else "candidate"
                if key != "cgenff" and not np.array_equal(
                    _parameters(mol, model)[0], water_report["charges"]
                ):
                    raise ValueError("Unexpected change to shared charges")
                entry["water"] = {
                    "water_" + m: water_report["metrics"][f"{label}_{m}"]
                    for m in ("energy_rmse_kcal_mol", "distance_rmse_A")
                }
            scores = score_model(
                mol, model, target.xyz, target.hessian, target.gradient, scans or []
            )
            if "torsion_fit" in entry:
                for split in ("training", "held_out"):
                    fitted_score = entry["torsion_fit"][split]
                    rescored = scores["torsions"][split]
                    if rescored["n"] != fitted_score["n"] or not np.isclose(
                        rescored["rmse_kcal_mol"],
                        fitted_score["candidate_rmse_kcal_mol"],
                        atol=1e-8,
                        rtol=0,
                    ):
                        raise ValueError("Independent scoring disagrees with the joint fit")
            entry["scores"] = scores
            if key != "cgenff" and entry["status"] == "review_required":
                entry["candidate"] = entry["evaluated_xml"]
        except (
            ArithmeticError,
            RuntimeError,
            ValueError,
            mm.OpenMMException,
            np.linalg.LinAlgError,
        ) as error:
            entry.update(status="failed", error=str(error))
    report["status"] = (
        "incomplete" if any(x["status"] == "failed" for x in models.values()) else "scored"
    )
    report["rejected"] = [k for k, x in models.items() if x["status"] == "rejected"]
    _summarize(folder, report)
    return report
