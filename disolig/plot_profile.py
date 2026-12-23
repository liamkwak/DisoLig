"""Plot aligned energies directly from a completed scan and fit."""

import csv
import json
from pathlib import Path

import numpy as np


def plot_profile(folder: Path, force_field: str, level: str) -> None:
    from matplotlib.figure import Figure

    report = json.loads((folder / "fit.json").read_text())
    with (folder / "energies.csv").open(newline="") as handle:
        data = list(csv.DictReader(handle))

    def values(key: str) -> np.ndarray:
        return np.array([float(row[key]) for row in data])

    x = values("angle_deg")
    # Unwrap numerical +180 at the initial -180 target.
    x[0] = x[0] - 360 if x[0] > 0 else x[0]
    y = values("qm_relative_kcal_mol")
    initial = values("baseline_aligned_kcal_mol")
    fitted = values("candidate_aligned_kcal_mol")
    ink, blue, orange = "#132b3c", "#00736e", "#b34d1a"
    fig = Figure(figsize=(8.5, 5.5), dpi=160, facecolor="white")
    energy, residual = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    fig.subplots_adjust(left=0.13, right=0.96, top=0.78, bottom=0.12, hspace=0.15)
    ids = "–".join(map(str, report["atom_indices"]))
    fig.text(
        0.13, 0.92, f"Torsion {ids}   /   {force_field}", color=ink, fontsize=13, weight="bold"
    )
    scores = report["held_out"]
    fig.text(
        0.13,
        0.865,
        f"{level}   ·   Held-out RMSE ({scores['n']} points)   "
        f"{scores['baseline_rmse_kcal_mol']:.3f} → {scores['candidate_rmse_kcal_mol']:.3f} kcal/mol",
        color=ink,
        fontsize=10,
    )
    for ax in (energy, residual):
        ax.set_xlim(-185, 180)
        ax.axvspan(-45, 45, color="#e7edf6", linewidth=0, label="Held out")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#acbbc5")
        ax.tick_params(colors=ink, labelsize=9, length=2)
        ax.grid(axis="y", color="#d1d9df", linewidth=0.55)
        ax.set_axisbelow(True)
    energy.plot(x, y, "o-", color=ink, label="QM", markersize=4)
    energy.plot(x, initial, "s--", color=orange, label="Baseline", markersize=4)
    energy.plot(
        x, fitted, "o-", color=blue, label="Candidate", markersize=5, markerfacecolor="none"
    )
    energy.set_ylabel("Energy (kcal/mol)", color=ink)
    energy.legend(
        ncols=4,
        loc="lower left",
        bbox_to_anchor=(0, 1),
        borderaxespad=0,
        fontsize=9,
        frameon=False,
        labelcolor=ink,
    )
    residual.axhline(0, color=ink, linewidth=0.9)
    residual.plot(x, initial - y, "s--", color=orange, markersize=4)
    residual.plot(x, fitted - y, "o-", color=blue, markersize=4)
    residual.set_ylabel("MM − QM\n(kcal/mol)", color=ink)
    residual.set_xticks(np.arange(-180, 181, 45))
    residual.set_xlabel("Dihedral angle (degrees)", color=ink)
    fig.savefig(folder / "profile.png")
