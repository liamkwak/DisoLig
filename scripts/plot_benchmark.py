"""Regenerate the pilot figure from the exported benchmark tables."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from disolig.benchmark_data import PANEL
from disolig.scoring import METRICS


def read(file: Path) -> list[dict]:
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def render(folder: Path, destination: Path) -> None:
    summary = {r["model"]: r for r in read(folder / "summary.csv") if r["subset"] == "combined"}
    scores = read(folder / "scores.csv")
    models = ["DisoLig", "GAFF2", "CGenFF"]
    labels = {"ETOH": "Ethanol", "PROH": "1-Propanol", "METE": "Methoxyethane", "BUTA": "n-Butane"}
    ink, soft, line = "#142d42", "#425e72", "#dbe4e9"
    colors = ["#007865", "#4775aa", "#ab4e1f"]
    fig = Figure(figsize=(12.6, 7.2), facecolor="white", dpi=160)
    fig.text(
        0.12, 0.931, "Ligand parameters compared with Psi4", fontsize=20, color=ink, weight="bold"
    )
    fig.text(
        0.12,
        0.887,
        "Four molecules   /   48 test geometries   /   HF/6-31G* in vacuum   /   Lower RMSE is better",
        fontsize=11,
        color=soft,
    )
    for index, (metric, title, scale) in enumerate(
        zip(
            METRICS,
            [
                "Energy differences  ·  kcal/mol",
                "Force components  ·  kcal/mol/Å",
                "ESP  ·  10⁻³ Hartree/e",
            ],
            [1, 1, 1000],
            strict=True,
        )
    ):
        ax = fig.add_axes((0.12 + 0.293 * index, 0.60, 0.256, 0.185))
        vals = [float(summary[m][metric]) * scale for m in models]
        ax.barh([2, 1, 0], vals, color=colors, height=0.55)
        ax.set_title(title, loc="left", fontsize=11, color=ink, weight="bold", pad=13)
        for j, v in enumerate(vals):
            ax.text(v + 0.025 * max(vals), 2 - j, f"{v:.3f}", va="center", fontsize=10, color=ink)
        ax.set_xlim(0, max(vals) * 1.33)
        ax.set_yticks([2, 1, 0], models if index == 0 else [""] * 3, color=ink, fontsize=11)
        ax.tick_params(length=0, pad=8)
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.12, 0.505, "Energy differences by molecule", color=ink, fontsize=14, weight="bold")
    fig.text(
        0.12,
        0.467,
        "The rotated structures keep bond lengths and angles fixed. The fit leaves torsion parameters unchanged.",
        color=soft,
        fontsize=10.5,
    )
    for idx, (subset, title) in enumerate(
        [("local", "Near the optimized structure"), ("rotated", "After rigid torsion rotation")]
    ):
        ax = fig.add_axes((0.12 + idx * 0.444, 0.128, 0.391, 0.245))
        y = np.arange(4)[::-1]
        for j, (name, color) in enumerate(zip(models, colors, strict=True)):
            by_residue = {
                r["residue"]: float(r[METRICS[0]])
                for r in scores
                if r["model"] == name and r["subset"] == subset
            }
            ax.barh(y + 0.21 * (1 - j), [by_residue[k] for k in PANEL], color=color, height=0.174)
        ax.set_xlim(0, 5.8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_yticks(y, [labels[k] for k in PANEL] if not idx else [""] * 4)
        ax.grid(axis="x", linewidth=0.7, color=line)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink, length=0, labelsize=10, pad=8)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=11, pad=12)
        ax.set_xlabel("Pairwise energy RMSE (kcal/mol)", fontsize=10, color=soft, labelpad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.results, args.output)
