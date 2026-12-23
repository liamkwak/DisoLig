import json
from pathlib import Path

import numpy as np
import openmm as mm
import pytest

from disolig.benchmark import _references
from disolig.charges import BOHR_ANGSTROM
from disolig.mechanics import HARTREE_TO_KCAL_MOL
from disolig.scoring import METRICS, aggregate, pair_rmse, score


def test_pair_errors_remove_arbitrary_offset_and_count_each_pair_once() -> None:
    y = np.array([0.0, 1.0, 4.0])
    p = np.array([20.0, 23.0, 27.0])
    assert pair_rmse(y, p) == pytest.approx(np.sqrt((2**2 + 3**2 + 1**2) / 3))
    assert pair_rmse(y, p) == pytest.approx(pair_rmse(y + 500, p - 12))


def test_scoring_units_and_force_sign_against_exact_harmonic_model() -> None:
    system = mm.System()
    system.addParticle(7.0)
    force = mm.CustomExternalForce("0.5*418.4*x^2")
    force.addParticle(0, [])
    system.addForce(force)
    nb = mm.NonbondedForce()
    nb.addParticle(1.0, 0.1, 0.0)
    system.addForce(nb)
    inputs: dict = {"elements": ["Li"], "charge": 1, "grids_angstrom": [], "labels": []}
    output: dict = {"bohr_angstrom": BOHR_ANGSTROM, "frames": []}
    for i, x in enumerate([-2.0, -1.0, 0.2, 0.7, 1.0, 3.0]):
        inputs["labels"].append({"subset": "local" if i < 3 else "rotated"})
        inputs["grids_angstrom"].append([[x + 2, 0.0, 0.0]])
        output["frames"].append(
            {
                "positions_angstrom": [[x, 0.0, 0.0]],
                "energy_hartree": -5 + x**2 / (2 * HARTREE_TO_KCAL_MOL),
                "esp_hartree_per_e": [BOHR_ANGSTROM / 2],
                "gradient_hartree_per_bohr": [[x * BOHR_ANGSTROM / HARTREE_TO_KCAL_MOL, 0.0, 0.0]],
                "number": i + 1,
            }
        )
    scores, _ = score(system, inputs, output)
    for row in scores:
        for k in METRICS:
            assert row[k] == pytest.approx(0.0, abs=1e-11)
    output["frames"][0]["gradient_hartree_per_bohr"][0][0] *= -1
    changed, _ = score(system, inputs, output)
    assert changed[0][METRICS[1]] == pytest.approx(4 / 3)
    assert changed[1][METRICS[1]] < 1e-12


def test_combined_scores_are_rms_and_not_mean_of_roots() -> None:
    rows = [
        {"model": "A", "subset": subset, "frames": 6, **dict.fromkeys(METRICS, val)}
        for subset, val in [("local", 1.0), ("rotated", 3.0)]
    ]
    result = aggregate(rows)[-1]
    assert result["subset"] == "combined" and result["frames"] == 12
    assert result[METRICS[0]] == pytest.approx(np.sqrt(5))


def test_reject_modified_cached_panel(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"residue": "ETOH", "sha256": {"ligand.sdf": "old"}})
    )
    (tmp_path / "ligand.sdf").write_text("changed input")
    with pytest.raises(ValueError, match="changed"):
        _references(tmp_path, "ETOH")
