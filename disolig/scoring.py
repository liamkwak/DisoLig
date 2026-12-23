"""Evaluate all methods on identical, unrelaxed Cartesian test frames."""

import numpy as np
import openmm as mm
from openmm import unit

from .mechanics import HARTREE_TO_KCAL_MOL, KCAL, REFERENCE

METRICS = ("pair_rmse_kcal_mol", "force_rmse_kcal_mol_angstrom", "esp_rmse_hartree_per_e")


def pair_rmse(target: np.ndarray, predicted: np.ndarray) -> float:
    """RMSE over every unordered pair of energies. No fitted energy offset."""
    if target.shape != predicted.shape or target.ndim != 1 or target.size < 2:
        raise ValueError("Expected matching energy series with at least two frames")
    error = predicted - target
    i, j = np.triu_indices(target.size, 1)
    return float(np.sqrt(np.mean((error[i] - error[j]) ** 2)))


def score(system: mm.System, request: dict, data: dict) -> tuple[list[dict], list[dict]]:
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    n = len(request["elements"])
    if (
        len(nb) != 1
        or system.getNumParticles() != n
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
        or nb[0].getNonbondedMethod() != mm.NonbondedForce.NoCutoff
        or nb[0].getNumParticleParameterOffsets()
    ):
        raise ValueError("Expected one unconstrained, isolated fixed-charge ligand")
    charges = np.array(
        [nb[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n)]
    )
    if abs(charges.sum() - request["charge"]) > 1e-4:
        raise ValueError("Benchmark state and MM charge differ")
    context = mm.Context(system, mm.VerletIntegrator(0.5 * unit.femtosecond), REFERENCE)
    bohr = data["bohr_angstrom"]
    rows = []
    for frame, points, label in zip(
        data["frames"], request["grids_angstrom"], request["labels"], strict=True
    ):
        xyz = np.asarray(frame["positions_angstrom"])
        grid = np.asarray(points)
        gradient = np.asarray(frame.get("gradient_hartree_per_bohr"))
        esp = np.asarray(frame.get("esp_hartree_per_e"))
        if gradient.shape != (n, 3) or grid.shape != (len(esp), 3) or not len(esp):
            raise ValueError("Invalid benchmark gradient or potential dimensions")
        distances = np.linalg.norm(grid[:, None] - xyz, axis=2)
        if np.any(distances <= 0):
            raise ValueError("Grid point coincides with a nucleus")
        context.setPositions(xyz * unit.angstrom)
        state = context.getState(getEnergy=True, getForces=True)
        mm_energy = state.getPotentialEnergy().value_in_unit(KCAL)
        mm_force = state.getForces(asNumpy=True).value_in_unit(KCAL / unit.angstrom)
        qm_force = -gradient * (HARTREE_TO_KCAL_MOL / bohr)
        potential = (bohr / distances) @ charges
        values = {
            "qm_hartree": frame["energy_hartree"],
            "mm_kcal_mol": float(mm_energy),
            METRICS[1]: float(np.sqrt(np.mean((mm_force - qm_force) ** 2))),
            METRICS[2]: float(np.sqrt(np.mean((potential - esp) ** 2))),
        }
        if not np.isfinite(list(values.values())).all():
            raise ValueError("Nonfinite MM or QM benchmark observables")
        rows.append({"frame": frame["number"], "subset": label["subset"], **values})
    scores = []
    for subset in ("local", "rotated"):
        part = [r for r in rows if r["subset"] == subset]
        qm = np.array([r["qm_hartree"] for r in part])
        mm_e = np.array([r["mm_kcal_mol"] for r in part])
        scores.append(
            {
                "subset": subset,
                "frames": len(part),
                METRICS[0]: pair_rmse((qm - qm[0]) * HARTREE_TO_KCAL_MOL, mm_e),
                **{k: float(np.sqrt(np.mean([r[k] ** 2 for r in part]))) for k in METRICS[1:]},
            }
        )
    return scores, rows


def aggregate(scores: list[dict]) -> list[dict]:
    """Equal weighting for molecules, and for subsets in the combined rows."""
    results = []
    for model in dict.fromkeys(row["model"] for row in scores):
        for subset in ("local", "rotated", "combined"):
            part = [
                r
                for r in scores
                if r["model"] == model and (subset == "combined" or r["subset"] == subset)
            ]
            results.append(
                {
                    "model": model,
                    "subset": subset,
                    "frames": sum(r["frames"] for r in part),
                    **{k: float(np.sqrt(np.mean([r[k] ** 2 for r in part]))) for k in METRICS},
                }
            )
    return results
