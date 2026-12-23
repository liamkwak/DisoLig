"""Independent OpenMM checks and a ligand-specific torsion correction."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
from rdkit import Chem

from .geometry import check_geometry
from .qm import Scan

KCAL = unit.kilocalories_per_mole
HARTREE_TO_KCAL_MOL = (unit.AVOGADRO_CONSTANT_NA * unit.hartree).value_in_unit(KCAL)
REFERENCE = mm.Platform.getPlatformByName("Reference")


def load_amber(folder: Path) -> tuple[mm.System, np.ndarray]:
    top = app.AmberPrmtopFile(str(folder / "ligand.prmtop"))
    coords = app.AmberInpcrdFile(str(folder / "ligand.inpcrd"))
    system = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    return system, np.array(coords.positions.value_in_unit(unit.angstrom))


def _measure(context: mm.Context) -> tuple[float, np.ndarray]:
    state = context.getState(getEnergy=True, getPositions=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(KCAL)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    forces = state.getForces(asNumpy=True).value_in_unit(KCAL / unit.angstrom)
    if not math.isfinite(energy) or not np.isfinite(xyz).all() or not np.isfinite(forces).all():
        raise ValueError("OpenMM produced nonfinite energy, coordinates or forces")
    return float(energy), np.asarray(xyz)


def smoke_test(mol: Chem.Mol, system: mm.System, xyz: np.ndarray) -> dict:
    """Numerical check on the isolated ligand. No solvated or ensemble claims."""
    if system.getNumParticles() != mol.GetNumAtoms() or system.usesPeriodicBoundaryConditions():
        raise ValueError("Expected an isolated ligand with one particle per atom")
    if system.getNumConstraints():
        raise ValueError("Unconstrained ligand parameters are required for direct comparisons")
    context = mm.Context(system, mm.VerletIntegrator(0.5 * unit.femtosecond), REFERENCE)
    context.setPositions(xyz * unit.angstrom)
    initial, _ = _measure(context)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=500)
    minimized, xyz_min = _measure(context)
    check_geometry(mol, xyz_min)
    if minimized > initial + 1e-5:
        raise ValueError("Energy increased on minimization")
    context.setVelocitiesToTemperature(300 * unit.kelvin, 193)
    context.getIntegrator().step(20)
    final, xyz_final = _measure(context)
    check_geometry(mol, xyz_final)
    return {
        "openmm": mm.__version__,
        "platform": REFERENCE.getName(),
        "phase": "isolated ligand in vacuum",
        "integrator": "Verlet",
        "step_fs": 0.5,
        "steps": 20,
        "velocity_temperature_K": 300,
        "velocity_seed": 193,
        "potential_kcal_mol": {"initial": initial, "minimized": minimized, "final": final},
    }


def _energies(system: mm.System, positions: np.ndarray) -> np.ndarray:
    context = mm.Context(system, mm.VerletIntegrator(0.5 * unit.femtosecond), REFERENCE)
    values = []
    for point in positions:
        context.setPositions(point * unit.angstrom)
        energy, _ = _measure(context)
        values.append(energy)
    return np.array(values)


def _regress(angles: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    # Keep a contiguous arc symmetric about 0 out of both offset and coefficient fits.
    grid = np.linspace(-180, 180, len(angles), endpoint=False)
    test = np.abs(grid) < 45
    train = ~test
    x = np.cos(np.deg2rad(angles[:, None]) * np.arange(1, 4))
    centered = x[train] - x[train].mean(axis=0)
    target = delta[train] - delta[train].mean()
    if np.linalg.matrix_rank(centered) != x.shape[1]:
        raise ValueError("Insufficient independent angles for the torsion fit")
    ridge = 0.01
    coef = np.linalg.solve(centered.T @ centered + ridge * np.eye(x.shape[1]), centered.T @ target)
    correction = x @ coef
    residual = delta - correction
    before = delta - delta[train].mean()
    after = residual - residual[train].mean()

    def metrics(mask: np.ndarray) -> dict:
        return {
            "n": int(mask.sum()),
            "baseline_rmse_kcal_mol": float(np.sqrt(np.mean(before[mask] ** 2))),
            "candidate_rmse_kcal_mol": float(np.sqrt(np.mean(after[mask] ** 2))),
        }

    return (
        coef,
        test,
        {
            "ridge": ridge,
            "training": metrics(train),
            "held_out": metrics(test),
            "baseline_offset_kcal_mol": float(delta[train].mean()),
            "candidate_offset_kcal_mol": float(residual[train].mean() - np.abs(coef).sum()),
        },
    )


def fit_torsion(folder: Path, mol: Chem.Mol, system: mm.System, scan: Scan) -> dict:
    """Correct a specific ordered quartet without editing shared atom-type parameters."""
    folder.mkdir()
    qm = (scan.energies - scan.energies[0]) * HARTREE_TO_KCAL_MOL
    mm0 = _energies(system, scan.positions)
    coef, held, report = _regress(scan.angles, qm - mm0)
    terms = []
    force = mm.PeriodicTorsionForce()
    force.setName("DisoLig exploratory torsion correction")
    for n, c in enumerate(coef, 1):
        phase = 0 if c >= 0 else 180
        force.addTorsion(*scan.indices, n, math.radians(phase), abs(float(c)) * KCAL)
        terms.append({"periodicity": n, "phase_degrees": phase, "k_kcal_mol": abs(float(c))})
    candidate = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    candidate.addForce(force)
    xml = mm.XmlSerializer.serialize(candidate)
    restored = mm.XmlSerializer.deserialize(xml)
    mm1 = _energies(restored, scan.positions)
    prediction = (
        np.cos(np.deg2rad(scan.angles[:, None]) * np.arange(1, 4)) @ coef + np.abs(coef).sum()
    )
    if not np.allclose(mm1 - mm0, prediction, atol=1e-5, rtol=0):
        raise ValueError("Serialized OpenMM correction disagrees with the fitted energy function")
    report["candidate_smoke_test"] = smoke_test(mol, restored, mol.GetConformer().GetPositions())
    improved = (
        report["held_out"]["candidate_rmse_kcal_mol"] < report["held_out"]["baseline_rmse_kcal_mol"]
    )
    report.update(
        {
            "status": "review_required" if improved else "rejected",
            "atom_indices": [i + 1 for i in scan.indices],
            "terms": terms,
            "model": "additive correction on one indexed torsion, fixed QM geometries",
            "held_out_definition": "requested grid with |angle| < 45 degrees",
            "reference": "QM energies relative to the first scan point. MM offsets fit on training points.",
            "warnings": [
                "A single gas-phase scan cannot establish transferability or MD accuracy."
            ],
        }
    )
    if improved:
        (folder / "candidate.xml").write_text(xml)
    else:
        report["warnings"].append("Held-out error did not decrease. No candidate XML exported.")
    with (folder / "energies.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "angle_deg",
                "subset",
                "qm_hartree",
                "qm_relative_kcal_mol",
                "baseline_aligned_kcal_mol",
                "candidate_aligned_kcal_mol",
            ]
        )
        for i, angle in enumerate(scan.angles):
            writer.writerow(
                [
                    angle,
                    "held_out" if held[i] else "training",
                    scan.energies[i],
                    qm[i],
                    mm0[i] + report["baseline_offset_kcal_mol"],
                    mm1[i] + report["candidate_offset_kcal_mol"],
                ]
            )
    (folder / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
