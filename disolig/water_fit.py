"""Exploratory charges fitted to individual gas-phase ligand–water interactions.

Only the water translation along the QM heavy atom–O axis relaxes. Both the
rigid water orientation and ligand conformation stay fixed within each scan.
The target scales, charge restraints and scan ranges below are design choices.

Potential and mixing rules:
https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#nonbondedforce
"""

import csv
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import openmm as mm
from openmm import unit
from rdkit import Chem
from scipy.optimize import brentq, minimize

from .charges import _groups
from .water_models import MODELS

# OpenMM reference SimTKOpenMMRealType.h, ONE_4PI_EPS0 in kcal Å/(mol e²).
_COULOMB = 332.0637132991921
_ENERGY_SCALE = 1.0  # kcal/mol
_DISTANCE_SCALE = 0.1  # Å
_CHARGE_SCALE = 0.1  # e
_MAX_CHANGE = 0.25  # e, per atom
_GRID = 0.025  # Å, for bracketing only


def _parameters(mol: Chem.Mol, system: mm.System) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forces = system.getForces()
    nb = [f for f in forces if isinstance(f, mm.NonbondedForce)]
    n = mol.GetNumAtoms()
    if any(isinstance(f, mm.CustomNonbondedForce) for f in forces):
        raise ValueError("Custom nonbonded or NBFIX mixing is unsupported for water fitting")
    if (
        not n
        or n != system.getNumParticles()
        or len(Chem.GetMolFrags(mol)) != 1
        or any(a.GetTotalNumHs() for a in mol.GetAtoms())
        or len(nb) != 1
        or nb[0].getNumParticles() != n
        or nb[0].getNonbondedMethod() != mm.NonbondedForce.NoCutoff
        or nb[0].getNumParticleParameterOffsets()
        or nb[0].getNumExceptionParameterOffsets()
        or system.usesPeriodicBoundaryConditions()
        or any(system.isVirtualSite(i) for i in range(n))
        or any(isinstance(f, (mm.GBSAOBCForce, mm.CustomGBForce, mm.DrudeForce)) for f in forces)
    ):
        raise ValueError(
            "Expected one isolated fixed-charge ligand with explicit H and one NoCutoff NonbondedForce"
        )
    mass = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    if not np.allclose(mass, [a.GetMass() for a in mol.GetAtoms()], atol=0.05, rtol=0):
        raise ValueError("Ligand atom masses and OpenMM particle order disagree")
    particles = [nb[0].getParticleParameters(i) for i in range(n)]
    q = np.array([p[0].value_in_unit(unit.elementary_charge) for p in particles])
    sigma = np.array([p[1].value_in_unit(unit.angstrom) for p in particles])
    epsilon = np.array([p[2].value_in_unit(unit.kilocalories_per_mole) for p in particles])
    if (
        not np.isfinite([q, sigma, epsilon]).all()
        or abs(math.fsum(q) - Chem.GetFormalCharge(mol)) > 1e-4
        or (sigma < 0).any()
        or (epsilon < 0).any()
        or not (epsilon > 0).any()
        or ((epsilon > 0) & (sigma == 0)).any()
    ):
        raise ValueError("Invalid total charge or per-atom Lennard-Jones parameters")
    return q, sigma, epsilon


class _Minimum(NamedTuple):
    energy: float
    distance: float
    boundary: bool
    de_dq: np.ndarray
    dr_dq: np.ndarray


class _Radial:
    """Exact pair potential on one line. Use a grid to bracket the lowest well."""

    def __init__(
        self, target: dict, mol: Chem.Mol, model: str, sigma: np.ndarray, epsilon: np.ndarray
    ):
        required = {"id", "role", "atom_index", "energy_kcal_mol", "ligand_xyz_A", "water_xyz_A"}
        if not required.issubset(target):
            raise ValueError(f"Missing QM water target data {sorted(required - target.keys())}")
        self.id = target["id"]
        self.role = target["role"]
        self.index = target["atom_index"]
        self.energy = float(target["energy_kcal_mol"])
        ligand = np.asarray(target["ligand_xyz_A"], dtype=float)
        water = np.asarray(target["water_xyz_A"], dtype=float)
        if (
            not isinstance(self.id, str)
            or not self.id.strip()
            or self.role not in {"donor", "acceptor"}
            or not isinstance(self.index, (int, np.integer))
            or not 0 <= self.index < mol.GetNumAtoms()
            or mol.GetAtomWithIdx(int(self.index)).GetAtomicNum() <= 1
            or ligand.shape != (mol.GetNumAtoms(), 3)
            or water.shape != (3, 3)
            or not math.isfinite(self.energy)
            or not np.isfinite(water).all()
            or not np.isfinite(ligand).all()
            or len(np.unique(ligand, axis=0)) != mol.GetNumAtoms()
        ):
            raise ValueError(
                "Expected a finite QM water target with ID, role and ligand heavy atom"
            )
        self.index = int(self.index)
        axis = water[0] - ligand[self.index]
        self.distance = float(np.linalg.norm(axis))
        if not 2.0 < self.distance < 6.0:
            raise ValueError(f"Check heavy atom–O distance and Å units for {self.id}")
        if "distance_A" in target and not math.isclose(
            float(target["distance_A"]), self.distance, abs_tol=1e-5
        ):
            raise ValueError(f"Recorded and measured heavy atom–O distances differ for {self.id}")
        axis /= self.distance
        w = MODELS[model]
        delta = w.sites(water)[:, None, :] - ligand[None, :, :]
        parallel = delta @ axis
        self.z = parallel - self.distance
        self.perp2 = ((delta - parallel[..., None] * axis) ** 2).sum(axis=2)
        self.coul = _COULOMB * np.asarray(w.charges_e)[:, None]
        self.sigma2 = ((np.asarray(w.sigma_A)[:, None] + sigma) / 2) ** 2
        self.eps4 = 4 * np.sqrt(np.asarray(w.epsilon_kcal_mol)[:, None] * epsilon)
        # Preserve the connected interval around the QM geometry. Exclude paths
        # crossing within 0.5 Å of any site, including zero-LJ point charges.
        low, high = max(2.0, self.distance - 0.8), self.distance + 1.5
        near = self.perp2 < 0.5**2
        half = np.sqrt(0.5**2 - self.perp2[near])
        center = -self.z[near]
        if np.any(np.abs(center - self.distance) <= half):
            raise ValueError(f"Water and ligand sites overlap at target {self.id}")
        left = center < self.distance
        low = max(low, float(np.max((center + half)[left], initial=low)))
        high = min(high, float(np.min((center - half)[~left], initial=high)))
        self.grid = np.linspace(low, high, math.ceil((high - low) / _GRID) + 1)
        inv2 = 1 / (self.perp2 + (self.grid[:, None, None] + self.z) ** 2)
        u6 = (self.sigma2 * inv2) ** 3
        self.lj = (self.eps4 * u6 * (u6 - 1)).sum(axis=(1, 2))
        self.potential = (self.coul * np.sqrt(inv2)).sum(axis=1)

    def minimum(self, q: np.ndarray) -> _Minimum:
        k = int(np.argmin(self.lj + self.potential @ q))
        lo, hi = self.grid[max(k - 1, 0)], self.grid[min(k + 1, len(self.grid) - 1)]

        def slope(r: float) -> float:
            z = self.z + r
            inv2 = 1 / (self.perp2 + z * z)
            u6 = (self.sigma2 * inv2) ** 3
            return float(
                (
                    (6 * self.eps4 * u6 * (1 - 2 * u6) - self.coul * q * np.sqrt(inv2)) * z * inv2
                ).sum()
            )

        if slope(lo) >= 0:
            r = float(lo)
        elif slope(hi) <= 0:
            r = float(hi)
        else:
            r = brentq(slope, lo, hi, xtol=1e-11)
        boundary = bool(r <= self.grid[0] + 1e-8 or r >= self.grid[-1] - 1e-8)
        z = self.z + r
        inv2 = 1 / (self.perp2 + z * z)
        u6 = (self.sigma2 * inv2) ** 3
        potential = self.coul * np.sqrt(inv2)
        energy = float((self.eps4 * u6 * (u6 - 1) + potential * q).sum())
        derivative = np.zeros_like(q)
        if not boundary:
            # dE*/dq = partial E/partial q at a stationary point. Differentiate
            # dE/dr = 0 implicitly to obtain dr*/dq = -E_rq / E_rr.
            t = z * z * inv2
            curvature = float(
                (
                    inv2
                    * (
                        self.eps4 * u6 * (12 * u6 * (14 * t - 1) - 6 * (8 * t - 1))
                        + potential * q * (3 * t - 1)
                    )
                ).sum()
            )
            if curvature <= 1e-9 or abs(slope(r)) > 1e-5:
                raise ArithmeticError(f"Unresolved radial minimum for {self.id}")
            derivative = (potential * z * inv2).sum(axis=0) / curvature
        return _Minimum(energy, r, boundary, potential.sum(axis=0), derivative)


def _evaluate(
    sites: list[_Radial], q: np.ndarray, baseline: np.ndarray
) -> tuple[float, np.ndarray, list[_Minimum]]:
    minima = [s.minimum(q) for s in sites]
    gradient = np.zeros_like(q)
    score = 0.0
    for site, minimum in zip(sites, minima, strict=True):
        de = (minimum.energy - site.energy) / _ENERGY_SCALE
        dr = (minimum.distance - site.distance) / _DISTANCE_SCALE
        score += de**2 + dr**2
        gradient += de * minimum.de_dq / _ENERGY_SCALE + dr * minimum.dr_dq / _DISTANCE_SCALE
    delta = (q - baseline) / _CHARGE_SCALE
    score = float(score / len(sites) + np.mean(delta**2))
    gradient = 2 * (gradient / len(sites) + delta / (len(q) * _CHARGE_SCALE))
    if not math.isfinite(score) or not np.isfinite(gradient).all():
        raise ArithmeticError("Nonfinite ligand–water fit")
    return score, gradient, minima


def _optimize(
    sites: list[_Radial], baseline: np.ndarray, groups: np.ndarray, charge: int
) -> tuple[np.ndarray, dict]:
    counts = np.bincount(groups)
    means = np.bincount(groups, weights=baseline) / counts
    low = np.array([baseline[groups == i].max() - _MAX_CHANGE for i in range(len(means))])
    high = np.array([baseline[groups == i].min() + _MAX_CHANGE for i in range(len(means))])
    if (low > high).any() or low @ counts > charge or high @ counts < charge:
        raise ArithmeticError(
            "Symmetry and formal charge are infeasible within the per-atom bounds"
        )
    shift = brentq(lambda x: float(counts @ np.clip(means + x, low, high) - charge), -1, 1)
    initial = np.clip(means + shift, low, high)

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        score, gradient, _ = _evaluate(sites, x[groups], baseline)
        return score, np.bincount(groups, weights=gradient)

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        jac=True,
        bounds=list(zip(low, high, strict=True)),
        constraints={
            "type": "eq",
            "fun": lambda x: counts @ x - charge,
            "jac": lambda x: counts.astype(float),
        },
        options={"maxiter": 300, "ftol": 1e-10},
    )
    q = result.x[groups]
    if (
        not np.isfinite(q).all()
        or abs(math.fsum(q) - charge) > 1e-8
        or np.max(np.abs(q - baseline)) > _MAX_CHANGE + 1e-8
    ):
        raise ArithmeticError("Water fit violates charge constraints or bounds")
    return q, {
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
    }


def fit_water(
    folder: Path, mol: Chem.Mol, system: mm.System, targets: list[dict], model: str
) -> tuple[dict, np.ndarray]:
    """Return one independent model-specific vector. Only review_required is eligible for export."""
    if model not in MODELS or not targets:
        raise ValueError("Supply a supported water model and at least one QM target")
    baseline, sigma, epsilon = _parameters(mol, system)
    sites = [_Radial(t, mol, model, sigma, epsilon) for t in targets]
    if len({s.id for s in sites}) != len(sites):
        raise ValueError("Use a unique ID per water target")
    groups, charge = _groups(mol), Chem.GetFormalCharge(mol)
    warnings = [
        "All sites contribute to training. Test independent configurations and condensed-phase properties before use.",
        "Fixed ligand and rigid water. Only the heavy atom–O separation relaxes. The fit uses no polarization or pair-specific corrections.",
    ]
    if int(groups.max()) > 2 * len(sites):
        warnings.append(
            "There are more free charges than target values. The fitted vector depends on the baseline restraint."
        )
    report: dict = {
        "status": "rejected",
        "model": model,
        "warnings": warnings,
        "target_count": len(sites),
        "free_parameters": int(groups.max()),
        "equivalence_groups": (groups + 1).tolist(),
        "method": "SLSQP with tied charges, fixed total charge, NoCutoff Coulomb and Lorentz-Berthelot 12-6 interactions",
        "objective": "Mean over targets of squared scaled energy and distance errors summed, plus mean squared scaled charge change over atoms.",
        "energy_scale_kcal_mol": _ENERGY_SCALE,
        "distance_scale_A": _DISTANCE_SCALE,
        "charge_scale_e": _CHARGE_SCALE,
        "max_change_e": _MAX_CHANGE,
        "radial_scan": "QM heavy atom–O distance minus 0.8 to plus 1.5 Å, bounded below at 2 Å and clipped to avoid site contacts within 0.5 Å.",
        "bracketing_grid_max_step_A": _GRID,
        "files": ["fit.json"],
        "metrics": {},
    }
    folder.mkdir(parents=True, exist_ok=True)
    try:
        before, _, start = _evaluate(sites, baseline, baseline)
        q, optimizer = _optimize(sites, baseline, groups, charge)
        after, _, finish = _evaluate(sites, q, baseline)
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        warnings.append(f"Numerical failure. No fitted charges available. {exc}")
        (folder / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report, baseline.copy()
    report.update(optimizer=optimizer, charges=q.tolist(), net_charge_e=math.fsum(q))
    records = []
    for site, b, c in zip(sites, start, finish, strict=True):
        row = {
            "id": site.id,
            "atom_index_1based": site.index + 1,
            "role": site.role,
            "qm_energy_kcal_mol": site.energy,
            "qm_distance_A": site.distance,
            "min_radius_A": float(site.grid[0]),
            "max_radius_A": float(site.grid[-1]),
        }
        for label, minimum in (("baseline", b), ("candidate", c)):
            row.update(
                {
                    f"{label}_energy_kcal_mol": minimum.energy,
                    f"{label}_energy_error_kcal_mol": minimum.energy - site.energy,
                    f"{label}_distance_A": minimum.distance,
                    f"{label}_distance_error_A": minimum.distance - site.distance,
                    f"{label}_at_boundary": minimum.boundary,
                }
            )
        records.append(row)
    report["interactions"] = records
    metrics = report["metrics"]
    for label, score in (("baseline", before), ("candidate", after)):
        metrics[f"{label}_objective"] = score
        for quantity, suffix in (("energy", "kcal_mol"), ("distance", "A")):
            values = [r[f"{label}_{quantity}_error_{suffix}"] for r in records]
            metrics[f"{label}_{quantity}_rmse_{suffix}"] = float(
                np.sqrt(np.mean(np.square(values)))
            )
    if not optimizer["success"]:
        warnings.append(f"Optimizer failed. {optimizer['message']}")
    elif any(m.boundary for m in finish):
        warnings.append(
            "A candidate radial minimum reached a search boundary. Equilibrium was unresolved."
        )
    elif before - after <= 1e-9 * max(1, before):
        warnings.append("The joint objective did not improve over the supplied baseline.")
    else:
        report["status"] = "review_required"
    if any(m.boundary for m in start):
        warnings.append("A baseline radial minimum reached a search boundary.")
    if any(m.energy >= 0 for m in finish):
        warnings.append("At least one candidate contact has a nonnegative interaction energy.")
    for metric in ("energy_rmse_kcal_mol", "distance_rmse_A"):
        if metrics[f"candidate_{metric}"] > metrics[f"baseline_{metric}"]:
            warnings.append(
                f"The fitted {metric} exceeds the baseline. Inspect individual contacts."
            )
    if np.max(abs(q - baseline)) >= _MAX_CHANGE - 1e-7:
        warnings.append("At least one charge reached the allowed change limit.")
    with (folder / "interactions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (folder / "charges.csv").open("w", newline="") as handle:
        rows = csv.writer(handle)
        rows.writerow(
            ["index", "element", "group", "formal_charge_e", "charge_e", "baseline_e", "change_e"]
        )
        for i, a in enumerate(mol.GetAtoms()):
            rows.writerow(
                [
                    i + 1,
                    a.GetSymbol(),
                    groups[i] + 1,
                    a.GetFormalCharge(),
                    q[i],
                    baseline[i],
                    q[i] - baseline[i],
                ]
            )
    report["files"].extend(["charges.csv", "interactions.csv"])
    (folder / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report, q
