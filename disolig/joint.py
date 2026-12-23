"""Simultaneously fit ligand-specific periodic corrections to several QM profiles."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import openmm as mm
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from .mechanics import HARTREE_TO_KCAL_MOL, KCAL, _energies, smoke_test
from .qm import Scan, paired_quartets, torsion_indices

_RIDGE = 0.01


def _measure_angles(
    mol: Chem.Mol, scans: list[Scan], grid: np.ndarray, quartets: list[tuple[int, ...]]
) -> np.ndarray:
    """Measure every quartet at every geometry, including the unrestrained ones."""
    n, steps = len(scans), len(grid)
    for scan in scans:
        if (
            scan.positions.shape != (steps, mol.GetNumAtoms(), 3)
            or scan.energies.shape != (steps,)
            or scan.angles.shape != (steps,)
            or not all(np.isfinite(a).all() for a in (scan.positions, scan.energies, scan.angles))
        ):
            raise ValueError("Expected matching finite scan grids and atom counts")
    angles = np.empty((n, steps, len(quartets)))
    conf = Chem.Conformer(mol.GetConformer())
    for i, scan in enumerate(scans):
        for j, xyz in enumerate(scan.positions):
            for atom, point in enumerate(xyz):
                conf.SetAtomPosition(atom, point)
            angles[i, j] = [rdMolTransforms.GetDihedralDeg(conf, *q) for q in quartets]
        actual = angles[i, :, i]
        if (
            not np.isfinite(angles[i]).all()
            or np.max(np.abs((actual - grid + 180) % 360 - 180)) > 0.5
            or np.max(np.abs((actual - scan.angles + 180) % 360 - 180)) > 0.5
        ):
            raise ValueError("Undefined dihedral or scan inconsistent with the requested grid")
    return angles


def _fit(design: np.ndarray, delta: np.ndarray, train: np.ndarray) -> np.ndarray:
    # Eliminate one unpenalized intercept per scan using training data only.
    def center(values: np.ndarray) -> np.ndarray:
        rows = [row[mask] for row, mask in zip(values, train, strict=True)]
        return np.concatenate([row - row.mean(axis=0) for row in rows])

    columns = design.shape[-1]
    centered = center(design)
    target = center(delta)
    if np.linalg.matrix_rank(centered) != columns:
        raise ValueError("Insufficient independent angles for the joint torsion fit")
    return np.linalg.solve(centered.T @ centered + _RIDGE * np.eye(columns), centered.T @ target)


def _metrics(before: np.ndarray, after: np.ndarray) -> dict:
    return {
        "n": int(before.size),
        "baseline_rmse_kcal_mol": float(np.sqrt(np.mean(before**2))),
        "candidate_rmse_kcal_mol": float(np.sqrt(np.mean(after**2))),
    }


def joint_holdout(grid: np.ndarray, paired: list[bool]) -> np.ndarray:
    """Share the same requested-angle split between fitting and independent scoring."""
    steps = len(grid)
    held = np.tile(np.abs(grid) < 45, (len(paired), 1))
    if any(paired):
        if steps % 2:
            raise ValueError("Paired scans require an even number of grid points")
        # Use integer indices so rounding never separates symmetry equivalents.
        half = np.arange(steps // 2)
        arc = 16 * np.minimum(half, steps // 2 - half) < steps
        held[paired] = np.tile(arc, 2)
    if not held.any(axis=1).all() or min((~held).sum(axis=1)) < 4:
        raise ValueError("Insufficient training or held-out points per scan")
    return held


def fit_joint(
    folder: Path,
    mol: Chem.Mol,
    system: mm.System,
    scans: list[Scan],
    *,
    allow_paired: bool = False,
    diagnostic: bool = False,
) -> dict:
    """Fit one additive correction on fixed QM geometries across all profiles."""
    if not scans or (len(scans) < 2 and not allow_paired):
        raise ValueError("Joint fitting requires at least two torsion scans")
    if (
        system.getNumParticles() != mol.GetNumAtoms()
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
    ):
        raise ValueError("Expected one unconstrained, isolated ligand")
    n, steps = len(scans), len(scans[0].angles)
    grid = np.linspace(-180, 180, steps, endpoint=False)
    quartets = [
        torsion_indices(mol, [i + 1 for i in scan.indices], allow_paired=allow_paired)
        for scan in scans
    ]
    if len({frozenset(q[1:3]) for q in quartets}) != n:
        raise ValueError("Joint scans must have distinct central bonds")
    groups = [paired_quartets(mol, q) if allow_paired else [q] for q in quartets]
    paired = [len(g) > 1 for g in groups]
    if n == 1 and not paired[0]:
        raise ValueError("A single joint scan requires equivalent heavy terminals")
    held = joint_holdout(grid, paired)
    names = [f"torsion_{i + 1}_deg" for i in range(n)]
    if any(paired):
        for i, group in enumerate(groups):
            quartets.extend(group[1:])
            names.extend(f"torsion_{i + 1}_equivalent_{j + 1}_deg" for j in range(1, len(group)))
    train = ~held
    angles = _measure_angles(mol, scans, grid, quartets)
    orders = [(2, 4) if same else (1, 2, 3) for same in paired]
    blocks = []
    for group, harmonics in zip(groups, orders, strict=True):
        ids = [quartets.index(q) for q in group]
        # Average the cosine features, not the angles. Distortions away from
        # exact 180 degree symmetry are measured on the actual QM structures.
        blocks.append(np.cos(np.deg2rad(angles[:, :, ids, None]) * harmonics).mean(axis=2))
    design = np.concatenate(blocks, axis=2)
    positions = np.concatenate([s.positions for s in scans])
    hartree = np.stack([s.energies for s in scans])
    anchor = train.argmax(axis=1)
    qm = (hartree - hartree[np.arange(n), anchor, None]) * HARTREE_TO_KCAL_MOL
    mm0 = _energies(system, positions).reshape(n, steps)
    coef = _fit(design, qm - mm0, train)
    force = mm.PeriodicTorsionForce()
    force.setName("DisoLig exploratory joint torsion correction")
    profiles = []
    fitted = iter(coef)
    for i, scan in enumerate(scans):
        terms = []
        for order in orders[i]:
            c = next(fitted)
            phase = 0 if c >= 0 else 180
            k = abs(float(c))
            weight = k / len(groups[i])
            for quartet in groups[i]:
                force.addTorsion(*quartet, order, math.radians(phase), weight * KCAL)
            term = {"periodicity": order, "phase_degrees": phase, "k_kcal_mol": k}
            if paired[i]:
                term["per_quartet_k_kcal_mol"] = weight
            terms.append(term)
        profile: dict = {
            "profile": i + 1,
            "atom_indices": [idx + 1 for idx in scan.indices],
            "terms": terms,
        }
        if paired[i]:
            profile.update(
                equivalent_quartets=[[a + 1 for a in q] for q in groups[i]],
                symmetry_period_degrees=180,
                reference_requested_deg=float(grid[anchor[i]]),
            )
        profiles.append(profile)
    candidate = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    candidate.addForce(force)
    xml = mm.XmlSerializer.serialize(candidate)
    restored = mm.XmlSerializer.deserialize(xml)
    mm1 = _energies(restored, positions).reshape(n, steps)
    predicted = design @ coef + np.abs(coef).sum()
    if not np.allclose(mm1 - mm0, predicted, atol=1e-5, rtol=0):
        raise ValueError("Serialized OpenMM correction disagrees with the joint energy function")

    # Recompute offsets and all reported errors on the serialized candidate.
    def offsets(mm_energy: np.ndarray) -> np.ndarray:
        return np.array(
            [row[mask].mean() for row, mask in zip(qm - mm_energy, train, strict=True)]
        )[:, None]

    offset0, offset1 = offsets(mm0), offsets(mm1)
    aligned0, aligned1 = mm0 + offset0, mm1 + offset1
    before, after = qm - aligned0, qm - aligned1
    worse = []
    for i, profile in enumerate(profiles):
        test = _metrics(before[i, held[i]], after[i, held[i]])
        profile.update(
            training=_metrics(before[i, train[i]], after[i, train[i]]),
            held_out=test,
            baseline_offset_kcal_mol=float(offset0[i, 0]),
            candidate_offset_kcal_mol=float(offset1[i, 0]),
        )
        if test["candidate_rmse_kcal_mol"] > test["baseline_rmse_kcal_mol"]:
            worse.append(i + 1)
    pooled = _metrics(before[held], after[held])
    improved = pooled["candidate_rmse_kcal_mol"] < pooled["baseline_rmse_kcal_mol"]
    warnings = [
        "Gas-phase profiles cannot establish transferability or MD accuracy.",
        "Each holdout applies to its requested scan angle. Other profiles may sample similar conformations.",
    ]
    if not improved:
        warnings.append("Pooled held-out error did not decrease.")
    if worse:
        warnings.append(f"Held-out error increased on profiles {worse}.")
    try:
        smoke = smoke_test(mol, restored, mol.GetConformer().GetPositions())
        smoke_ok = True
    except (ValueError, mm.OpenMMException) as exc:
        smoke = {"status": "failed", "error": str(exc)}
        smoke_ok = False
        warnings.append("Candidate failed the isolated ligand smoke test.")
    accepted = improved and not worse and smoke_ok
    report = {
        "status": "review_required" if accepted else "rejected",
        "model": "Joint additive corrections on indexed torsions at fixed QM geometries.",
        "ridge": _RIDGE,
        "training": _metrics(before[train], after[train]),
        "held_out": pooled,
        "held_out_definition": (
            "Requested grid within 22.5 degrees of 0 or 180 on paired profiles and within 45 degrees of 0 otherwise, excluding endpoints."
            if any(paired)
            else "requested grid with |angle| < 45 degrees on each profile"
        ),
        "reference": "Each profile uses its first training QM energy and independent MM offsets fit on training points.",
        "profiles": profiles,
        "candidate_smoke_test": smoke,
        "warnings": warnings,
    }
    folder.mkdir()
    with (folder / "energies.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "profile",
                "angle_deg",
                "subset",
                "qm_hartree",
                "qm_relative_kcal_mol",
                "baseline_aligned_kcal_mol",
                "candidate_aligned_kcal_mol",
                "requested_deg",
                *names,
            ]
        )
        for i in range(n):
            for j, angle in enumerate(grid):
                writer.writerow(
                    [
                        i + 1,
                        angles[i, j, i],
                        "held_out" if held[i, j] else "training",
                        hartree[i, j],
                        qm[i, j],
                        aligned0[i, j],
                        aligned1[i, j],
                        angle,
                        *angles[i, j],
                    ]
                )
    (folder / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if accepted:
        (folder / "candidate.xml").write_text(xml)
    elif diagnostic:
        # Keep a rejected result available to the benchmark, never to the exporter.
        (folder / "rejected.xml").write_text(xml)
    return report
