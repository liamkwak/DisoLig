"""Score complete OpenMM ligand models against common gas-phase QM data."""

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import openmm as mm
from openmm import unit
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from . import bonded
from .geometry import check_geometry
from .joint import _measure_angles, joint_holdout
from .mechanics import HARTREE_TO_KCAL_MOL, REFERENCE, _energies, _measure, smoke_test
from .qm import Scan, paired_quartets, torsion_indices


def _rms(values: np.ndarray) -> float:
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite, nonempty benchmark measurements")
    return float(np.sqrt(np.mean(values**2)))


def _geometry(mol: Chem.Mol, system: mm.System, xyz: np.ndarray) -> dict:
    """Use the ligand graph, regardless of MM term grouping or Urey–Bradley pairs."""
    context = mm.Context(system, mm.VerletIntegrator(0.5 * unit.femtosecond), REFERENCE)
    context.setPositions(xyz * unit.angstrom)
    initial, _ = _measure(context)
    force_unit = unit.kilojoule_per_mole / unit.nanometer
    tolerance = 0.001
    mm.LocalEnergyMinimizer.minimize(context, tolerance * force_unit, 5000)
    energy, relaxed = _measure(context)
    forces = context.getState(getForces=True).getForces(asNumpy=True)
    residual = _rms(forces.value_in_unit(force_unit))
    if energy > initial + 1e-5 or residual > tolerance:
        raise ValueError(f"Minimization failed, RMS force {residual:g} kJ/mol/nm")

    reference = mol.GetConformer()
    minimized = check_geometry(mol, relaxed).GetConformer()
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]
    angles = [
        (a.GetIdx(), center.GetIdx(), b.GetIdx())
        for center in mol.GetAtoms()
        for a, b in combinations(center.GetNeighbors(), 2)
    ]

    def rmse(measure, indices) -> float:
        return _rms(np.array([measure(minimized, *q) - measure(reference, *q) for q in indices]))

    return {
        "n_bonds": len(bonds),
        "n_angles": len(angles),
        "bond_rmse_angstrom": rmse(rdMolTransforms.GetBondLength, bonds),
        "angle_rmse_deg": rmse(rdMolTransforms.GetAngleDeg, angles),
        "rms_force_kj_mol_nm": residual,
        "minimized_positions_angstrom": relaxed.tolist(),
    }


def _torsions(mol: Chem.Mol, system: mm.System, scans: list[Scan]) -> dict:
    """Apply the joint fit's holdout and a training-only offset per scan."""
    steps = len(scans[0].angles)
    if not steps:
        raise ValueError("Empty torsion scan")
    grid = np.linspace(-180, 180, steps, endpoint=False)
    quartets = [
        torsion_indices(mol, [int(i) + 1 for i in s.indices], allow_paired=True) for s in scans
    ]
    if len({frozenset(q[1:3]) for q in quartets}) != len(scans):
        raise ValueError("Benchmark scans must have distinct central bonds")
    paired = [len(paired_quartets(mol, q)) > 1 for q in quartets]
    held = joint_holdout(grid, paired)
    train = ~held
    angles = _measure_angles(mol, scans, grid, quartets)
    hartree = np.stack([s.energies for s in scans])
    anchor = train.argmax(axis=1)
    qm = (hartree - hartree[np.arange(len(scans)), anchor, None]) * HARTREE_TO_KCAL_MOL
    energies = _energies(system, np.concatenate([s.positions for s in scans])).reshape(qm.shape)
    offsets = np.array([d[t].mean() for d, t in zip(qm - energies, train, strict=True)])
    aligned = energies + offsets[:, None]
    errors = qm - aligned

    def metrics(values: np.ndarray) -> dict:
        return {"n": int(values.size), "rmse_kcal_mol": _rms(values)}

    profiles = []
    for i, quartet in enumerate(quartets):
        profiles.append(
            {
                "profile": i + 1,
                "atom_indices": [j + 1 for j in quartet],
                "training": metrics(errors[i, train[i]]),
                "held_out": metrics(errors[i, held[i]]),
                "offset_kcal_mol": float(offsets[i]),
                "reference_requested_deg": float(grid[anchor[i]]),
                "points": [
                    {
                        "requested_deg": float(target),
                        "measured_deg": float(angles[i, j, i]),
                        "subset": "held_out" if held[i, j] else "training",
                        "qm_relative_kcal_mol": float(qm[i, j]),
                        "mm_aligned_kcal_mol": float(aligned[i, j]),
                    }
                    for j, target in enumerate(grid)
                ],
            }
        )
    return {
        "training": metrics(errors[train]),
        "held_out": metrics(errors[held]),
        "profiles": profiles,
    }


def score_model(
    mol: Chem.Mol,
    system: mm.System,
    xyz: np.ndarray,
    hessian: np.ndarray,
    gradient: np.ndarray,
    scans: Sequence[Scan],
) -> dict:
    """Re-evaluate a model in kcal/mol and Å without altering its parameters.

    Supply the validated QM minimum, Hessian and gradient in DisoLig units
    and the same aligned scans (Hartree) for every model. An empty sequence
    permits a bonded-only evaluation. Invalid input or failed checks raise.
    """
    if (
        system.getNumParticles() != mol.GetNumAtoms()
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
        or any(system.isVirtualSite(i) for i in range(system.getNumParticles()))
    ):
        raise ValueError("Expected an isolated, unconstrained ligand without virtual sites")
    xyz, hessian, gradient = (np.asarray(a, dtype=float) for a in (xyz, hessian, gradient))
    mol = check_geometry(mol, xyz)
    if (
        hessian.shape != (xyz.size, xyz.size)
        or gradient.shape != xyz.shape
        or not np.isfinite(gradient).all()
        or not np.isfinite(hessian).all()
        or not np.allclose(hessian, hessian.T, rtol=1e-6, atol=1e-5)
    ):
        raise ValueError("Expected a finite symmetric Cartesian Hessian and matching gradient")
    target = np.vstack((gradient.ravel() / bonded.DISPLACEMENT, (hessian + hessian.T) / 2))
    local = bonded._metrics(bonded._response(system, xyz) - target)
    geometry = _geometry(mol, system, xyz)
    smoke = smoke_test(mol, system, xyz)
    warnings = [
        "The local derivatives and geometry share one QM minimum used in bonded fitting.",
        "The isolated ligand smoke test does not establish accuracy in solution.",
    ]
    torsions = None
    if len(scans):
        torsions = _torsions(mol, system, list(scans))
        warnings.append(
            "Torsion energies use fixed QM geometries and a training-only offset per scan. "
            "Held-out angles across profiles may sample related conformations."
        )
    return {
        "local": local,
        "geometry": geometry,
        "torsions": torsions,
        "smoke_test": {"status": "passed", **smoke},
        "warnings": warnings,
    }
