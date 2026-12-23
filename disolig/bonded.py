"""Fit harmonic bonds and angles at a single QM geometry in kcal/mol, Å and radians.

For a coordinate q the baseline potential is k (q - q0)^2 / 2. Its gradient
changes by k [a (q - q0) - b] grad(q) with k' = k (1 + a), q0' = q0 + b/(1 + a).
Both the gradient and Cartesian Hessian changes are therefore linear in a, b.
Use the full baseline response, including torsions and nonbonded interactions.
"""

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from rdkit import Chem

from .charges import _groups as _resonance_ranks
from .geometry import check_geometry
from .mechanics import KCAL, REFERENCE, smoke_test

STEP = 1e-4
DISPLACEMENT = 0.05
RIDGE = 0.01
MAX_FRACTION = 0.5
MAX_SHIFT = {"bond": 0.025, "angle": math.radians(2.5)}


@dataclass
class _Group:
    kind: str
    rest: float
    k: float
    # OpenMM force index, term index, ordered atom indices
    terms: list[tuple[int, int, tuple[int, ...]]] = field(default_factory=list)


def _graph_ranks(mol: Chem.Mol) -> np.ndarray:
    return np.array(
        Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True, includeAtomMaps=False)
    )


def _labels(ranks: np.ndarray, atoms: tuple[int, ...]) -> tuple[int, ...]:
    labels = tuple(int(ranks[i]) for i in atoms)
    return min(labels, labels[::-1])


def _groups(mol: Chem.Mol, system: mm.System, *, full: bool = False) -> list[_Group]:
    # A single SDF resonance form can distinguish chemically equivalent terminals.
    # Full fitting uses DisoLig's charge and torsion equivalences, still requiring
    # matching MM priors for the entire bond or angle before tying its parameters.
    ranks = _resonance_ranks(mol) if full else _graph_ranks(mol)
    groups: dict[tuple, _Group] = {}
    bonds = set()
    for fi, force in enumerate(system.getForces()):
        if isinstance(force, mm.HarmonicBondForce):
            kind, coordinate = "bond", unit.angstrom
            count, get = force.getNumBonds(), force.getBondParameters
        elif isinstance(force, mm.HarmonicAngleForce):
            kind, coordinate = "angle", unit.radian
            count, get = force.getNumAngles(), force.getAngleParameters
        else:
            continue
        for t in range(count):
            *atoms, eq, stiffness = get(t)
            if kind == "bond":
                if not mol.GetBondBetweenAtoms(*atoms):
                    # CGenFF Urey-Bradley springs remain in the baseline response.
                    if Chem.GetDistanceMatrix(mol)[tuple(atoms)] == 2:
                        continue
                    raise ValueError("Unexpected harmonic pair outside the ligand graph")
                bonds.add(tuple(sorted(atoms)))
            rest = eq.value_in_unit(coordinate)
            k = stiffness.value_in_unit(KCAL / coordinate**2)
            if not (0 < rest < math.inf and 0 < k < math.inf):
                raise ValueError("Bonded fitting requires positive finite harmonic parameters")
            key = (_labels(ranks, tuple(atoms)), rest, k)
            group = groups.setdefault(key, _Group(kind, rest, k))
            group.terms.append((fi, t, tuple(atoms)))
    expected = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    if bonds != expected or not any(g.kind == "angle" for g in groups.values()):
        raise ValueError("Expected matching ligand bonds and harmonic angle terms")
    return list(groups.values())


def _response(system: mm.System, xyz: np.ndarray) -> np.ndarray:
    """First row is the weighted gradient. Remaining rows are the Cartesian Hessian."""
    context = mm.Context(system, mm.VerletIntegrator(0.5 * unit.femtosecond), REFERENCE)

    def grad(positions: np.ndarray) -> np.ndarray:
        context.setPositions(positions * unit.angstrom)
        force = context.getState(getForces=True).getForces(asNumpy=True)
        return -force.value_in_unit(KCAL / unit.angstrom).ravel()

    rows = np.empty((xyz.size + 1, xyz.size))
    rows[0] = grad(xyz) / DISPLACEMENT
    for i, delta in enumerate((STEP * np.eye(xyz.size)).reshape(-1, *xyz.shape)):
        rows[i + 1] = (grad(xyz + delta) - grad(xyz - delta)) / (2 * STEP)
    rows[1:] = (rows[1:] + rows[1:].T) / 2
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite OpenMM gradient or Hessian")
    return rows


def _local_response(xyz: np.ndarray, group: _Group) -> np.ndarray:
    """Two derivative columns on the 6 or 9 local Cartesian coordinates."""
    delta = (STEP * np.eye(xyz.size)).reshape(-1, *xyz.shape)
    points = np.concatenate([xyz[None], xyz + delta, xyz - delta])
    a = points[:, 0] - points[:, 1]
    ra = np.linalg.norm(a, axis=1, keepdims=True)
    a /= ra
    if group.kind == "bond":
        q, dq = ra, np.hstack((a, -a))
    else:
        b = points[:, 2] - points[:, 1]
        rb = np.linalg.norm(b, axis=1, keepdims=True)
        b /= rb
        cos = (a * b).sum(axis=1, keepdims=True)
        if np.any(np.abs(cos) > 0.9999):
            raise ValueError("Near-linear angles require separate treatment")
        q = np.arccos(cos)
        da = (cos * a - b) / (ra * np.sin(q))
        db = (cos * b - a) / (rb * np.sin(q))
        dq = np.hstack((da, -da - db, db))
    gradients = group.k * np.stack(((q - group.rest) * dq, -dq), axis=-1)
    plus, minus = np.split(gradients[1:], 2)
    hess = (plus - minus) / (2 * STEP)
    return np.concatenate((gradients[:1] / DISPLACEMENT, (hess + hess.swapaxes(0, 1)) / 2))


def _fit(
    groups: list[_Group], xyz: np.ndarray, residual: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ridge regression in unit-norm columns with box bounds by coordinate descent."""
    design = np.zeros((*residual.shape, len(groups), 2))
    limits: list[float] = []
    for j, group in enumerate(groups):
        limits.extend((MAX_FRACTION, MAX_SHIFT[group.kind]))
        for _, _, atoms in group.terms:
            idx = (3 * np.array(atoms)[:, None] + np.arange(3)).ravel()
            rows = np.r_[0, idx + 1]
            design[rows[:, None], idx, j, :] += _local_response(xyz[list(atoms)], group)
    matrix = design.reshape(residual.size, -1)
    norm = np.linalg.norm(matrix, axis=0)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Degenerate harmonic response")
    matrix /= norm
    lhs = matrix.T @ matrix + RIDGE * np.eye(len(norm))
    rhs = matrix.T @ residual.ravel()
    bounds = norm * limits
    x = np.clip(np.linalg.solve(lhs, rhs), -bounds, bounds)
    for _ in range(2000):
        prev = x.copy()
        for j in range(len(x)):
            step = (rhs[j] - lhs[j] @ x) / lhs[j, j]
            x[j] = min(bounds[j], max(-bounds[j], x[j] + step))
        if np.max(np.abs(x - prev) / bounds) < 1e-9:
            return (x / norm).reshape(-1, 2), (matrix @ x).reshape(residual.shape)
    raise ValueError("Bounded harmonic parameter fit failed to converge")


def _metrics(error: np.ndarray) -> dict[str, float]:
    return {
        "hessian_rmse_kcal_mol_angstrom2": float(np.sqrt(np.mean(error[1:] ** 2))),
        "gradient_rmse_kcal_mol_angstrom": float(np.sqrt(np.mean(error[0] ** 2)) * DISPLACEMENT),
    }


def fit_bonded(
    folder: Path,
    mol: Chem.Mol,
    system: mm.System,
    xyz: np.ndarray,
    hessian: np.ndarray,
    gradient: np.ndarray,
    *,
    selected_terms: set[tuple[int, ...]] | None = None,
    full: bool = False,
    diagnostic: bool = False,
) -> dict:
    """Fit unweighted Cartesian QM derivatives in atom-major xyz order at one minimum.

    Full mode fits every harmonic bond and angle with local resonance ties.
    Both modes regularize the two linearized changes per group toward zero
    (the input system), using ridge on unit-norm response columns and box bounds.
    Diagnostic runs may retain rejected models for benchmark scoring only.
    """
    if full and selected_terms is not None:
        raise ValueError("Full bonded fitting cannot restrict selected terms")
    xyz, hessian, gradient = (np.asarray(a, dtype=float) for a in (xyz, hessian, gradient))
    if (
        system.getNumParticles() != mol.GetNumAtoms()
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
        or any(system.isVirtualSite(i) for i in range(system.getNumParticles()))
    ):
        raise ValueError("Expected an isolated, unconstrained ligand without virtual sites")
    check_geometry(mol, xyz)
    if (
        hessian.shape != (xyz.size, xyz.size)
        or gradient.shape != xyz.shape
        or not np.isfinite(hessian).all()
        or not np.isfinite(gradient).all()
        or not np.allclose(hessian, hessian.T, rtol=1e-6, atol=1e-5)
    ):
        raise ValueError("Expected a finite symmetric Cartesian Hessian and matching gradient")
    groups = _groups(mol, system, full=full)
    # _groups accepts only covalent stretches or fixed 1-3 springs.
    fixed_ub = sum(
        f.getNumBonds() for f in system.getForces() if isinstance(f, mm.HarmonicBondForce)
    ) - sum(len(g.terms) for g in groups if g.kind == "bond")
    if selected_terms is not None:
        eligible = selected_terms | {key[::-1] for key in selected_terms}
        groups = [g for g in groups if all(atoms in eligible for _, _, atoms in g.terms)]
        covered = {atoms for g in groups for _, _, atoms in g.terms}
        if not groups or not selected_terms.issubset(covered | {k[::-1] for k in covered}):
            raise ValueError("Penalized terms are missing or would break a bonded symmetry group")
    target = np.vstack((gradient.ravel() / DISPLACEMENT, (hessian + hessian.T) / 2))
    baseline = _response(system, xyz)
    changes, prediction = _fit(groups, xyz, target - baseline)
    candidate = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    rows = []
    for number, (group, (a, b)) in enumerate(zip(groups, changes, strict=True), 1):
        rest = group.rest + b / (1 + a)
        k = group.k * (1 + a)
        if rest <= 0 or (group.kind == "angle" and rest > math.pi):
            raise ValueError("Fitted equilibrium coordinate outside physical range")
        for fi, t, atoms in group.terms:
            force = candidate.getForce(fi)
            if group.kind == "bond":
                coordinate = unit.angstrom
                setter = force.setBondParameters
            else:
                coordinate = unit.radian
                setter = force.setAngleParameters
            setter(t, *atoms, rest * coordinate, k * KCAL / coordinate**2)
            rows.append(
                [
                    number,
                    group.kind,
                    " ".join(str(i + 1) for i in atoms),
                    str(coordinate),
                    group.rest,
                    rest,
                    group.k,
                    k,
                ]
            )
    xml = mm.XmlSerializer.serialize(candidate)
    restored = mm.XmlSerializer.deserialize(xml)
    fitted = _response(restored, xyz)
    if not np.allclose(fitted - baseline, prediction, atol=1e-5, rtol=1e-6):
        raise ValueError("Serialized harmonic parameters disagree with the linear response")
    before = _metrics(baseline - target)
    after = _metrics(fitted - target)
    at_bounds = [
        i
        for i, (group, (a, b)) in enumerate(zip(groups, changes, strict=True), 1)
        if abs(a) >= MAX_FRACTION - 1e-9 or abs(b) >= MAX_SHIFT[group.kind] - 1e-9
    ]
    ranks = _graph_ranks(mol)
    resonance_tied = [
        i
        for i, group in enumerate(groups, 1)
        if len({_labels(ranks, atoms) for _, _, atoms in group.terms}) > 1
    ]
    report: dict = {
        "status": "rejected",
        "scope": "full" if full else "penalized" if selected_terms is not None else "all",
        "baseline": before,
        "fitted": after,
        "groups": len(groups),
        "terms": len(rows),
        "group_counts": {kind: sum(g.kind == kind for g in groups) for kind in ("bond", "angle")},
        "term_counts": {
            kind: sum(len(g.terms) for g in groups if g.kind == kind) for kind in ("bond", "angle")
        },
        "variables": 2 * len(groups),
        "resonance_tied_groups": resonance_tied,
        "fixed_urey_bradley_terms": fixed_ub,
        "regularization": "Ridge on column-scaled changes relative to the input MM system",
        "ridge": RIDGE,
        "bounds": {
            "abs_a": MAX_FRACTION,
            "abs_b_angstrom": MAX_SHIFT["bond"],
            "abs_b_radians": MAX_SHIFT["angle"],
        },
        "groups_at_bounds": at_bounds,
        "finite_difference_step_angstrom": STEP,
        "gradient_displacement_angstrom": DISPLACEMENT,
        "warnings": [
            "Both errors are training metrics at one QM geometry. Transferability is untested."
        ],
    }
    if at_bounds:
        report["warnings"].append(f"Inspect groups at parameter bounds {at_bounds}.")
    folder.mkdir()
    with (folder / "parameters.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "group",
                "kind",
                "atoms",
                "coordinate_unit",
                "baseline_equilibrium",
                "fitted_equilibrium",
                "baseline_k_kcal_mol_per_unit2",
                "fitted_k_kcal_mol_per_unit2",
            ]
        )
        writer.writerows(rows)
    if all(after[key] < before[key] - 1e-9 for key in before):
        try:
            report["candidate_smoke_test"] = smoke_test(mol, restored, xyz)
        except (ValueError, mm.OpenMMException) as exc:
            report["warnings"].append(f"Candidate smoke test failed. {exc}")
        else:
            report["status"] = "review_required"
            (folder / "candidate.xml").write_text(xml)
    else:
        report["warnings"].append("Hessian and gradient errors did not both decrease.")
    if diagnostic and report["status"] == "rejected":
        (folder / "rejected.xml").write_text(xml)
        report["warnings"].append("rejected.xml is for diagnostic scoring only.")
    (folder / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
