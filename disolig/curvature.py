"""Validate a Psi4 Cartesian Hessian before using it for parameter fitting."""

from dataclasses import dataclass

import numpy as np

from .mechanics import HARTREE_TO_KCAL_MOL


@dataclass
class Curvature:
    xyz: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray
    checks: dict


def internal_basis(xyz: np.ndarray) -> np.ndarray:
    """Complement of translations and infinitesimal rotations, unweighted Cartesian."""
    centered = xyz - xyz.mean(axis=0)
    rigid = np.column_stack(
        [np.tile(axis, len(xyz)) for axis in np.eye(3)]
        + [np.cross(centered, axis).ravel() for axis in np.eye(3)]
    )
    if np.linalg.matrix_rank(rigid) != 6:
        raise ValueError("The bonded fit requires a nonlinear molecule")
    return np.linalg.qr(rigid, mode="complete")[0][:, 6:]


def checked_curvature(frame: dict, bohr: float) -> Curvature:
    xyz = np.asarray(frame["positions_angstrom"], dtype=float)
    gradient = np.asarray(frame.get("gradient_hartree_per_bohr"), dtype=float)
    hessian = np.asarray(frame.get("hessian_hartree_per_bohr2"), dtype=float)
    n = xyz.size
    if (
        gradient.shape != xyz.shape
        or hessian.shape != (n, n)
        or not np.isfinite(gradient).all()
        or not np.isfinite(hessian).all()
        or not np.allclose(hessian, hessian.T, rtol=0, atol=1e-7)
    ):
        raise ValueError("Missing or invalid Psi4 gradient or Cartesian Hessian")
    residual = float(np.max(np.abs(gradient)))
    if residual > 5e-5:
        raise ValueError("QM gradient is too large for a stationary-point fit")
    hessian = (hessian + hessian.T) / 2
    basis = internal_basis(xyz)
    eigenvalues = np.linalg.eigvalsh(basis.T @ hessian @ basis)
    if eigenvalues[0] <= 1e-7:
        raise ValueError("Nonpositive or unresolved internal curvature. Try a different conformer")
    checks = {
        "max_abs_gradient_hartree_per_bohr": residual,
        "internal_cartesian_eigenvalues_hartree_per_bohr2": eigenvalues.tolist(),
        "mass_weighted": False,
    }
    return Curvature(
        xyz,
        gradient * (HARTREE_TO_KCAL_MOL / bohr),
        hessian * (HARTREE_TO_KCAL_MOL / bohr**2),
        checks,
    )
