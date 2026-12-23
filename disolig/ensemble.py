"""Shared ESP charges for an ensemble with fixed connectivity and protonation."""

from pathlib import Path

import numpy as np
from rdkit import Chem

from .charges import BOHR_ANGSTROM, _coordinates, _fit_frames, _frame
from .geometry import check_geometry


def fit_ensemble(
    folder: Path,
    mol: Chem.Mol,
    positions: np.ndarray,
    grids: list[np.ndarray],
    potentials: list[np.ndarray],
    masks: list[np.ndarray],
    baseline: np.ndarray | None = None,
    *,
    bohr_angstrom: float = BOHR_ANGSTROM,
) -> dict:
    """Fit one set of charges to C equally weighted conformers.

    For N atoms, minimize mean_c(||A_c q - v_c||² / m_c) + 1e-6 ||q||² / N.
    Here each A_c and v_c uses only the m_c training points of conformer c.
    The coordinate arrays (C,N,3) and absolute grids use Å in the same frame.
    Potentials are Hartree/e. True masks identify held points. The molecular
    charge and atom equivalences apply to the common q as in fit_charges.

    Aggregate RMSE is sqrt(mean_c(RMSE_c²)) for each split and charge model.
    These weights balance grid sizes and assume no population information.
    All conformers contribute to training. Evaluation probes other points on
    those conformers and cannot establish transfer to unseen conformations.
    Atom identity and grid order must be preserved by the caller. Geometry
    checks cannot detect every possible permutation of equivalent atoms.
    """
    xyz = np.asarray(positions, dtype=float)
    count = len(grids)
    if (
        count == 0
        or xyz.shape != (count, mol.GetNumAtoms(), 3)
        or len(potentials) != count
        or len(masks) != count
    ):
        raise ValueError("Expected one (atoms, 3) geometry, grid, ESP and mask per conformer")
    # The supplied positions are authoritative even if mol contains other poses.
    template = Chem.Mol(mol)
    template.RemoveAllConformers()
    template.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    frames = []
    for number, (coords, grid, esp, mask) in enumerate(
        zip(xyz, grids, potentials, masks, strict=True), 1
    ):
        try:
            pose = check_geometry(template, coords)
            frames.append(_frame(_coordinates(pose), grid, esp, mask, bohr_angstrom))
        except ValueError as exc:
            raise ValueError(f"Conformer {number}: {exc}") from exc
    return _fit_frames(folder, mol, frames, baseline, bohr_angstrom)
