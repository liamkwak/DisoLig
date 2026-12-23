"""Select an ESP training ensemble while preserving the prepared atom order."""

from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers, rdMolAlign

from .geometry import check_geometry

RMS_CUTOFF = 0.25


def select_poses(mol: Chem.Mol, count: int, trials: int, seed: int) -> tuple[list[Chem.Mol], dict]:
    """Keep the input first, then low-energy distinct explicit-H MMFF94s minima."""
    if count < 1 or trials < 1:
        raise ValueError("A positive ESP conformer count and trial count are required")
    poses = [mol]
    report: dict = {"count": count, "first": "prepared ligand"}
    if count == 1:
        return poses, report
    if not rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
        raise ValueError("Generating additional ESP conformers requires MMFF parameters")
    candidates = Chem.Mol(mol)
    settings: Any = rdDistGeom.ETKDGv3()
    settings.randomSeed = seed
    settings.numThreads = 1
    # Retain polar hydrogen rotamers that heavy-atom pruning can discard.
    settings.pruneRmsThresh = -1.0
    ids = rdDistGeom.EmbedMultipleConfs(candidates, numConfs=trials, params=settings)
    results = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(
        candidates, numThreads=1, maxIters=1000, mmffVariant="MMFF94s"
    )
    report.update(
        method="ETKDGv3 / MMFF94s, all-atom symmetry-aware RMSD",
        seed=seed,
        trials=trials,
        embedded=len(ids),
        threshold_angstrom=RMS_CUTOFF,
        additional=[],
    )
    for (status, energy), idx in sorted(zip(results, ids, strict=True)):
        if status or not np.isfinite(energy):
            continue
        pose = check_geometry(mol, candidates.GetConformer(idx).GetPositions())
        # GetBestRMS aligns its first argument in place. Do not alter the QM input.
        separation = min(
            rdMolAlign.GetBestRMS(Chem.Mol(pose), old, maxMatches=10000) for old in poses
        )
        if separation <= RMS_CUTOFF:
            continue
        poses.append(pose)
        report["additional"].append(
            {"trial_id": idx, "mmff_kcal_mol": energy, "nearest_previous_rmsd_angstrom": separation}
        )
        if len(poses) == count:
            return poses, report
    raise ValueError(
        f"Found only {len(poses)} distinct ESP conformers for {count} requested. "
        "Increase --conformers or decrease --esp-conformers."
    )
