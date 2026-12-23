"""Serial gas-phase ORCA optimization and relaxed torsional scan."""

import itertools
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from .charges import _groups
from .geometry import check_geometry

LEVELS = {"r2scan-3c": "r2SCAN-3c", "hf-3-21g": "HF 3-21G"}


@dataclass
class Scan:
    indices: tuple[int, ...]  # zero based
    angles: np.ndarray  # measured in degrees
    energies: np.ndarray  # hartree
    positions: np.ndarray  # angstrom


def paired_quartets(mol: Chem.Mol, indices: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Enumerate equivalent SP2 heavy terminals on a validated zero-based quartet.

    A rigid twofold pattern can occur at either or both ends. Keep the
    requested quartet first so its angle can be compared to the QM grid.
    """
    ranks = _groups(mol)
    ends = []
    for terminal, center, other in (indices[:3], indices[:0:-1]):
        atom = mol.GetAtomWithIdx(center)
        choices = [terminal]
        if (
            atom.GetHybridization() == Chem.HybridizationType.SP2
            and atom.GetDegree() == 3
            and mol.GetAtomWithIdx(terminal).GetAtomicNum() > 1
        ):
            choices.extend(
                b.GetIdx()
                for b in atom.GetNeighbors()
                if b.GetIdx() not in (terminal, other) and ranks[b.GetIdx()] == ranks[terminal]
            )
        ends.append(choices)
    return [(i, indices[1], indices[2], last) for i, last in itertools.product(*ends)]


def torsion_indices(
    mol: Chem.Mol, atoms: list[int], *, allow_paired: bool = False
) -> tuple[int, ...]:
    indices = tuple(i - 1 for i in atoms)
    if (
        len(indices) != 4
        or len(set(indices)) != 4
        or min(indices) < 0
        or max(indices) >= mol.GetNumAtoms()
    ):
        raise ValueError("Use four distinct one-based atom indices from atoms.csv")
    if not all(mol.GetBondBetweenAtoms(i, j) for i, j in itertools.pairwise(indices)):
        raise ValueError("Torsion atoms must be bonded in sequence. See atoms.csv")
    bond = mol.GetBondBetweenAtoms(indices[1], indices[2])
    if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
        raise ValueError("Only acyclic single central bonds can be scanned")
    if any(
        mol.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP for i in indices[1:3]
    ):
        raise ValueError("A linear central atom cannot define a torsion")
    # Require every equivalent choice to participate in the correction.
    ranks = _groups(mol) if allow_paired else Chem.CanonicalRankAtoms(mol, breakTies=False)
    quartets = paired_quartets(mol, indices) if allow_paired else [indices]
    for position, (terminal, center, other) in zip(
        (0, 3), (indices[:3], indices[:0:-1]), strict=True
    ):
        covered = {q[position] for q in quartets}
        if any(
            b.GetIdx() != other
            and b.GetIdx() not in covered
            and ranks[b.GetIdx()] == ranks[terminal]
            for b in mol.GetAtomWithIdx(center).GetNeighbors()
        ):
            raise ValueError("Equivalent outer atoms require a symmetry-aware multi-torsion fit")
    return indices


def _read_frames(
    file: Path, mol: Chem.Mol, steps: int, scan: bool
) -> tuple[np.ndarray, np.ndarray]:
    # ORCA 6.0.1 inserts '>' between records, other builds use plain multi-XYZ.
    rows = [s.strip() for s in file.read_text().splitlines() if s.strip() not in {"", ">"}]
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    n = len(symbols)
    if len(rows) != (n + 2) * steps:
        raise ValueError(f"Incomplete or extra XYZ frames in {file}")
    frames = []
    energies = []
    for step in range(steps):
        offset = step * (n + 2)
        if int(rows[offset]) != n:
            raise ValueError("ORCA atom count mismatch")
        comment = rows[offset + 1]
        match = re.search(r"\bE\s+(\S+)$", comment)
        if not match or not math.isfinite(float(match[1])):
            raise ValueError(f"Invalid ORCA energy in {file}")
        if scan and not re.search(
            rf"Relaxed Surface Scan Step\s+{step + 1}\b", comment, re.IGNORECASE
        ):
            raise ValueError("Missing or reordered ORCA scan steps")
        energies.append(float(match[1]))
        atoms = [row.split() for row in rows[offset + 2 : offset + 2 + n]]
        if [a[0] for a in atoms] != symbols:
            raise ValueError("ORCA element order changed")
        coords = np.array([a[1:] for a in atoms], dtype=float)
        check_geometry(mol, coords)
        frames.append(coords)
    return np.array(frames), np.array(energies)


def read_scan(folder: Path, mol: Chem.Mol, indices: tuple[int, ...], steps: int) -> Scan:
    frames, energies = _read_frames(folder / "scan.allxyz", mol, steps, True)
    data = np.loadtxt(folder / "scan.relaxscanact.dat")
    if data.shape != (steps, 2) or not np.allclose(data[:, 1], energies, atol=1e-7, rtol=0):
        raise ValueError("ORCA scan table and XYZ energies disagree")
    conf = Chem.Conformer(mol.GetConformer())
    actual = []
    for xyz in frames:
        for i, pos in enumerate(xyz):
            conf.SetAtomPosition(i, pos)
        actual.append(rdMolTransforms.GetDihedralDeg(conf, *indices))
    angles = np.array(actual)
    grid = np.linspace(-180, 180, steps, endpoint=False)
    for measured in [angles, data[:, 0]]:
        delta = (measured - grid + 180) % 360 - 180
        if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 0.5:
            raise ValueError(
                "ORCA scan does not match the requested torsion grid within 0.5 degrees"
            )
    return Scan(indices, angles, energies, frames)


def run_orca(
    folder: Path,
    mol: Chem.Mol,
    level: str,
    *,
    indices: tuple[int, ...] | None = None,
    steps: int = 24,
    dry_run: bool = False,
) -> tuple[dict, Scan | None]:
    name = "scan" if indices else "opt"
    lines = [f"! {LEVELS[level]} TightSCF Opt"]
    if indices:
        ids = " ".join(map(str, indices))
        lines += [
            "%geom",
            "  Scan",
            f"    D {ids} = -180, {180 - 360 / steps:.9f}, {steps}",
            "  end",
            "end",
        ]
    lines.append(f"* xyz {Chem.GetFormalCharge(mol)} 1")
    lines.extend(Chem.MolToXYZBlock(mol, precision=10).splitlines()[2:])
    lines.append("*")
    inp = folder / f"{name}.inp"
    inp.write_text("\n".join(lines) + "\n")
    binary = shutil.which("orca")
    cmd = [str(Path(binary).resolve()) if binary else "orca", inp.name]
    result: dict = {
        "status": "planned",
        "method": LEVELS[level],
        "command": cmd,
        "phase": "gas",
        "warnings": [],
        "files": [inp.name],
    }
    if indices:
        result.update(atom_indices=[i + 1 for i in indices], points=steps)
    if level == "hf-3-21g":
        result["warnings"].append("HF/3-21G is for software testing only.")
    if dry_run:
        return result, None
    if not binary:
        raise FileNotFoundError("Install ORCA and put its executable on PATH")
    log = folder / f"{name}.out"
    with log.open("w") as handle:
        run = subprocess.run(
            cmd,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    text = log.read_text(errors="replace")
    if run.returncode or "ORCA TERMINATED NORMALLY" not in text:
        raise RuntimeError(f"ORCA failed. See {log}")
    if text.count("THE OPTIMIZATION HAS CONVERGED") != (steps if indices else 1):
        raise RuntimeError(f"ORCA did not confirm convergence at each geometry. See {log}")
    version = re.search(r"Program Version\s+(\S+)", text)
    result.update(status="completed", version=version[1] if version else None)
    result["files"].append(log.name)
    if indices:
        scan = read_scan(folder, mol, indices, steps)
        result["files"].extend(["scan.relaxscanact.dat", "scan.allxyz"])
        return result, scan
    frames, energies = _read_frames(folder / "opt.xyz", mol, 1, False)
    optimized = check_geometry(mol, frames[0])
    (folder / "opt.sdf").write_text(Chem.MolToMolBlock(optimized) + "$$$$\n")
    result["files"].extend(["opt.xyz", "opt.sdf"])
    result["energy_hartree"] = float(energies[0])
    return result, None
