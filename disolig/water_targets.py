"""Construct hydrogen-bond axes and validate the isolated r²SCAN-3c results."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski

from .mechanics import HARTREE_TO_KCAL_MOL
from .psi_backend import LEVELS, _python
from .water_worker import CHECK_STEPS, place_water


def _command() -> list[str]:
    return [_python(), "-I", "-B", str(Path(__file__).with_name("water_worker.py").resolve())]


def check_worker() -> None:
    """Check the separate Psi4 interpreter before starting a Hessian."""
    check = subprocess.run([*_command(), "--check"], check=False, capture_output=True)
    if check.returncode:
        raise ValueError(
            f"Check {_python()} for Psi4, DFTD4, mctc-gcp and SciPy >= 1.14 for COBYQA"
        )


def _unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-7:
        raise ValueError("Degenerate hydrogen bond direction")
    return v / norm


def _perp(axis):
    return _unit(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))]))


def _axes(mol: Chem.Mol, xyz: np.ndarray, index: int) -> list[np.ndarray]:
    """Acceptor rays. Use two in-plane directions at a terminal trigonal oxygen."""
    atom = mol.GetAtomWithIdx(index)
    neighbors = [a.GetIdx() for a in atom.GetNeighbors()]
    vectors = [_unit(xyz[index] - xyz[i]) for i in neighbors]
    if len(neighbors) == 1 and atom.GetAtomicNum() in (8, 16):
        center = mol.GetAtomWithIdx(neighbors[0])
        others = [a.GetIdx() for a in center.GetNeighbors() if a.GetIdx() != index]
        if others and center.GetHybridization() == Chem.HybridizationType.SP2:
            axis = vectors[0]
            aux = xyz[others[0]] - xyz[neighbors[0]]
            v = _unit(aux - (aux @ axis) * axis)
            return [0.5 * axis + sign * np.sqrt(0.75) * v for sign in (-1, 1)]
    if len(neighbors) == 2 and atom.GetHybridization() == Chem.HybridizationType.SP3:
        bisector = _unit(sum(vectors))
        normal = _unit(np.cross(*vectors))
        return [bisector / np.sqrt(3) + sign * np.sqrt(2 / 3) * normal for sign in (-1, 1)]
    return [_unit(sum(vectors))]


def candidate_sites(mol: Chem.Mol) -> list[tuple[str, int, int | None]]:
    """Find donor and acceptor atoms independently of the optimized geometry."""
    candidates: list[tuple[str, int, int | None]] = []
    for (i,) in mol.GetSubstructMatches(Lipinski.HDonorSmarts):
        for h in mol.GetAtomWithIdx(i).GetNeighbors():
            if h.GetAtomicNum() == 1:
                candidates.append(("donor", i, h.GetIdx()))
    # Explicit hydrogens can cause a carboxylic OH to match RDKit's acceptor query.
    acidic = {a for a, *_ in mol.GetSubstructMatches(Chem.MolFromSmarts("[O;H1]-[C,S,P]=O"))}
    for (i,) in mol.GetSubstructMatches(Lipinski.HAcceptorSmarts):
        if i not in acidic:
            candidates.append(("acceptor", i, None))
    return candidates


def sites_for(
    mol: Chem.Mol, selections: list[str], starts: int, number: int = 1
) -> tuple[list[dict], list[dict]]:
    xyz = mol.GetConformer().GetPositions()
    sites = []
    skipped = []
    matched = set()
    for role, i, h_index in candidate_sites(mol):
        key = f"{role}:{i + 1}"
        label = key if h_index is None else f"{key}:{h_index + 1}"
        if selections and not {key, label}.intersection(selections):
            continue
        matched.update({key, label}.intersection(selections))
        try:
            axes = [_unit(xyz[h_index] - xyz[i])] if h_index is not None else _axes(mol, xyz, i)
        except ValueError as exc:
            skipped.append({"site": label, "reason": str(exc)})
            continue
        distance = 3.25 if mol.GetAtomWithIdx(i).GetAtomicNum() == 16 else 2.9
        trials = []
        for axis in axes:
            side = _perp(axis)
            scored = []
            for phi in np.arange(24) * np.pi / 12 + 0.067:
                w = place_water(
                    xyz[i],
                    axis,
                    side,
                    role,
                    distance,
                    phi,
                    np.array([0.96, 0.96]),
                    np.deg2rad(104.5),
                )
                d = np.linalg.norm(xyz[:, None] - w[None, :], axis=-1)
                d[i, :] = np.inf
                if h_index is not None:
                    d[h_index, :] = np.inf
                # Steric ranking only. The actual water geometry and energy come from Psi4.
                min_d = np.array([1.7 if a.GetAtomicNum() == 1 else 2.4 for a in mol.GetAtoms()])[
                    :, None
                ]
                ratios = d / (min_d * np.array([1.0, 0.74, 0.74]))
                if np.min(ratios) > 0.94:
                    scored.append((float(np.sum(ratios**-8)), float(phi)))
            if scored:
                scored.sort()
                trials.append((scored[0][0], axis, side, scored))
        if not trials:
            skipped.append({"site": label, "reason": "No accessible starting water orientation"})
            continue
        _, axis, side, scored = min(trials, key=lambda row: row[0])
        period = np.pi if role == "donor" else 2 * np.pi
        twists = [scored[0][1]]
        for _, phi in scored[1:]:
            if len(twists) >= starts:
                break
            if (
                min(abs((phi - t + period / 2) % period - period / 2) for t in twists)
                >= 0.65 * period / starts
            ):
                twists.append(phi)
        sites.append(
            {
                "id": f"conf-{number:02d}:{label}",
                "role": role,
                "atom_index": i,
                "hydrogen_index": h_index,
                "axis": axis.tolist(),
                "perpendicular": side.tolist(),
                "initial_twists_rad": twists,
                "initial_distance_A": distance,
            }
        )
    if set(selections) != matched:
        raise ValueError(
            f"Unrecognized or ineligible water sites: {sorted(set(selections) - matched)}"
        )
    if selections and skipped:
        raise ValueError(f"Requested water contacts unavailable: {skipped}")
    if not sites:
        raise ValueError(f"No accessible ligand hydrogen-bond donor or acceptor sites. {skipped}")
    return sites, skipped


def make_request(poses: list[Chem.Mol], selections: list[str], starts: int) -> dict:
    mol = poses[0]
    request: dict = {
        "method": LEVELS["r2scan-3c"],
        "charge": Chem.GetFormalCharge(mol),
        "elements": [a.GetSymbol() for a in mol.GetAtoms()],
        "multiplicity": 1,
        "search": {
            "method": "COBYQA",
            "variables": ["heavy_atom_to_water_O_A", "axial_rotation_rad"],
            "energy_kcal_mol": "unscaled dimer minus frozen monomers",
            "central_difference_steps": list(CHECK_STEPS),
        },
        "kcal_mol_per_hartree": HARTREE_TO_KCAL_MOL,
        "frames": [],
    }
    for n, pose in enumerate(poses, 1):
        sites, skipped = sites_for(pose, selections, starts, n)
        request["frames"].append(
            {
                "ligand_xyz_A": pose.GetConformer().GetPositions().tolist(),
                "sites": sites,
                "skipped": skipped,
            }
        )
    return request


def run_worker(folder: Path, request: dict) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "request.json").write_text(json.dumps(request, indent=2, allow_nan=False) + "\n")
    threads = int(os.getenv("DISOLIG_QM_THREADS", "1"))
    if threads < 1:
        raise ValueError("DISOLIG_QM_THREADS must be positive")
    with (folder / "worker.log").open("w") as log:
        p = subprocess.run(
            _command(),
            cwd=folder,
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=dict(
                os.environ,
                OMP_NUM_THREADS=str(threads),
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            ),
        )
    if p.returncode or not (folder / "results.json").is_file():
        raise RuntimeError(f"Water QM failed. Inspect {folder / 'worker.log'}")
    return json.loads((folder / "results.json").read_text())


def validated_targets(request: dict, data: dict) -> list[dict]:
    """Reconstruct energies, geometry and orientation before accepting any water target."""
    if (
        data.get("method") != LEVELS["r2scan-3c"]
        or request["method"] != data["method"]
        or not all(data.get(k) for k in ("version", "gcp", "dftd4"))
        or len(data.get("frames", [])) != len(request["frames"])
    ):
        raise ValueError("Incomplete or mismatched r²SCAN-3c water results")

    def corrections(record):
        parts = np.array([record["d4_hartree"], record["gcp_hartree"]])
        if not np.isfinite(parts).all() or np.any(np.abs(parts) < 1e-12):
            raise ValueError("Missing D4 or gCP in water target")

    corrections(data["water_corrections"])
    monomer = np.array(data["water_xyz_A"])
    if monomer.shape != (3, 3) or not np.isfinite(monomer).all():
        raise ValueError("Invalid water monomer geometry")
    delta = monomer[1:] - monomer[0]
    lengths = np.linalg.norm(delta, axis=1)
    if min(lengths) < 0.8 or max(lengths) > 1.1:
        raise ValueError("Unphysical O-H distance")
    angle = np.arccos(delta[0] @ delta[1] / np.prod(lengths))
    if not 90 < np.degrees(angle) < 120:
        raise ValueError("Unphysical H-O-H angle")
    targets = []
    for frame, output in zip(request["frames"], data["frames"], strict=True):
        corrections(output["ligand_corrections"])
        xyz = np.array(frame["ligand_xyz_A"])
        for site, item in zip(frame["sites"], output["sites"], strict=True):
            corrections(item["corrections"])
            radius = item["distance_A"]
            energy = (
                item["dimer_hartree"] - output["ligand_hartree"] - data["water_hartree"]
            ) * HARTREE_TO_KCAL_MOL
            expected = place_water(
                xyz[site["atom_index"]],
                np.array(site["axis"]),
                np.array(site["perpendicular"]),
                site["role"],
                radius,
                item["twist_rad"],
                lengths,
                angle,
            )
            grad = np.array(item["derivatives"])
            curvature = np.array(item.get("diagonal_curvatures", []))
            if (
                site["id"] != item["id"]
                or not 2.21 < radius < 4.49
                or not energy < 0
                or not np.isclose(energy, item["energy_kcal_mol"], atol=1e-6, rtol=0)
                or grad.shape != (2,)
                or not (np.abs(grad) < 0.01).all()
                or curvature.shape != (2,)
                or not np.isfinite(curvature).all()
                or not (curvature > 0).all()
                or not np.prod(curvature) > item.get("mixed_curvature", np.nan) ** 2
                or item["converged_starts"] < 1
                or np.shape(item["water_xyz_A"]) != (3, 3)
                or not np.allclose(expected, item["water_xyz_A"], atol=1e-7, rtol=0)
            ):
                raise ValueError(f"Invalid water target or unconverged site {site['id']}")
            targets.append(
                {
                    **site,
                    **{k: v for k, v in item.items() if k != "history"},
                    "ligand_xyz_A": frame["ligand_xyz_A"],
                }
            )
    if not targets:
        raise ValueError("No validated water contacts")
    return targets
