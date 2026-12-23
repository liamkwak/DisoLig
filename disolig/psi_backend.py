"""Local Psi4 jobs with explicit geometry and ESP units at the process boundary."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign, rdMolTransforms

from .charges import BOHR_ANGSTROM, make_grid
from .conformers import RMS_CUTOFF, select_poses
from .curvature import Curvature, checked_curvature
from .ensemble import fit_ensemble
from .geometry import check_geometry
from .qm import Scan

SINGLE_POINT = "wb97m-v/def2-tzvpp"
LEVELS = {
    "r2scan-3c": "r2scan3c/def2-mtzvpp",
    "hf-6-31g-star": "hf/6-31g*",
    "pbe0-def2-svp": "pbe0/def2-svp",
    "hf-3-21g": "hf/3-21g",
}
ESP_LEVELS = {
    **{key: method for key, method in LEVELS.items() if key != "r2scan-3c"},
    "wb97m-v-def2-tzvpp": SINGLE_POINT,
    "wb97m-v-def2-tzvppd": "wb97m-v/def2-tzvppd",
}


def _python() -> str:
    override = os.environ.get("DISOLIG_PSI4_PYTHON")
    if override:
        return str(Path(override).expanduser().absolute())
    local = Path(__file__).resolve().parents[1] / ".psi4-env/bin/python"
    return str(local) if local.is_file() else sys.executable


def _request(mol: Chem.Mol, level: str, task: str) -> dict:
    methods = ESP_LEVELS if task == "esp" else LEVELS
    return {
        "task": task,
        "method": SINGLE_POINT if task == "single_points" else methods[level],
        "charge": Chem.GetFormalCharge(mol),
        "multiplicity": 1,
        "elements": [a.GetSymbol() for a in mol.GetAtoms()],
        "positions_angstrom": [mol.GetConformer().GetPositions().tolist()],
    }


def _check_results(mol: Chem.Mol, request: dict, output: dict) -> None:
    if (
        output.get("task") != request["task"]
        or output.get("method") != request["method"]
        or not output.get("version")
        or not np.isclose(output.get("bohr_angstrom", 0), BOHR_ANGSTROM, rtol=1e-8, atol=0)
        or len(output.get("frames", [])) != len(request["positions_angstrom"])
    ):
        raise ValueError("Incomplete or mismatched Psi4 results")
    for i, frame in enumerate(output["frames"]):
        if (
            frame.get("number") != i + 1
            or frame.get("elements") != request["elements"]
            or frame.get("charge") != request["charge"]
            or frame.get("multiplicity") != request["multiplicity"]
            or not np.isfinite(float(frame.get("energy_hartree", "nan")))
        ):
            raise ValueError("Psi4 frame order, elements, state or energy mismatch")
        xyz = np.asarray(frame.get("positions_angstrom"), dtype=float)
        check_geometry(mol, xyz)
        if request["method"] == LEVELS["r2scan-3c"] and request["task"] in (
            "opt",
            "scan",
            "hessian",
        ):
            d4 = frame.get("d4_hartree", np.nan)
            total = frame.get("d4_plus_gcp_hartree", np.nan)
            if (
                not output.get("dftd4")
                or not output.get("gcp")
                or not np.isfinite([d4, total]).all()
                or d4 == 0
                or abs(total - d4) < 1e-12
            ):
                raise ValueError("Missing r²SCAN-3c D4 or geometric counterpoise correction")
        if request["method"].startswith("wb97m-v/"):
            if request["task"] == "esp" and frame.get("density_method") != request["method"]:
                raise ValueError("Psi4 ESP density functional or basis differs from request")
            vv10 = frame.get("vv10_hartree", 0)
            if not np.isfinite(vv10) or not vv10:
                raise ValueError("Missing VV10 correction for ωB97M-V")
        if request["task"] in ("esp", "evaluate", "single_points") and not np.allclose(
            xyz, request["positions_angstrom"][i], rtol=0, atol=1e-8
        ):
            raise ValueError(
                f"Psi4 {request['task'].upper()} geometry differs from the fitting frame"
            )


def _run(folder: Path, mol: Chem.Mol, request: dict, dry_run: bool) -> tuple[dict, dict | None]:
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [_python(), "-I", "-B", str(Path(__file__).with_name("psi_worker.py").resolve())]
    (folder / "request.json").write_text(json.dumps(request, indent=2, allow_nan=False) + "\n")
    job: dict = {
        "status": "planned",
        "engine": "Psi4",
        "phase": "gas",
        "method": request["method"],
        "task": request["task"],
        "command": cmd,
        "files": ["request.json"],
        "warnings": [],
    }
    threads = int(os.environ.get("DISOLIG_QM_THREADS", "1"))
    if threads < 1:
        raise ValueError("DISOLIG_QM_THREADS must be a positive integer")
    job["threads"] = threads
    if request["task"] == "scan":
        job.update(atom_indices=request["atom_indices"], points=len(request["targets_deg"]))
    if request["method"] == "hf/3-21g":
        job["warnings"].append("HF/3-21G is for software testing only.")
    if dry_run:
        return job, None
    log = folder / "worker.log"
    env = dict(
        os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    with log.open("w") as handle:
        process = subprocess.run(
            cmd,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    results = folder / "results.json"
    if process.returncode or not results.is_file():
        raise RuntimeError(f"Psi4 failed. Check DISOLIG_PSI4_PYTHON and {log}")
    data = json.loads(results.read_text())
    _check_results(mol, request, data)
    job.update(status="completed", version=data["version"], bohr_angstrom=data["bohr_angstrom"])
    if "dftd4" in data:
        job.update(dftd4=data["dftd4"], gcp=data["gcp"])
    job["files"].extend(["results.json", "worker.log", "psi4.out"])
    return job, data


def run_hessian(
    folder: Path, mol: Chem.Mol, level: str, *, dry_run: bool = False, dense_grid: bool = False
) -> tuple[dict, Curvature | None]:
    """Request an unconstrained optimization and unweighted second derivatives."""
    request = _request(mol, level, "hessian")
    request["derivatives"] = (
        "finite differences of gradients" if level == "r2scan-3c" else "analytic"
    )
    if level == "r2scan-3c":
        request["displacement_bohr"] = 0.003
        request["dft_grid"] = [175, 1454] if dense_grid else [99, 590]
    job, data = _run(folder, mol, request, dry_run)
    job["derivatives"] = request["derivatives"]
    if "dft_grid" in request:
        job["dft_grid"] = request["dft_grid"]
    if data is None:
        return job, None
    frame = data["frames"][0]
    curvature = checked_curvature(frame, data["bohr_angstrom"])
    optimized = check_geometry(mol, curvature.xyz)
    (folder / "opt.sdf").write_text(Chem.MolToMolBlock(optimized) + "$$$$\n")
    job["files"].append("opt.sdf")
    job.update(energy_hartree=frame["energy_hartree"], checks=curvature.checks)
    return job, curvature


def run_esp(
    folder: Path,
    mol: Chem.Mol,
    level: str,
    *,
    baseline: np.ndarray | None = None,
    dry_run: bool = False,
    count: int = 1,
    trials: int = 20,
    seed: int = 193,
    geometry_level: str | None = None,
) -> dict:
    poses, selection = select_poses(mol, count, trials, seed)
    if geometry_level and count > 1:
        # The first pose has already been optimized, possibly in the Hessian job.
        opt = _request(mol, geometry_level, "opt")
        opt["positions_angstrom"] = [p.GetConformer().GetPositions().tolist() for p in poses[1:]]
        extra_job, data = _run(folder.parent / "esp_opt", mol, opt, dry_run)
        selection["additional_optimization"] = extra_job
        if data is not None:
            for i, frame in enumerate(data["frames"], 1):
                pose = check_geometry(mol, np.asarray(frame["positions_angstrom"]))
                separation = min(
                    rdMolAlign.GetBestRMS(Chem.Mol(pose), other, maxMatches=10000)
                    for other in poses[:i]
                )
                if separation <= RMS_CUTOFF:
                    raise ValueError(
                        "ESP conformers converged to similar geometries. "
                        "Reduce --esp-conformers or try a different --seed."
                    )
                poses[i] = pose
                selection["additional"][i - 1]["optimized_rmsd_angstrom"] = separation
    grids, masks = zip(*(make_grid(pose) for pose in poses), strict=True)
    positions = np.asarray([p.GetConformer().GetPositions() for p in poses])
    request = _request(mol, level, "esp")
    request.update(positions_angstrom=positions.tolist(), selection=selection)
    if count == 1:
        request.update(grid_angstrom=grids[0].tolist(), held_out=masks[0].tolist())
    else:
        request.update(
            grids_angstrom=[g.tolist() for g in grids], held_out=[m.tolist() for m in masks]
        )
    job, data = _run(folder, mol, request, dry_run)
    job.update(geometry=selection, points=sum(map(len, grids)), conformer_count=count)
    if count > 1:
        with Chem.SDWriter(str(folder / "conformers.sdf")) as writer:
            for pose in poses:
                writer.write(pose)
        job["files"].append("conformers.sdf")
    if data is None:
        return job
    if count == 1:
        job["energy_hartree"] = data["frames"][0]["energy_hartree"]
        potentials = [np.asarray(data.get("esp_hartree_per_e"))]
    else:
        job["energies_hartree"] = [f["energy_hartree"] for f in data["frames"]]
        potentials = [np.asarray(f.get("esp_hartree_per_e")) for f in data["frames"]]
    fitted = fit_ensemble(
        folder,
        mol,
        positions,
        list(grids),
        potentials,
        list(masks),
        baseline,
        bohr_angstrom=data["bohr_angstrom"],
    )
    metrics = fitted["metrics"]
    improved = (
        baseline is None
        or metrics["held_rmse_hartree_per_e"] < metrics["baseline_held_rmse_hartree_per_e"]
    )
    fitted["status"] = "review_required" if improved else "rejected"
    job["charge_fit"] = fitted
    job["warnings"].extend(fitted["warnings"])
    job["files"].extend([*fitted["files"], "fit.json"])
    (folder / "fit.json").write_text(json.dumps(job, indent=2, allow_nan=False) + "\n")
    return job


def _scan(mol: Chem.Mol, indices: tuple[int, ...], targets: np.ndarray, frames: list[dict]) -> Scan:
    positions = np.asarray([f["positions_angstrom"] for f in frames])
    energies = np.asarray([f["energy_hartree"] for f in frames])
    conf = Chem.Conformer(mol.GetConformer())
    angles = []
    for xyz in positions:
        for i, point in enumerate(xyz):
            conf.SetAtomPosition(i, point)
        angles.append(rdMolTransforms.GetDihedralDeg(conf, *indices))
    measured = np.asarray(angles)
    delta = (measured - targets + 180) % 360 - 180
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 0.5:
        raise ValueError("Psi4 scan does not match the requested grid within 0.5 degrees")
    return Scan(indices, measured, energies, positions)


def run_psi4(
    folder: Path,
    mol: Chem.Mol,
    level: str,
    *,
    indices: tuple[int, ...] | None = None,
    steps: int = 24,
    dry_run: bool = False,
) -> tuple[dict, Scan | None]:
    request = _request(mol, level, "scan" if indices else "opt")
    if indices:
        targets = np.linspace(-180, 180, steps, endpoint=False)
        i, j, k, l_atom = indices
        positions = []
        for angle in targets:
            # Rotate an independent copy so the ESP and MM input keep their original pose.
            copy = Chem.Mol(mol)
            conf = copy.GetConformer()
            rdMolTransforms.SetDihedralDeg(conf, i, j, k, l_atom, float(angle))
            positions.append(conf.GetPositions().tolist())
        request.update(
            positions_angstrom=positions,
            targets_deg=targets.tolist(),
            atom_indices=[i + 1 for i in indices],
        )
    job, data = _run(folder, mol, request, dry_run)
    if data is None:
        return job, None
    frames = data["frames"]
    if indices:
        scan = _scan(mol, indices, targets, frames)
        with (folder / "scan.xyz").open("w") as handle:
            for angle, xyz, energy in zip(scan.angles, scan.positions, scan.energies, strict=True):
                handle.write(
                    f"{mol.GetNumAtoms()}\nangle_deg {angle:.8f} energy_hartree {energy:.14f}\n"
                )
                for element, (x, y, z) in zip(request["elements"], xyz, strict=True):
                    handle.write(f"{element} {x:.10f} {y:.10f} {z:.10f}\n")
        job["files"].append("scan.xyz")
        return job, scan
    optimized = check_geometry(mol, np.asarray(frames[0]["positions_angstrom"]))
    (folder / "opt.sdf").write_text(Chem.MolToMolBlock(optimized) + "$$$$\n")
    job["energy_hartree"] = frames[0]["energy_hartree"]
    job["files"].append("opt.sdf")
    return job, None


def single_points(
    folder: Path,
    mol: Chem.Mol,
    scan: Scan | None,
    *,
    geometry_method: str,
    steps: int,
    indices: tuple[int, ...],
    dry_run: bool = False,
) -> tuple[dict, Scan | None]:
    """Replace only the scan's energy column with matching fixed-geometry single points."""
    import csv

    spec = {
        "method": SINGLE_POINT,
        "task": "single_points",
        "geometry_method": geometry_method,
        "points": steps,
        "atom_indices": [i + 1 for i in indices],
    }
    if dry_run:
        folder.mkdir(parents=True)
        plan = {
            **spec,
            "status": "planned",
            "engine": "Psi4",
            "geometry_source": "relaxed scan frames, available after optimization",
        }
        (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        return plan, None
    if scan is None or len(scan.energies) != steps or scan.indices != indices:
        raise ValueError("A complete matching relaxed scan is required for single points")
    request = _request(mol, SINGLE_POINT, "single_points")
    request.update(
        spec, positions_angstrom=scan.positions.tolist(), angles_deg=scan.angles.tolist()
    )
    job, data = _run(folder, mol, request, False)
    if data is None:
        raise ValueError("Missing torsion single points")
    energies = np.asarray([f["energy_hartree"] for f in data["frames"]])
    job.update(spec)
    job["files"].append("energies.csv")
    with (folder / "energies.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["angle_deg", "relaxed_hartree", "single_point_hartree", "vv10_hartree"])
        for angle, base, e, f in zip(
            scan.angles, scan.energies, energies, data["frames"], strict=True
        ):
            writer.writerow([angle, base, e, f["vv10_hartree"]])
    return job, Scan(scan.indices, scan.angles, energies, scan.positions)
