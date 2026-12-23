"""Reproducible gas-phase evaluation of the DisoLig fitting stages and two baselines."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import openmm as mm
from rdkit import Chem

from . import __version__
from .amber import run_amber
from .benchmark_data import LEVEL, PANEL, SEED, _test_geometries, generate_case, hashes
from .bonded import fit_bonded
from .cgenff_reference import build_reference
from .cli import _amber_environment
from .curvature import checked_curvature
from .ensemble import fit_ensemble
from .geometry import check_geometry, read_input
from .mechanics import load_amber, smoke_test
from .openff import run_openff
from .psi_backend import LEVELS, _check_results
from .scoring import METRICS, aggregate, score


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _references(source: Path, residue: str) -> tuple[Chem.Mol, dict]:
    manifest = _read(source / "manifest.json")
    if manifest["residue"] != residue or hashes(source) != manifest["sha256"]:
        raise ValueError(f"{residue} QM dataset has changed or is incomplete")
    ligand = read_input(None, source / "ligand.sdf")
    smiles, quartet = PANEL[residue]
    if Chem.MolToSmiles(Chem.RemoveHs(ligand)) != Chem.MolToSmiles(Chem.MolFromSmiles(smiles)):
        raise ValueError("Unexpected molecule in benchmark")
    inputs: dict = {}
    for folder, task in (("esp", "esp"), ("hessian", "hessian"), ("evaluation", "evaluate")):
        request = _read(source / folder / "request.json")
        data = _read(source / folder / "results.json")
        if (
            request["task"] != task
            or request["method"] != LEVELS[LEVEL]
            or request["elements"] != [atom.GetSymbol() for atom in ligand.GetAtoms()]
            or request["charge"] != 0
            or request["multiplicity"] != 1
        ):
            raise ValueError(f"Wrong chemistry in {folder} reference")
        _check_results(ligand, request, data)
        inputs[folder] = (request, data)
    poses = np.asarray(inputs["esp"][0]["positions_angstrom"])
    if len(poses) != 3 or not np.allclose(
        poses[0], ligand.GetConformer().GetPositions(), rtol=0, atol=1e-4
    ):
        raise ValueError("Mismatched three-conformer reference")
    mol = check_geometry(ligand, poses[0])
    opt, hess = inputs["hessian"]
    if not np.allclose(opt["positions_angstrom"][0], poses[0], atol=1e-8, rtol=0):
        raise ValueError("Unexpected geometry for the Hessian optimization")
    frame = hess["frames"][0]
    target = checked_curvature(frame, hess["bohr_angstrom"])
    test, result = inputs["evaluation"]
    expected, labels = _test_geometries(mol, target.xyz, quartet, SEED + list(PANEL).index(residue))
    if (
        test["labels"] != labels
        or len(result["frames"]) != len(labels)
        or not np.allclose(test["positions_angstrom"], expected, atol=1e-7, rtol=0)
    ):
        raise ValueError("Incorrect benchmark test geometry or split")
    inputs["target"] = target
    return mol, inputs


def _system(path: Path) -> mm.System:
    return mm.XmlSerializer.deserialize(path.read_text())


def evaluate_case(
    source: Path, folder: Path, residue: str, toppar: Path
) -> tuple[dict, list[dict], list[dict]]:
    mol, inputs = _references(source, residue)
    folder.mkdir()
    provenance: dict = {
        "qm_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
    }
    models = {}
    amber = folder / "gaff2"
    amber.mkdir()
    provenance["gaff2"] = run_amber(amber, mol, 0)
    models["GAFF2"] = load_amber(amber)[0]
    charmm = folder / "cgenff"
    provenance["cgenff"] = build_reference(charmm, mol, toppar, residue)
    models["CGenFF"] = _system(charmm / "system.xml")
    req, data = inputs["esp"]
    for name, count in (("single", 1), ("multi", 3)):
        path = folder / name
        path.mkdir()
        fit = fit_ensemble(
            path,
            mol,
            np.asarray(req["positions_angstrom"][:count]),
            [np.asarray(grid) for grid in req["grids_angstrom"][:count]],
            [np.asarray(f["esp_hartree_per_e"]) for f in data["frames"][:count]],
            [np.asarray(mask) for mask in req["held_out"][:count]],
            bohr_angstrom=data["bohr_angstrom"],
        )
        provenance[name] = run_openff(path, mol, np.array(fit["charges"]))
        models[name] = _system(path / "system.xml")
    target = inputs["target"]
    fit = fit_bonded(
        folder / "bonded", mol, models["multi"], target.xyz, target.hessian, target.gradient
    )
    provenance["bonded"] = fit
    if fit["status"] != "review_required":
        raise ValueError(f"Bonded fit rejected for {residue}. See {folder / 'bonded/fit.json'}")
    models["DisoLig"] = _system(folder / "bonded/candidate.xml")
    scores: list[dict] = []
    frames: list[dict] = []
    provenance["smoke_tests"] = {}
    for model, system in models.items():
        provenance["smoke_tests"][model] = smoke_test(
            mol, system, mol.GetConformer().GetPositions()
        )
        metrics, raw = score(system, *inputs["evaluation"])
        scores.extend({"residue": residue, "model": model, **r} for r in metrics)
        frames.extend({"residue": residue, "model": model, **r} for r in raw)
    _write_csv(folder / "scores.csv", scores)
    _write_csv(folder / "frames.csv", frames)
    return provenance, scores, frames


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="disolig benchmark",
        description="Compare two charge fits, the bonded candidate, GAFF2 and native CGenFF against new Psi4 geometries.",
    )
    p.add_argument("--out", type=Path, required=True, help="new results directory")
    p.add_argument(
        "--toppar", type=Path, required=True, help="local CHARMM base files including CGenFF 5.0"
    )
    p.add_argument(
        "--references", type=Path, help="reuse a complete, hash-checked Psi4 reference panel"
    )
    args = p.parse_args(argv)
    root = args.out.resolve()
    source = args.references.resolve() if args.references else root / "qm"
    try:
        root.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Choose a new writable directory. {exc}", file=sys.stderr)
        return 1
    report: dict = {
        "software": {"name": "DisoLig", "version": __version__},
        "status": "failed",
        "qm_level": LEVELS[LEVEL],
        "source": str(source),
        "source_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
        },
        "cases": {},
        "warnings": [
            "Exploratory gas-phase benchmark. Molecules overlap training, geometries are new.",
            "Combined metrics weight molecules and subsets equally. Energy pairs are within each subset.",
            "Single and multi use Sage with one or three ESP conformers. DisoLig adds the bonded fit.",
        ],
    }
    try:
        report["ambertools"] = _amber_environment()
        if not all(report["ambertools"]["executables"].values()):
            raise ValueError("AmberTools is required for GAFF2. Check AMBERHOME or PATH")
        if not (args.toppar / "top_all36_cgenff.rtf").is_file():
            raise ValueError("Missing CGenFF topology in --toppar")
        results, records = [], []
        for name in PANEL:
            if not args.references:
                generate_case(source / name, name)
            print(f"{name} comparing all five models", flush=True)
            info, scores, frames = evaluate_case(source / name, root / name, name, args.toppar)
            report["cases"][name] = info
            results.extend(scores)
            records.extend(frames)
        summary = aggregate(results)
        _write_csv(root / "scores.csv", results)
        _write_csv(root / "frames.csv", records)
        _write_csv(root / "summary.csv", summary)
        for row in summary:
            if row["subset"] == "combined":
                print(row["model"], "  ".join(f"{key}={row[key]:.6g}" for key in METRICS))
        report.update(status="completed", summary=summary)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        mm.OpenMMException,
        KeyboardInterrupt,
    ) as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
        print(report["error"], file=sys.stderr)
    finally:
        report["sha256"] = hashes(root)
        (root / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status'].capitalize()} — {root / 'manifest.json'}")
    return int(report["status"] == "failed")
