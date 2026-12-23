"""Use the same ligand–water quantum targets for separate fixed-charge models."""

import argparse
import csv
import json
from dataclasses import asdict

import numpy as np
import openmm as mm
from rdkit import Chem

from .charge_system import export_charged_system
from .charges import _groups
from .geometry import check_geometry
from .water_fit import fit_water
from .water_models import MODELS
from .water_targets import (
    candidate_sites,
    check_worker,
    make_request,
    run_worker,
    validated_targets,
)


def options(parser: argparse.ArgumentParser) -> None:
    p = parser.add_argument_group("Water interaction charge fitting")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--no-water-fit",
        action="store_true",
        help="skip water fitting and retain the starting charges",
    )
    choice.add_argument(
        "--water-model",
        choices=list(MODELS),
        type=str.lower,
        action="append",
        default=[],
        help="override the profile water or default TIP3P (CHARMM TIP3P for CGenFF). Repeat for separate fits, first used downstream",
    )
    p.add_argument(
        "--water-site",
        action="append",
        default=[],
        help="select ligand role and prepared atom index, e.g. acceptor:2 or donor:2:6. Repeatable",
    )
    p.add_argument(
        "--water-starts",
        type=int,
        default=1,
        help="maximum initial rotations per contact, 1–6 (default %(default)s)",
    )


def validate(p: argparse.ArgumentParser, args: argparse.Namespace, *, default_fit: bool) -> None:
    custom_sites = bool(args.water_site) or args.water_starts != 1
    args.implicit_water = default_fit and not (
        args.no_water_fit or args.water_model or custom_sites
    )
    if default_fit and not args.no_water_fit and not args.water_model:
        args.water_model = [
            args.profile_water or ("charmm-tip3p" if args.ff == "cgenff" else "tip3p")
        ]
    if not args.water_model:
        if custom_sites:
            p.error("--water-site and --water-starts require water fitting")
        return
    if args.qm_level != "r2scan-3c" or args.qm_engine != "psi4" or args.skip_optimization:
        p.error("Water target generation requires Psi4 r²SCAN-3c optimization")
    if args.ff not in ("openff", "gaff2", "cgenff"):
        p.error("Select one baseline for the water fit with --ff openff, gaff2 or cgenff")
    if len(set(args.water_model)) != len(args.water_model) or not 1 <= args.water_starts <= 6:
        p.error("Select distinct water models and 1 to 6 starting rotations")
    if args.ff == "cgenff" and not args.dry_run and (not args.toppar or not args.toppar.is_dir()):
        p.error("CGenFF water fitting requires a --toppar directory for ligand parameters")
    if args.ff != "openff" and (args.fit_charges or args.esp_conformers > 1):
        p.error(
            "Use native GAFF2 or CGenFF priors for water fitting. Combined ESP priors require --ff openff"
        )


def prepare_fit(args: argparse.Namespace, mol: Chem.Mol, report: dict) -> bool:
    """Preflight before running QM, keeping nonpolar ligands eligible for other fits."""
    if not args.water_model:
        return False
    if not candidate_sites(mol):
        if not args.implicit_water:
            raise ValueError(
                "No eligible ligand hydrogen-bond donor or acceptor sites for water fitting"
            )
        report["water"] = {
            "selected": args.water_model[0],
            "status": "skipped",
            "warnings": [
                "No eligible hydrogen-bond donor or acceptor. Keeping the starting charges."
            ],
        }
        if "force_field_selection" in report:
            report["force_field_selection"]["fitted_water"] = None
        return False
    if not args.dry_run:
        check_worker()
    return True


def _targets(args: argparse.Namespace, mol: Chem.Mol, report: dict) -> list[dict]:
    poses = [mol]
    if args.esp_conformers > 1:
        esp = json.loads((args.out / "psi4/esp/request.json").read_text())
        poses = [check_geometry(mol, np.array(xyz)) for xyz in esp["positions_angstrom"]]
    request = make_request(poses, args.water_site, args.water_starts)
    root = args.out / "water"
    root.mkdir()
    qm = root / "qm"
    count = sum(len(f["sites"]) for f in request["frames"])
    report.update(
        method=request["method"],
        conformers=len(poses),
        targets=count,
        free_parameters=int(_groups(mol).max()),
        source="water/qm/request.json",
        phase="gas",
        definition="Frozen ligand and isolated optimized water. E(dimer) - E(ligand) - E(water).",
    )
    if report["free_parameters"] > 2 * count:
        report["warnings"].append(
            "There are more free charges than target values. The fitted vector depends on the baseline restraint."
        )
    for frame in request["frames"]:
        for excluded in frame["skipped"]:
            report["warnings"].append(f"Skipped {excluded['site']}. {excluded['reason']}")
    print(
        f"{'Planning' if args.dry_run else 'Optimizing'} {count} r²SCAN-3c water contacts for {len(args.water_model)} model(s)",
        flush=True,
    )
    if args.dry_run:
        qm.mkdir()
        (qm / "request.json").write_text(json.dumps(request, indent=2, allow_nan=False) + "\n")
        return []
    data = run_worker(qm, request)
    targets = validated_targets(request, data)
    report["psi4_version"] = data["version"]
    (root / "targets.json").write_text(json.dumps(targets, indent=2, allow_nan=False) + "\n")
    with (root / "contacts.xyz").open("w") as file:
        for target in targets:
            elements = request["elements"] + ["O", "H", "H"]
            file.write(
                f"{len(elements)}\n{target['id']} interaction_kcal_mol {target['energy_kcal_mol']:.9f}\n"
            )
            for symbol, (x, y, z) in zip(
                elements, target["ligand_xyz_A"] + target["water_xyz_A"], strict=True
            ):
                file.write(f"{symbol} {x:.10f} {y:.10f} {z:.10f}\n")
    return targets


def refine_water(
    args: argparse.Namespace, mol: Chem.Mol, systems: dict[str, mm.System], report: dict
) -> None:
    primary = args.water_model[0]
    record: dict = {
        "selected": primary,
        "warnings": [],
        "status": "planned" if args.dry_run else "failed",
        "models": {},
        "probe_parameters": {name: asdict(MODELS[name]) for name in args.water_model},
    }
    report["water"] = record
    if args.ff == "cgenff" and "charmm-tip3p" in args.water_model:
        from .charmm_charges import check_water_nbfix

        stream = args.cgenff_stream if args.dry_run else args.out / "cgenff/LIG.str"
        if args.toppar and stream:
            record["charmm_water_pairs"] = check_water_nbfix(args.toppar, stream)
    targets = _targets(args, mol, record)
    if args.dry_run:
        return
    baseline = systems[args.ff]
    root = args.out / "water"
    summaries = []
    for name in args.water_model:
        folder = root / name
        fit, charges = fit_water(folder, mol, baseline, targets, name)
        record["models"][name] = fit
        if fit["status"] == "review_required":
            if args.ff == "cgenff":
                from .charmm_charges import export_charmm_charges

                exported = export_charmm_charges(
                    folder,
                    mol,
                    baseline,
                    charges,
                    args.out / "cgenff/LIG.str",
                    report["cgenff"]["atom_names"],
                )
            else:
                exported = export_charged_system(folder, mol, baseline, charges)
            fit["export"] = exported
            record["warnings"].extend(exported.get("warnings", []))
        else:
            record["warnings"].append(f"{name} water fit rejected. See water/{name}/fit.json")
        record["warnings"].extend(fit["warnings"])
        summaries.append({"model": name, "status": fit["status"], **fit["metrics"]})
        print(f"{name} water charges {fit['status']}", flush=True)
    with (root / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in summaries for k in row))
        )
        writer.writeheader()
        writer.writerows(summaries)
    record["warnings"] = list(dict.fromkeys(record["warnings"]))
    if record["models"][primary]["status"] != "review_required":
        raise ValueError(f"Selected {primary} water fit rejected. No downstream substitution")
    rel = f"water/{primary}/charge_candidate.xml"
    systems[args.ff] = mm.XmlSerializer.deserialize((args.out / rel).read_text())
    record.update(status="review_required", parameters=rel)
    report[args.ff]["water_model"] = primary
    report[args.ff]["force_field"] += f" refined against {primary} water"
