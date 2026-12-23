"""Command-line orchestration. Every invocation owns one new output folder."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import openmm as mm
from rdkit import Chem, rdBase

from . import __version__, profiles, water
from .amber import run_amber
from .bonded import fit_bonded
from .charge_system import export_charged_system, get_charges
from .charmm import cgenff_binary, run_charmm
from .ffparam import build_psf, export_system
from .geometry import check_geometry, prepare, read_input, write_structure
from .gromacs import export_ligand
from .mechanics import load_amber, smoke_test
from .mol2 import map_source
from .openff import run_openff
from .psi_backend import ESP_LEVELS, run_esp, run_hessian, run_psi4
from .psi_backend import LEVELS as PSI_LEVELS
from .qm import LEVELS as ORCA_LEVELS
from .qm import _read_frames, paired_quartets, run_orca, torsion_indices
from .refinement import refine, select_torsions


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="disolig",
        allow_abbrev=False,
        description=(
            "DisoLig prepares one ligand for molecular dynamics. By default, fit charges "
            "to water contacts, bonds and angles "
            "to a QM Hessian, and torsions to relaxed scans."
        ),
        epilog="For force field comparisons run disolig benchmark --help.",
    )
    p.add_argument("--version", action="version", version=f"DisoLig {__version__}")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", help="quoted isomeric SMILES of one organic molecule")
    source.add_argument("--sdf", type=Path, help="single molecule SDF")
    source.add_argument("--mol2", type=Path, help="one Tripos MOL2 with explicit hydrogens")
    state = p.add_mutually_exclusive_group()
    state.add_argument(
        "--ph",
        type=float,
        default=7.4,
        help="predict the most probable state with pKasso and rebuild 3D (default pH %(default)s)",
    )
    state.add_argument(
        "--as-is",
        action="store_true",
        help="skip pKasso, retain input protonation and start from supplied 3D coordinates",
    )
    p.add_argument("--expected-charge", type=int, help="stop if selected formal charge differs")
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument(
        "--conformers", type=int, default=20, help="maximum trial conformers (default %(default)s)"
    )
    p.add_argument(
        "--seed", type=int, default=193, help="RDKit embedding seed (default %(default)s)"
    )
    profiles.options(p)
    p.add_argument(
        "--gmx",
        help="GROMACS executable for the isolated GAFF2 or OpenFF ligand. Uses gmx if available",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="prepare ligand and write inputs, skip external MM and QM calculations",
    )
    charmm = p.add_argument_group("Additive CHARMM")
    charmm.add_argument("--cgenff-stream", type=Path, help="import an assignment matching LIG.mol2")
    charmm.add_argument(
        "--psf", type=Path, help="reuse a matching single LIG PSF instead of generating one"
    )
    charmm.add_argument(
        "--toppar", type=Path, help="build a CHARMM system with this base parameter directory"
    )
    charmm.add_argument(
        "--charmm-engine",
        choices=["ffparam", "openmm"],
        help="engine for --toppar (defaults to openmm)",
    )
    charmm.add_argument(
        "--bonded-scope",
        choices=["penalized", "full"],
        help=(
            "fit CGenFF bonds and angles with positive penalties (default), or regularize "
            "all eligible bonds and angles toward CGenFF (full). Requires Hessian fitting. "
            "Automatic torsions still use penalties"
        ),
    )
    qm = p.add_argument_group("Local quantum chemistry and fitting")
    qm.add_argument(
        "--qm-engine",
        choices=["psi4", "orca"],
        default="psi4",
        help="geometry engine (default %(default)s)",
    )
    qm.add_argument(
        "--fit-charges",
        action="store_true",
        help="fit Psi4 ESP charges with --ff none or gaff2. Implied by openff",
    )
    qm.add_argument(
        "--esp-conformers",
        type=int,
        default=1,
        help="distinct poses sharing one charge vector (default %(default)s). Values above one enable fitting",
    )
    qm.add_argument(
        "--fit-bonded",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="fit bonds and angles to the Psi4 gradient and Hessian (on by default for one force field at r²SCAN-3c)",
    )
    qm.add_argument(
        "--skip-optimization",
        action="store_true",
        help="use the prepared geometry before parameterization",
    )
    qm.add_argument(
        "--esp-level",
        choices=list(ESP_LEVELS),
        default=argparse.SUPPRESS,
        help="fit charges at this independent level (normally hf-6-31g-star)",
    )
    qm.add_argument(
        "--torsion-level",
        choices=["wb97m-v-def2-tzvpp", "geometry"],
        default="wb97m-v-def2-tzvpp",
        help="use Psi4 single points (default %(default)s) or reuse relaxed scan energies",
    )
    job = qm.add_mutually_exclusive_group()
    job.add_argument(
        "--auto-torsions",
        action="store_true",
        help="scan eligible acyclic bonds by default. CGenFF uses positively penalized torsions",
    )
    job.add_argument("--no-torsions", action="store_true", help="omit torsion fitting")
    job.add_argument(
        "--qm-opt",
        action="store_true",
        help="optimize without torsion scans, including in structure-only mode",
    )
    job.add_argument(
        "--torsion",
        nargs=4,
        metavar=("I", "J", "K", "L"),
        type=int,
        help="scan and fit this quartet from atoms.csv (one-based)",
    )
    qm.add_argument(
        "--points",
        type=int,
        default=24,
        help="even scan grid size, at least 12 (default %(default)s)",
    )
    qm.add_argument(
        "--qm-level",
        choices=sorted(PSI_LEVELS.keys() | ORCA_LEVELS.keys()),
        default="r2scan-3c",
        help="geometry, relaxed scan and Hessian level (default %(default)s)",
    )
    water.options(p)
    return p


def _validate(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.as_is:
        args.ph = None
    if hasattr(args, "esp_level"):
        args.fit_charges = True
    else:
        args.esp_level = "hf-6-31g-star"
    profiles.resolve(p, args)
    if args.esp_conformers < 1:
        p.error("--esp-conformers must be positive")
    args.fit_charges = args.fit_charges or args.ff == "openff" or args.esp_conformers > 1
    psi = args.qm_engine == "psi4"
    gaff2_esp = args.ff == "gaff2" and args.fit_charges
    # Only a single MM baseline and an optimized r²SCAN-3c geometry support the full fit.
    default_fit = (
        args.ff in ("gaff2", "openff", "cgenff")
        and psi
        and args.qm_level == "r2scan-3c"
        and not (args.skip_optimization or args.qm_opt or gaff2_esp)
    )
    args.fit_bonded = getattr(args, "fit_bonded", default_fit)
    if args.ff == "cgenff" and args.fit_bonded:
        args.bonded_scope = args.bonded_scope or "penalized"
    elif args.bonded_scope is not None:
        p.error("--bonded-scope requires CGenFF with Hessian fitting enabled")
    water.validate(p, args, default_fit=default_fit)
    if args.skip_optimization and (args.qm_opt or args.fit_bonded):
        p.error("--skip-optimization conflicts with --qm-opt and --fit-bonded")
    if args.fit_bonded:
        if args.qm_engine != "psi4" or args.ff not in ("openff", "gaff2", "cgenff"):
            p.error("--fit-bonded requires Psi4 and a single force field")
        if args.ff == "cgenff" and not args.toppar and not args.dry_run:
            p.error("CGenFF Hessian fitting needs --toppar")
        if args.qm_opt:
            p.error("--fit-bonded already optimizes the QM geometry. Omit --qm-opt")
        if gaff2_esp:
            p.error(
                "Use --ff openff to fit charges and bonded terms together. GAFF2 uses AM1-BCC for its bonded fit"
            )
    if args.fit_charges and (
        args.qm_engine != "psi4" or args.ff not in ("none", "gaff2", "openff")
    ):
        p.error("ESP fitting requires Psi4 and --ff openff, gaff2 or none")
    if gaff2_esp and (args.torsion or args.auto_torsions):
        p.error(
            "Use --no-torsions for an independent GAFF2 ESP candidate or --ff openff to combine fits"
        )
    if (
        args.ff == "cgenff"
        and not args.dry_run
        and not args.toppar
        and (args.torsion or args.auto_torsions)
    ):
        p.error("CGenFF torsion fitting requires --toppar")
    if (
        not args.no_torsions
        and not args.torsion
        and not args.qm_opt
        and args.ff != "none"
        and (args.ff != "cgenff" or args.toppar or args.dry_run)
        and not gaff2_esp
    ):
        args.auto_torsions = True
    if args.qm_level not in (PSI_LEVELS if psi else ORCA_LEVELS):
        p.error(f"Unsupported --qm-level {args.qm_level} with --qm-engine {args.qm_engine}")
    if args.ph is not None and not 0 <= args.ph <= 14:
        p.error("This workflow requires a finite pH from 0 to 14")
    if args.conformers < 1 or not 0 <= args.seed < 2**31:
        p.error("Choose a positive number of conformers and a nonnegative 32-bit signed seed")
    if args.points < 12 or args.points % 2:
        p.error("Use an even number of points, at least 12")
    if (args.psf or args.charmm_engine) and not args.toppar:
        p.error("--psf or --charmm-engine requires --toppar")
    if args.toppar and not args.charmm_engine:
        args.charmm_engine = "openmm"
    if (args.cgenff_stream or args.toppar) and args.ff not in ("cgenff", "both"):
        p.error("CGenFF options require --ff cgenff or --ff both")
    if args.gmx and args.ff not in ("gaff2", "openff"):
        p.error("--gmx requires a single GAFF2 or OpenFF ligand")
    if not args.dry_run and args.ff in ("gaff2", "openff"):
        gmx = shutil.which(args.gmx or "gmx")
        if args.gmx and not gmx:
            p.error(f"GROMACS executable unavailable: {args.gmx}")
        args.gmx = str(Path(gmx).absolute()) if gmx else None
    if (
        not args.dry_run
        and args.ff == "cgenff"
        and (args.ff_family or args.water_model or args.fit_bonded)
    ):
        if args.cgenff_stream:
            if not args.cgenff_stream.is_file():
                p.error("The requested CGenFF stream is missing")
        elif not cgenff_binary():
            p.error(
                "Provide a matching --cgenff-stream or a local CGenFF executable. Use --dry-run to create LIG.mol2"
            )


def _amber_environment() -> dict:
    # Conda can keep AmberTools isolated from RDKit and PyTorch.
    home = os.environ.get("AMBERHOME")
    if not home and not shutil.which("antechamber"):
        sibling = Path(sys.base_prefix).parent / "AmberTools23"
        if (sibling / "bin" / "antechamber").is_file():
            home = str(sibling)
    if home:
        os.environ["AMBERHOME"] = str(Path(home).resolve())
        os.environ["PATH"] = str(Path(home).resolve() / "bin") + os.pathsep + os.environ["PATH"]
    executables = {name: shutil.which(name) for name in ("antechamber", "parmchk2", "tleap", "sqm")}
    evidence: dict = {"executables": executables}
    if home:
        for item in (Path(home) / "conda-meta").glob("ambertools-*.json"):
            evidence["ambertools_version"] = json.loads(item.read_text())["version"]
        for filename in ("dat/leap/parm/gaff2.dat", "dat/leap/cmd/leaprc.gaff2"):
            file = Path(home) / filename
            if file.is_file():
                evidence[filename] = _sha(file)
    return evidence


def _sha(file: Path) -> str:
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _run(args: argparse.Namespace, report: dict) -> Chem.Mol:
    folder = args.out
    profiles.describe(args, report)
    original = read_input(args.smiles, args.sdf, args.mol2)
    if args.mol2:
        report["mol2_sha256"] = _sha(args.mol2)
    if args.sdf:
        report["sdf_sha256"] = _sha(args.sdf)
    mol, info = prepare(
        folder,
        original,
        ph=args.ph,
        expected=args.expected_charge,
        count=args.conformers,
        seed=args.seed,
    )
    report["ligand"] = info
    charge = info["charge"]
    print(f"{info['state']['smiles']}   {info['formula']}   charge {charge:+d}", flush=True)
    if args.mol2:
        map_source(folder / "input_atoms.csv", original, mol, rebuilt=args.ph is not None)
    quartets = [torsion_indices(mol, args.torsion, allow_paired=True)] if args.torsion else []
    penalized = args.ff == "cgenff" and (args.auto_torsions or args.fit_bonded)
    if args.auto_torsions and not penalized:
        quartets, skipped = select_torsions(mol, allow_paired=True)
        report["torsion_selection"] = {
            "included": [[a + 1 for a in q] for q in quartets],
            "skipped": skipped,
        }
    if (args.auto_torsions and not penalized) or args.torsion:
        count = len(quartets) * args.points
        singles = 0 if args.torsion_level == "geometry" else count
        print(
            f"Torsions selected: {len(quartets)}. Constrained optimizations: {count}. "
            f"Additional single points: {singles}.",
            flush=True,
        )
    dry = args.dry_run
    if args.ff in ("gaff2", "both"):
        report["ambertools"] = _amber_environment()
        if not dry and (args.ff_family or args.water_model):
            missing = [k for k, v in report["ambertools"]["executables"].items() if not v]
            if missing:
                raise ValueError(
                    f"Missing AmberTools programs {', '.join(missing)}. Check AMBERHOME or PATH"
                )
    fit_water = water.prepare_fit(args, mol, report)
    selected_terms = None
    systems: dict[str, mm.System] = {}
    target = None
    xyz = None
    if args.fit_bonded:
        if args.bonded_scope:
            print(f"CGenFF bond and angle scope {args.bonded_scope}", flush=True)
            if dry:
                report["bonded"] = {"status": "planned", "scope": args.bonded_scope}
        print("Planning Hessian" if dry else "Optimizing and computing Psi4 Hessian", flush=True)
        report["hessian"], target = run_hessian(
            folder / "psi4" / "hessian", mol, args.qm_level, dry_run=dry, dense_grid=True
        )
        if target is not None:
            xyz = target.xyz
    elif not args.skip_optimization and (args.ff != "none" or args.fit_charges or args.qm_opt):
        print(f"{'Planning' if dry else 'Running'} {args.qm_level} optimization", flush=True)
        if args.qm_engine == "psi4":
            opt = folder / "psi4" / "opt"
            job, _ = run_psi4(opt, mol, args.qm_level, dry_run=dry)
            if not dry:
                xyz = np.asarray(
                    json.loads((opt / "results.json").read_text())["frames"][0][
                        "positions_angstrom"
                    ]
                )
        else:
            opt = folder / "orca"
            opt.mkdir()
            job, _ = run_orca(opt, mol, args.qm_level, dry_run=dry)
            if not dry:
                xyz = _read_frames(opt / "opt.xyz", mol, 1, False)[0][0]
        report["optimization"] = job
        if not quartets:
            report[args.qm_engine] = job
    if xyz is not None:
        (folder / "ligand.sdf").rename(folder / "initial.sdf")
        mol = check_geometry(mol, xyz)
        write_structure(folder, mol)
        info["geometry"] = {
            "method": args.qm_level,
            "engine": args.qm_engine,
            "initial": info["geometry"],
        }
    elif dry and ("optimization" in report or "hessian" in report):
        report.setdefault("warnings", []).append(
            "Planned downstream inputs use initial coordinates until QM optimization runs."
        )
    if args.ff in ("gaff2", "both"):
        amber = folder / "gaff2"
        amber.mkdir()
        report["gaff2"] = run_amber(amber, mol, charge, dry_run=dry)
        if not dry:
            system, coords = load_amber(amber)
            report["gaff2"]["smoke_test"] = smoke_test(mol, system, coords)
            systems["gaff2"] = system
    if args.ff in ("cgenff", "both"):
        charmm = folder / "cgenff"
        charmm.mkdir()
        report["cgenff"] = run_charmm(charmm, mol, charge, dry_run=dry, stream=args.cgenff_stream)
        if penalized:
            from .penalties import penalty_evidence, select_penalized

            stream = args.cgenff_stream if dry else charmm / "LIG.str"
            if stream:
                names = report["cgenff"]["atom_names"]
                evidence = penalty_evidence(mol, stream, names)
                report["cgenff"]["penalty_evidence"] = evidence
                if args.bonded_scope == "penalized":
                    selected_terms = {
                        tuple(i - 1 for i in match)
                        for row in evidence
                        if row["kind"] in ("bond", "angle")
                        and (row["score"] or 0) > 0
                        and "X" not in row["types"]
                        for match in row["matches"]
                    }
                if args.auto_torsions:
                    quartets, skipped = select_penalized(mol, stream, names, allow_paired=True)
                    report["torsion_selection"] = {
                        "source": "explicit positive CGenFF penalties",
                        "included": [[i + 1 for i in q] for q in quartets],
                        "skipped": skipped,
                    }
                    if any((row["score"] or 0) > 0 for row in skipped):
                        report["cgenff"]["warnings"].append(
                            "Some penalized torsions were excluded. Review torsion_selection."
                        )
            else:
                report["cgenff"]["warnings"].append(
                    "Penalty selection is pending a matching CGenFF stream."
                )
        if args.toppar and not dry:
            psf = args.psf or build_psf(charmm, charmm / "LIG.str", args.toppar)
            if not args.psf:
                report["cgenff"]["files"].append("LIG.psf")
            report["charmm_system"] = export_system(
                charmm, charmm / "LIG.str", psf, args.toppar, engine=args.charmm_engine
            )
            system = mm.XmlSerializer.deserialize((charmm / "system.xml").read_text())
            report["charmm_system"]["smoke_test"] = smoke_test(
                mol, system, mol.GetConformer().GetPositions()
            )
            systems["cgenff"] = system
        elif not args.toppar:
            report["cgenff"]["warnings"].append(
                "Supply --toppar to build a CHARMM system for MM checks and fitting."
            )
    if quartets:
        selection = report.setdefault(
            "torsion_selection",
            {
                "source": "explicit quartet",
                "included": [[i + 1 for i in q] for q in quartets],
            },
        )
        selection["equivalent_quartets"] = [
            [[i + 1 for i in equivalent] for equivalent in paired_quartets(mol, q)]
            for q in quartets
        ]
    if args.fit_charges:
        action = "Planning" if dry else "Fitting"
        print(f"{action} Psi4 ESP charges at {ESP_LEVELS[args.esp_level]}", flush=True)
        baseline = get_charges(systems["gaff2"]) if "gaff2" in systems else None
        esp = run_esp(
            folder / "psi4" / "esp",
            mol,
            args.esp_level,
            baseline=baseline,
            dry_run=dry,
            count=args.esp_conformers,
            trials=args.conformers,
            seed=args.seed,
            geometry_level=None if args.skip_optimization else args.qm_level,
        )
        report["esp"] = esp
        charges = None
        if not dry:
            fitted = esp["charge_fit"]
            charges = np.asarray(fitted["charges"])
            print(
                f"ESP {fitted['status']}. Held-out RMSE "
                f"{fitted['metrics']['held_rmse_hartree_per_e']:.6g} Hartree/e",
                flush=True,
            )
            if baseline is not None and fitted["status"] == "review_required":
                report["gaff2"]["charge_candidate"] = export_charged_system(
                    folder / "gaff2", mol, systems["gaff2"], charges
                )
        if args.ff == "openff":
            sage = folder / "openff"
            sage.mkdir()
            report["openff"] = run_openff(sage, mol, charges, dry_run=dry)
            if not dry:
                system = mm.XmlSerializer.deserialize((sage / "system.xml").read_text())
                report["openff"]["smoke_test"] = smoke_test(
                    mol, system, mol.GetConformer().GetPositions()
                )
                systems["openff"] = system
    if fit_water:
        water.refine_water(args, mol, systems, report)
    if target is not None and selected_terms == set():
        report["bonded"] = {
            "status": "skipped",
            "scope": args.bonded_scope,
            "warnings": ["No explicitly penalized CGenFF bond or angle matched."],
        }
    elif target is not None:
        path = folder / args.ff / "bonded"
        bonded = fit_bonded(
            path,
            mol,
            systems[args.ff],
            target.xyz,
            target.hessian,
            target.gradient,
            selected_terms=selected_terms,
            full=args.bonded_scope == "full",
        )
        report["bonded"] = bonded
        print(f"Bond and angle fit {bonded['status']}", flush=True)
        if quartets:
            if bonded["status"] != "review_required":
                raise ValueError("No acceptable bonded candidate for the requested torsion fit")
            systems[args.ff] = mm.XmlSerializer.deserialize((path / "candidate.xml").read_text())
            report[args.ff]["torsion_baseline"] = "bonded/candidate.xml"
    if quartets:
        refine(args, mol, systems, report, quartets)
    if not dry and args.ff in ("gaff2", "openff", "cgenff"):
        export_ligand(folder, mol, args.ff, report, gmx=args.gmx)
        report["validation_status"] = "review_required"
    report["status"] = "planned" if dry else "completed"
    return mol


def _print_fit(label: str, fit: dict) -> None:
    scores = fit["held_out"]
    print(
        f"{label} torsion {fit['status']}. Held-out RMSE "
        f"{scores['baseline_rmse_kcal_mol']:.3f} → {scores['candidate_rmse_kcal_mol']:.3f} kcal/mol"
    )


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["benchmark"]:
        from .benchmark import main as benchmark_main

        return benchmark_main(argv[1:])
    p = parser()
    args = p.parse_args(argv)
    _validate(p, args)
    folder = args.out.resolve()
    args.out = folder
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f"Choose a new writable directory. {error}", file=sys.stderr)
        return 1
    report: dict = {
        "software": {"name": "DisoLig", "version": __version__},
        "status": "failed",
        "options": vars(args),
        "python": platform.python_version(),
        "rdkit": rdBase.rdkitVersion,
        "openmm": mm.__version__,
        "source_sha256": {f.name: _sha(f) for f in Path(__file__).parent.glob("*.py")},
    }
    try:
        _run(args, report)
    except (ValueError, OSError, RuntimeError, KeyboardInterrupt, mm.OpenMMException) as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
        print(report["error"], file=sys.stderr)
    finally:
        report["sha256"] = {
            str(f.relative_to(folder)): _sha(f)
            for f in sorted(folder.rglob("*"))
            if f.is_file()
            and f.suffix
            in {
                ".sdf",
                ".itp",
                ".gro",
                ".top",
                ".tpr",
                ".pdb",
                ".mdp",
                ".csv",
                ".png",
                ".mol2",
                ".xyz",
                ".str",
                ".prmtop",
                ".psf",
                ".inpcrd",
                ".frcmod",
                ".inp",
                ".allxyz",
                ".dat",
                ".xml",
                ".json",
            }
        }
        (folder / "manifest.json").write_text(
            json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
        )
    if report["status"] == "completed" and "parameters" in report:
        print(f"Ligand parameters in {report['parameters']} ({report['validation_status']})")
    for section in [report, report.get("ligand", {}).get("state", {}), *report.values()]:
        if isinstance(section, dict):
            for warning in section.get("warnings", []):
                print(f"  {warning}")
            if "fit" in section:
                _print_fit(section["force_field"], section["fit"])
    print(f"{report['status'].capitalize()} — {folder / 'manifest.json'}")
    return int(report["status"] == "failed")
