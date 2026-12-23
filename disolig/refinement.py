"""Select eligible torsions and keep geometry and single-point levels separate."""

import argparse
from collections import Counter
from pathlib import Path

import openmm as mm
from rdkit import Chem

from .joint import fit_joint
from .mechanics import fit_torsion
from .plot_profile import plot_profile
from .psi_backend import run_psi4, single_points
from .qm import paired_quartets, run_orca, torsion_indices


def select_torsions(
    mol: Chem.Mol, *, allow_paired: bool = False
) -> tuple[list[tuple[int, ...]], list[dict]]:
    """Prefer heavy terminals. Avoid assigning to just one symmetry-related bond."""
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    bonds = [
        b
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.SINGLE
        and not b.IsInRing()
        and min(b.GetBeginAtom().GetDegree(), b.GetEndAtom().GetDegree()) > 1
    ]
    labels = [tuple(sorted((ranks[b.GetBeginAtomIdx()], ranks[b.GetEndAtomIdx()]))) for b in bonds]
    counts = Counter(labels)
    selected = []
    skipped = []

    def terminals(a: Chem.Atom, other: int) -> list[int]:
        return sorted(
            (n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() != other),
            key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() == 1, -ranks[i], i),
        )

    for bond, label in zip(bonds, labels, strict=True):
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        reason = "symmetry-related central bonds"
        quartet = None
        if counts[label] == 1:
            for i in terminals(bond.GetBeginAtom(), k):
                for last in terminals(bond.GetEndAtom(), j):
                    try:
                        quartet = torsion_indices(
                            mol, [i + 1, j + 1, k + 1, last + 1], allow_paired=allow_paired
                        )
                    except ValueError as error:
                        reason = str(error)
                        continue
                    break
                if quartet:
                    break
        if quartet:
            selected.append(quartet)
        else:
            skipped.append({"bond": [j + 1, k + 1], "reason": reason})
    return selected, skipped


def refine(
    args: argparse.Namespace,
    mol: Chem.Mol,
    systems: dict[str, mm.System],
    report: dict,
    quartets: list[tuple[int, ...]],
) -> None:
    scans = []
    jobs: list[dict] = []
    report["torsion_scans"] = jobs
    label = "Psi4" if args.qm_engine == "psi4" else "ORCA"
    for index, indices in enumerate(quartets, 1):
        root = args.out if len(quartets) == 1 else args.out / "torsions" / f"scan-{index:02}"
        print(f"{label} relaxed torsion {index}/{len(quartets)}", flush=True)
        if args.qm_engine == "psi4":
            job, scan = run_psi4(
                root / "psi4" / "scan",
                mol,
                args.qm_level,
                indices=indices,
                steps=args.points,
                dry_run=args.dry_run,
            )
        else:
            path = root / "orca"
            path.mkdir(parents=True, exist_ok=True)
            job, scan = run_orca(
                path, mol, args.qm_level, indices=indices, steps=args.points, dry_run=args.dry_run
            )
        job["root"] = str(root.relative_to(args.out))
        choices = paired_quartets(mol, indices)
        if len(choices) > 1:
            job["equivalent_quartets"] = [[a + 1 for a in q] for q in choices]
            job["periodicities"] = [2, 4]
        jobs.append(job)
        if len(quartets) == 1:
            report[args.qm_engine] = job
        energy_label = f"{label} {job['method']}"
        if args.torsion_level != "geometry":
            print("Psi4 ωB97M-V/def2-TZVPP single points", flush=True)
            sp, scan = single_points(
                root / "psi4" / "single_points",
                mol,
                scan,
                geometry_method=job["method"],
                steps=args.points,
                indices=indices,
                dry_run=args.dry_run,
            )
            job["single_points"] = sp
            energy_label = "Psi4 ωB97M-V/def2-TZVPP"
        job["fit_energy_source"] = energy_label
        if scan is not None:
            scans.append(scan)
    if not scans:
        return
    if not systems:
        report.setdefault("warnings", []).append("Only QM scans were requested or available.")
    for name, system in systems.items():
        fit_dir: Path = args.out / name / "fit"
        if len(scans) == 1 and "equivalent_quartets" not in jobs[0]:
            fit = fit_torsion(fit_dir, mol, system, scans[0])
            plot_profile(fit_dir, report[name]["force_field"], energy_label)
        else:
            fit = fit_joint(fit_dir, mol, system, scans, allow_paired=True)
        report[name]["fit"] = fit
        report[name]["fit_energy_source"] = energy_label
