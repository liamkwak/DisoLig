"""Run the local AmberTools GAFF2 / AM1-BCC workflow for one ligand."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from openmm import NonbondedForce, app, unit
from rdkit import Chem

_LEAP = """source leaprc.gaff2
loadamberparams ligand.frcmod
LIG = loadmol2 ligand.mol2
check LIG
saveamberparm LIG ligand.prmtop ligand.inpcrd
quit
"""


def _execute(workdir: Path, argv: list[str]) -> str:
    logfile = workdir / f"{argv[0]}.log"
    with logfile.open("w") as log:
        result = subprocess.run(
            argv,
            cwd=workdir,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    output = logfile.read_text(errors="replace")
    if result.returncode or re.search(
        r"\bfatal\b|\berror\s*:|\berrors\s*=\s*[1-9]", output, re.IGNORECASE
    ):
        raise RuntimeError(f"{argv[0]} failed (exit {result.returncode}). See {logfile}")
    return output


def _required(path: Path) -> str:
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"AmberTools failed to produce {path}")
    return path.read_text()


def _normalize_mol2(workdir: Path, n: int, charge: int) -> dict[str, float]:
    """Offset small rounding residuals equally, preserving charge equivalences.

    See OpenFF Toolkit Molecule._normalize_partial_charges. The upper bounds
    here are local acceptance criteria, not a guarantee of parameter quality.
    """
    path = workdir / "ligand.mol2"
    raw = _required(path)
    (workdir / "ligand.raw.mol2").write_text(raw)
    try:
        header, rest = raw.split("@<TRIPOS>ATOM", 1)
        block, footer = rest.split("@<TRIPOS>BOND", 1)
        rows = [line.split() for line in block.splitlines() if line.strip()]
        charges = [float(row[8]) for row in rows]
        ids = [int(row[0]) for row in rows]
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"Malformed MOL2 output in {path}") from exc
    if ids != list(range(1, n + 1)) or not all(map(math.isfinite, charges)):
        raise RuntimeError("Invalid atom indices or nonfinite AM1-BCC charges")
    total = math.fsum(charges)
    residual = charge - total
    if abs(residual) > min(0.005, 0.0005 * n) + 1e-12:
        raise RuntimeError(f"Raw AM1-BCC charge {total:.8f} e is inconsistent with {charge} e")
    offset = residual / n
    for row, q in zip(rows, charges, strict=True):
        row[8] = f"{q + offset:.10f}"
    atoms = "\n".join(" ".join(row) for row in rows)
    path.write_text(f"{header}@<TRIPOS>ATOM\n{atoms}\n@<TRIPOS>BOND{footer}")
    return {"raw_net_charge_e": total, "offset_per_atom_e": offset}


def _check_parameters(path: Path) -> int:
    text = _required(path)
    if re.search(r"\bATTN\b|needs revision", text, re.IGNORECASE):
        raise RuntimeError(
            f"Unresolved GAFF2 parameters in {path}. Review before building a topology."
        )
    headers = {"MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON"}
    lines = [line.strip() for line in text.splitlines()[1:] if line.strip()]
    if not headers.issubset(lines):
        raise RuntimeError(f"Incomplete parmchk2 output in {path}")
    return sum(line not in headers for line in lines)


def _validate_topology(workdir: Path, mol: Chem.Mol, charge: int) -> dict[str, Any]:
    """Check the OpenMM topology, coordinates and charges against the selected state."""
    n = mol.GetNumAtoms()
    mol2 = _required(workdir / "ligand.mol2")
    try:
        rows = mol2.split("@<TRIPOS>ATOM", 1)[1].split("@<TRIPOS>BOND", 1)[0]
        atoms = [row.split() for row in rows.splitlines() if row.strip()]
        mol2_charges = [float(row[8]) for row in atoms]
        prmtop = app.AmberPrmtopFile(str(workdir / "ligand.prmtop"))
        restart = app.AmberInpcrdFile(str(workdir / "ligand.inpcrd"))
        coords = restart.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        names = [a.name for a in prmtop.topology.atoms()]
        numbers = [a.element.atomic_number for a in prmtop.topology.atoms()]
        system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, constraints=None)
        (nonbonded,) = [force for force in system.getForces() if isinstance(force, NonbondedForce)]
        charges = [
            nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(nonbonded.getNumParticles())
        ]
    except Exception as exc:
        raise RuntimeError(f"Could not read AmberTools output in {workdir}: {exc}") from exc

    if (
        system.getNumParticles() != n
        or numbers != [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        or names != [row[1] for row in atoms]
        or len(set(names)) != n
    ):
        raise RuntimeError("Amber atom count, elements, or atom names disagree")
    # Antechamber rounds coordinates to 0.001 Å via its intermediate AC files.
    expected = mol.GetConformer().GetPositions()
    if coords.shape != expected.shape or not np.allclose(coords, expected, rtol=0, atol=0.001):
        raise RuntimeError("Amber coordinates or atom order disagree with the input conformer")
    expected_bonds = {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    }
    observed_bonds = {tuple(sorted((a.index, b.index))) for a, b in prmtop.topology.bonds()}
    if observed_bonds != expected_bonds or prmtop.topology.getNumBonds() != len(expected_bonds):
        raise RuntimeError("Amber connectivity disagrees with the input molecule")
    if (
        len(charges) != n
        or not np.isfinite(charges).all()
        or not np.allclose(charges, mol2_charges, atol=1e-6, rtol=0)
        or abs(math.fsum(charges) - charge) > 1e-4
    ):
        raise RuntimeError("Amber charges disagree with the MOL2 file or formal charge")
    return {
        "atom_names": names,
        "net_charge_e": math.fsum(charges),
        "bond_count": len(expected_bonds),
    }


def run_amber(
    workdir: Path, mol: Chem.Mol, charge: int, *, dry_run: bool = False
) -> dict[str, Any]:
    """Write a reproducible plan, optionally execute it and check the resulting files."""
    if any(workdir.iterdir()):
        raise ValueError(
            f"GAFF2 requires an empty directory to avoid stale intermediate files: {workdir}"
        )
    if charge != Chem.GetFormalCharge(mol):
        raise ValueError("AM1-BCC charge must match the selected molecular state")
    if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("GAFF2 requires one 3D conformer")
    ligand = Chem.Mol(mol)
    ligand.SetProp("_Name", "LIG")
    block = Chem.MolToMolBlock(ligand)
    if "V2000" not in block.splitlines()[3]:
        raise ValueError("Antechamber input must fit the MDL V2000 format")
    (workdir / "input.sdf").write_text(block + "$$$$\n")
    (workdir / "tleap.in").write_text(_LEAP)
    commands = [
        (
            "antechamber -i input.sdf -fi mdl -o ligand.mol2 -fo mol2 "
            f"-at gaff2 -c bcc -nc {charge} -m 1 -rn LIG -seq no -s 2"
        ).split(),
        [
            "parmchk2",
            "-i",
            "ligand.mol2",
            "-f",
            "mol2",
            "-o",
            "ligand.frcmod",
            "-s",
            "2",
        ],
        ["tleap", "-s", "-f", "tleap.in"],
    ]
    (workdir / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    report: dict[str, Any] = {
        "force_field": "GAFF2",
        "charge_model": "AM1-BCC",
        "status": "planned",
        "files": ["input.sdf", "commands.json", "tleap.in"],
        "warnings": [],
    }
    if dry_run:
        return report

    for argv in commands:
        if not shutil.which(argv[0]):
            raise RuntimeError(f"AmberTools executable missing from PATH: {argv[0]}")
    _execute(workdir, commands[0])
    sqm = _required(workdir / "sqm.out").lower()
    if "geometry converged" not in sqm or "calculation completed" not in sqm:
        raise RuntimeError(
            f"AM1 optimization did not confirm convergence. See {workdir / 'sqm.out'}"
        )
    report["charge_normalization"] = _normalize_mol2(workdir, mol.GetNumAtoms(), charge)
    _execute(workdir, commands[1])
    additions = _check_parameters(workdir / "ligand.frcmod")
    if additions:
        report["warnings"].append(
            f"Review {additions} supplemental parameter lines in ligand.frcmod."
        )
    leap = _execute(workdir, commands[2])
    summary = re.search(r"Exiting LEaP:\s*Errors\s*=\s*0;\s*Warnings\s*=\s*(\d+)", leap)
    if not summary:
        raise RuntimeError(
            f"LEaP did not confirm successful completion. See {workdir / 'tleap.log'}"
        )
    if int(summary[1]):
        report["warnings"].append(f"LEaP reported {summary[1]} warnings. See tleap.log.")
    report["checks"] = _validate_topology(workdir, mol, charge)
    report["files"].extend(
        [
            "ligand.raw.mol2",
            "ligand.mol2",
            "ligand.frcmod",
            "ligand.prmtop",
            "ligand.inpcrd",
        ]
    )
    report["status"] = "completed"
    return report
