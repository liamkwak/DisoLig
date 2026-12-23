"""Export isolated, additive GAFF2 and OpenFF Sage ligands to GROMACS.

https://manual.gromacs.org/2025.1/reference-manual/topologies/topology-file-formats.html
"""

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
from rdkit import Chem

from .charge_system import _nonbonded, _validate_pairs, get_charges
from .mechanics import _energies, load_amber

_FUDGE_QQ = {"openff": 0.8333333333, "gaff2": 1 / 1.2}
_KJ = unit.kilojoule_per_mole
_NM = unit.nanometer
_TOLERANCE = 1e-5


def _valence(system: mm.System) -> dict[str, list[str]]:
    """Keep every periodic term, including separate ligand torsion corrections."""
    sections: dict[str, list[str]] = {"bonds": [], "angles": [], "dihedrals": []}
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for t in range(force.getNumBonds()):
                i, j, r, k = force.getBondParameters(t)
                sections["bonds"].append(
                    f"{i + 1} {j + 1} 1 {r.value_in_unit(_NM)} {k.value_in_unit(_KJ / _NM**2)}"
                )
        elif isinstance(force, mm.HarmonicAngleForce):
            for t in range(force.getNumAngles()):
                i, j, k, theta, c = force.getAngleParameters(t)
                sections["angles"].append(
                    f"{i + 1} {j + 1} {k + 1} 1 {theta.value_in_unit(unit.degree)} "
                    f"{c.value_in_unit(_KJ / unit.radian**2)}"
                )
        elif isinstance(force, mm.PeriodicTorsionForce):
            for t in range(force.getNumTorsions()):
                i, j, k, fourth, n, phase, c = force.getTorsionParameters(t)
                # Function 9 has the same ordered cosine form for proper and improper terms.
                sections["dihedrals"].append(
                    f"{i + 1} {j + 1} {k + 1} {fourth + 1} 9 {phase.value_in_unit(unit.degree)} "
                    f"{c.value_in_unit(_KJ)} {n}"
                )
    return sections


def _coordinates(path: Path, xyz: np.ndarray, names: list[str]) -> float:
    """Preserve the coordinate frame. GROMACS infers precision from n+5 wide columns."""
    nm = xyz / 10
    cutoff = max(1.0, float(np.linalg.norm(np.ptp(nm, axis=0))) + 0.25)
    box = 2 * cutoff + 2
    lines = ["DisoLig LIG", str(len(names))]
    for i, (name, point) in enumerate(zip(names, nm, strict=True), 1):
        fields = "".join(f"{v:16.11f}" for v in point)
        if len(fields) != 48 or len(name) > 5:
            raise ValueError("Atom name or coordinate exceeds the GRO field width")
        lines.append(f"{1:5d}{'LIG':5}{name:>5}{i:5d}{fields}")
    lines.append(" ".join([f"{box:.8f}"] * 3))
    path.write_text("\n".join(lines) + "\n")
    return cutoff


def _readback(folder: Path, system: mm.System, xyz: np.ndarray, names: list[str]) -> dict:
    gro = app.GromacsGroFile(str(folder / "ligand.gro"))
    top = app.GromacsTopFile(str(folder / "ligand.top"), includeDir=str(folder))
    restored = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    positions = gro.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    if (
        gro.atomNames != names
        or [atom.name for atom in top.topology.atoms()] != names
        or not np.allclose(positions, xyz, rtol=0, atol=1e-9)
        or not np.allclose(get_charges(restored), get_charges(system), rtol=0, atol=1e-12)
    ):
        raise ValueError("GROMACS readback changed atom order, coordinates or charges")
    rng = np.random.default_rng(193)
    probes = np.array([positions, *(positions + rng.normal(0, 0.025, xyz.shape) for _ in range(4))])
    reference = _energies(system, probes)
    observed = _energies(restored, probes)
    delta = float(np.max(np.abs(observed - reference)))
    if delta > _TOLERANCE:
        raise ValueError(f"GROMACS readback energy differs from source by {delta:g} kcal/mol")
    return {
        "engine": f"OpenMM {mm.__version__} Reference, NoCutoff",
        "source_kcal_mol": reference.tolist(),
        "readback_kcal_mol": observed.tolist(),
        "max_abs_error_kcal_mol": delta,
        "tolerance_kcal_mol": _TOLERANCE,
    }


def _grompp(folder: Path, gmx: str, cutoff: float) -> list[str]:
    binary = shutil.which(gmx)
    if not binary:
        raise FileNotFoundError(f"GROMACS executable unavailable: {gmx}")
    (folder / "check.mdp").write_text(
        "; Isolated ligand topology check only\n"
        "integrator = md\nnsteps = 0\ncontinuation = yes\nconstraints = none\n"
        "cutoff-scheme = Verlet\nverlet-buffer-tolerance = -1\n"
        "coulombtype = Cut-off\ncoulomb-modifier = None\nvdw-modifier = None\n"
        f"rcoulomb = {cutoff:.8f}\nrvdw = {cutoff:.8f}\nrlist = {cutoff:.8f}\n"
    )
    cmd = [
        str(Path(binary).absolute()),
        "grompp",
        "-f",
        "check.mdp",
        "-c",
        "ligand.gro",
        "-p",
        "ligand.top",
        "-o",
        "check.tpr",
        "-po",
        "processed.mdp",
    ]
    log = folder / "grompp.log"
    with log.open("w") as stream:
        run = subprocess.run(
            cmd,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if (
        run.returncode
        or not (folder / "check.tpr").is_file()
        or not (folder / "check.tpr").stat().st_size
    ):
        raise RuntimeError(f"GROMACS preprocessing failed. See {log}")
    return cmd


def export_gromacs(
    folder: Path, mol: Chem.Mol, system: mm.System, family: str, *, gmx: str | None = None
) -> dict:
    """Write one ligand and verify its isolated potential before reporting success."""
    if family not in _FUDGE_QQ:
        raise ValueError("GROMACS export supports only gaff2 and openff")
    if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("GROMACS export requires one 3D conformer")
    xyz = mol.GetConformer().GetPositions()
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite coordinates")
    # Both supported families use the same 1-2 and 1-3 exclusions, 1-4 LJ scaling,
    # and electrostatic scaling within the shared validator's numerical tolerance.
    nb = _nonbonded(system)
    charges = get_charges(system)
    scaled = _validate_pairs(mol, system, nb, charges)
    if not nb.getIncludeDirectSpace() or abs(math.fsum(charges) - Chem.GetFormalCharge(mol)) > 1e-4:
        raise ValueError("Missing direct interactions or inconsistent formal charge")
    defaults = f"1 2 yes 0.5 {_FUDGE_QQ[family]}"
    source = hashlib.sha256(mm.XmlSerializer.serialize(system).encode()).hexdigest()
    header = f"; DisoLig {family} LIG. Matching [ defaults ] {defaults}\n"
    if family == "openff":
        header += (
            "; Derived from The Open Force Field Initiative, Sage 2.3.0\n"
            "; https://doi.org/10.5281/zenodo.18228115  https://creativecommons.org/licenses/by/4.0/\n"
            "; Converted with supplied charges and any ligand-specific parameter changes.\n"
        )
    names, types, atoms, pairs = [], [], [], []
    for i, atom in enumerate(mol.GetAtoms()):
        name = f"{atom.GetSymbol()}{i + 1}"
        label = f"LP{source[:6]}{i + 1:03d}"
        mass = system.getParticleMass(i).value_in_unit(unit.dalton)
        _, sigma, epsilon = nb.getParticleParameters(i)
        sig, eps = sigma.value_in_unit(_NM), epsilon.value_in_unit(_KJ)
        if not (0 <= sig < math.inf and 0 <= eps < math.inf):
            raise ValueError("Nonphysical Lennard-Jones parameters")
        types.append(f"{label} {atom.GetAtomicNum()} {mass} 0.0 A {sig} {eps}")
        atoms.append(f"{i + 1} {label} 1 LIG {name} {i + 1} {charges[i]} {mass}")
        names.append(name)
    for index in scaled:
        i, j, _, sigma, epsilon = nb.getExceptionParameters(index)
        pairs.append(f"{i + 1} {j + 1} 1 {sigma.value_in_unit(_NM)} {epsilon.value_in_unit(_KJ)}")

    folder.mkdir()
    (folder / "atomtypes.itp").write_text(header + "[ atomtypes ]\n" + "\n".join(types) + "\n")
    sections = {"atoms": atoms, **_valence(system), "pairs": pairs}
    with (folder / "ligand.itp").open("w") as stream:
        stream.write(header + "[ moleculetype ]\nLIG 3\n")
        for title, rows in sections.items():
            if rows:
                stream.write(f"\n[ {title} ]\n" + "\n".join(rows) + "\n")
    (folder / "ligand.top").write_text(
        f"[ defaults ]\n{defaults}\n\n"
        '#include "atomtypes.itp"\n#include "ligand.itp"\n\n'
        "[ system ]\nIsolated ligand\n\n[ molecules ]\nLIG 1\n"
    )
    cutoff = _coordinates(folder / "ligand.gro", xyz, names)
    report: dict = {
        "status": "completed",
        "family": family,
        "molecule": "LIG",
        "atom_names": names,
        "defaults": defaults,
        "fudgeQQ": _FUDGE_QQ[family],
        "source_system_sha256": source,
        "nrexcl": 3,
        "counts": {key: len(entries) for key, entries in sections.items()},
        "readback": _readback(folder, system, xyz, names),
        "grompp": None,
        "files": ["ligand.top", "ligand.gro", "atomtypes.itp", "ligand.itp", "export.json"],
        "warnings": [
            "Isolated ligand conversion only. Check host defaults and parameter compatibility."
        ],
    }
    if gmx is not None:
        report["grompp"] = _grompp(folder, gmx, cutoff)
        report["files"].extend(["check.mdp", "check.tpr", "processed.mdp", "grompp.log"])
    (folder / "export.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def export_ligand(
    folder: Path, mol: Chem.Mol, family: str, report: dict, *, gmx: str | None
) -> None:
    """Record the latest usable ligand model and convert GAFF2 or Sage to GROMACS."""
    baseline = {
        "gaff2": "gaff2/ligand.prmtop",
        "openff": "openff/system.xml",
        "cgenff": "cgenff/LIG.str",
    }
    source = baseline[family]
    assignment = report[family]
    warnings = report.setdefault("warnings", [])
    water = report.get("water", {})
    if water and water["status"] != "skipped":
        if water["status"] != "review_required" or not water.get("parameters"):
            raise ValueError("The selected water fit has no usable charge candidate")
        source = water["parameters"]
    if assignment.get("charge_candidate", {}).get("status") == "review_required":
        source = f"{family}/charge_candidate.xml"
    if report.get("bonded", {}).get("status") == "review_required":
        source = f"{family}/bonded/candidate.xml"
        if family == "cgenff":
            warnings.append("The CHARMM charge stream lacks the XML bonded correction.")
    fit = assignment.get("fit", {})
    warnings.extend(fit.get("warnings", []))
    if fit.get("status") == "review_required":
        source = f"{family}/fit/candidate.xml"
        if family == "cgenff":
            warnings.append("The CHARMM stream lacks the XML torsion correction.")
    elif fit.get("status") == "rejected":
        warnings.append("Torsion candidate rejected. Export uses the preceding model.")

    if not (folder / source).is_file():
        raise FileNotFoundError(f"Missing ligand parameters: {source}")
    report["parameters"] = source
    if family == "cgenff":
        return
    if source == baseline["gaff2"]:
        system, _ = load_amber(folder / family)
    else:
        system = mm.XmlSerializer.deserialize((folder / source).read_text())
    report["gromacs"] = export_gromacs(folder / "gromacs", mol, system, family, gmx=gmx)
    if not gmx:
        warnings.append("GROMACS executable unavailable. Only OpenMM readback was checked.")
