"""Export a charge-only copy of a validated additive CHARMM ligand.

This path assumes NBXMOD 5 and E14FAC 1.0. Determine 1–4 pairs from shortest
bond paths even when an old charge is zero. CHARMM may have distinct Lennard-
Jones parameters for 1–4 pairs, so preserve each supplied sigma and epsilon.
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
from rdkit import Chem

from .charmm import _inspect, parse_stream
from .ffparam import BASE_FILES
from .mechanics import smoke_test

_E = unit.elementary_charge
_KJ = unit.kilojoule_per_mole


def check_water_nbfix(toppar: Path, stream: Path) -> dict:
    """Reject ligand–CHARMM TIP3P LJ overrides absent from the isolated PSF.

    Load the same base files in the same order as ffparam.export_system.
    The parameter set's NBFIX table retains declarations even when water
    atom types were defined later. Only ordinary intermolecular terms count.
    """
    ligand = sorted(set(parse_stream(stream.read_text())["types"].values()))
    water = ["OT", "HT"]
    files = [str((toppar / name).resolve(strict=True)) for name in BASE_FILES]
    params = app.CharmmParameterSet(*files)
    params.readStreamFile(str(stream.resolve(strict=True)))
    types = params.atom_types_str
    missing = sorted(set(ligand + water) - types.keys())
    if missing:
        raise ValueError(f"Cannot check CHARMM water NBFIX. Missing atom types {missing}")
    conflicts = []
    for a in ligand:
        for b in water:
            key = min(a, b), max(a, b)
            if key not in params.nbfix_types:
                continue
            epsilon, rmin = params.nbfix_types[key]
            # An NBFIX row can reproduce ordinary mixing exactly while
            # overriding only the independent 1–4 values.
            first, second = types[a], types[b]
            if None in (first.epsilon, first.rmin, second.epsilon, second.rmin):
                raise ValueError(f"Missing Lennard-Jones parameters for CHARMM NBFIX pair {a}/{b}")
            mixed_eps = math.sqrt(abs(first.epsilon * second.epsilon))
            mixed_rmin = first.rmin + second.rmin
            if not math.isclose(epsilon, mixed_eps, rel_tol=1e-12) or (
                epsilon != 0 and not math.isclose(rmin, mixed_rmin, rel_tol=1e-12)
            ):
                conflicts.append(f"{a}/{b}")
    if conflicts:
        raise ValueError(
            "CHARMM TIP3P fitting cannot represent ligand–water NBFIX overrides for "
            + ", ".join(conflicts)
        )
    return {
        "status": "completed",
        "ligand_types": ligand,
        "water_types": water,
        "checked_pairs": len(ligand) * len(water),
    }


def _nonbonded(system: mm.System, mol: Chem.Mol) -> mm.NonbondedForce:
    allowed = (
        mm.HarmonicBondForce,
        mm.HarmonicAngleForce,
        mm.PeriodicTorsionForce,
        mm.CustomTorsionForce,
        mm.CMAPTorsionForce,
        mm.NonbondedForce,
        mm.CMMotionRemover,
    )
    unexpected = [type(f).__name__ for f in system.getForces() if not isinstance(f, allowed)]
    if unexpected:
        raise ValueError(f"Unsupported CHARMM forces {unexpected}")
    for force in system.getForces():
        # OpenMM includes an empty CMAP container and uses CustomTorsionForce
        # for CHARMM harmonic impropers.
        if isinstance(force, mm.CMAPTorsionForce) and force.getNumTorsions():
            raise ValueError("Unsupported nonempty CHARMM CMAP")
    matches = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one CHARMM NonbondedForce")
    nb = matches[0]
    n = mol.GetNumAtoms()
    if (
        len(Chem.GetMolFrags(mol)) != 1
        or system.getNumParticles() != n
        or nb.getNumParticles() != n
        or nb.getNonbondedMethod() != mm.NonbondedForce.NoCutoff
        or not nb.getIncludeDirectSpace()
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
        or any(system.isVirtualSite(i) for i in range(n))
    ):
        raise ValueError("Expected one isolated unconstrained additive CHARMM ligand")
    if nb.getNumParticleParameterOffsets() or nb.getNumExceptionParameterOffsets():
        raise ValueError("CHARMM charge export does not support parameter offsets")
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    if not np.allclose(masses, [a.GetMass() for a in mol.GetAtoms()], rtol=0, atol=0.05):
        raise ValueError("CHARMM masses disagree with the ligand atom order")
    return nb


def _validate_pairs(
    mol: Chem.Mol, system: mm.System, nb: mm.NonbondedForce, charges: np.ndarray
) -> list[int]:
    paths = Chem.GetDistanceMatrix(mol)
    graph = {(i, j) for i, j in zip(*np.where(np.triu(paths == 1)), strict=True)}
    found = set()
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                i, j = sorted(force.getBondParameters(index)[:2])
                if not (0 <= i < j < mol.GetNumAtoms()):
                    raise ValueError("Invalid CHARMM bond indices")
                if (i, j) in graph:
                    found.add((i, j))
                elif paths[i, j] != 2:
                    raise ValueError(
                        "Unexpected CHARMM bond outside the graph and Urey-Bradley pairs"
                    )
    if found != graph:
        raise ValueError("Missing ligand bonds in the CHARMM system")

    expected = set(zip(*np.where(np.triu((paths > 0) & (paths <= 3))), strict=True))
    pairs = []
    for index in range(nb.getNumExceptions()):
        i, j, product, sigma, epsilon = nb.getExceptionParameters(index)
        pair = min(i, j), max(i, j)
        if pair not in expected:
            raise ValueError("Duplicate or unexpected CHARMM exception")
        expected.remove(pair)
        qq = product.value_in_unit(_E**2)
        eps = epsilon.value_in_unit(_KJ)
        sig = sigma.value_in_unit(unit.nanometer)
        if not (0 <= eps < math.inf and 0 <= sig < math.inf):
            raise ValueError("Invalid CHARMM Lennard-Jones exception")
        if paths[i, j] < 3:
            if qq != 0 or eps != 0:
                raise ValueError("Expected complete CHARMM 1-2 and 1-3 exclusions")
        else:
            if not math.isclose(qq, charges[i] * charges[j], abs_tol=1e-12, rel_tol=1e-10):
                raise ValueError("Expected unscaled CHARMM 1-4 charge products")
            pairs.append(index)
    if expected:
        raise ValueError("Missing CHARMM exclusions or 1-4 exceptions")
    return pairs


def _rewrite_stream(text: str, names: list[str], charges: np.ndarray) -> str:
    """Replace exactly the fourth ATOM field inside READ RTF and preserve comments."""
    output = ["! DisoLig charge candidate. Original penalties describe the source assignments.\n"]
    active = False
    values = dict(zip(names, charges, strict=True))
    for line in text.splitlines(keepends=True):
        fields = line.partition("!")[0].upper().split()
        if fields[:2] == ["READ", "RTF"]:
            active = True
        elif fields[:1] == ["END"]:
            active = False
        elif active and fields[:1] == ["ATOM"]:
            charge = np.format_float_positional(values.pop(fields[1]), unique=True, trim="0")
            line = re.sub(r"^(\s*\S+\s+\S+\s+\S+\s+)[^!\s]+", r"\g<1>" + charge, line)
        output.append(line)
    candidate = "".join(output)
    if values or parse_stream(candidate)["charges"] != dict(zip(names, charges, strict=True)):
        raise ValueError("Charge candidate failed CHARMM stream readback")
    return candidate


def export_charmm_charges(
    folder: Path,
    mol: Chem.Mol,
    system: mm.System,
    charges: np.ndarray,
    stream: Path,
    names: list[str],
) -> dict:
    """Make independent XML and topology candidates, leaving the source PSF and stream intact."""
    raw = stream.read_bytes()
    text = raw.decode()
    formal = Chem.GetFormalCharge(mol)
    checked = _inspect(text, mol, names, formal)
    if checked["virtual_sites"]:
        raise ValueError("CHARMM charge export does not support virtual sites")
    charges = np.asarray(charges, dtype=float)
    if (
        charges.shape != (mol.GetNumAtoms(),)
        or not np.isfinite(charges).all()
        or abs(math.fsum(charges) - formal) > 1e-6
    ):
        raise ValueError("Expected finite charges matching atom count and formal charge")
    candidate = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = _nonbonded(candidate, mol)
    original = np.array(
        [nb.getParticleParameters(i)[0].value_in_unit(_E) for i in range(nb.getNumParticles())]
    )
    if not np.allclose(original, list(parse_stream(text)["charges"].values()), rtol=0, atol=1e-6):
        raise ValueError("CHARMM system and stream charges disagree")
    pairs = _validate_pairs(mol, candidate, nb, original)
    for i, charge in enumerate(charges):
        _, sigma, epsilon = nb.getParticleParameters(i)
        nb.setParticleParameters(i, float(charge), sigma, epsilon)
    for index in pairs:
        i, j, _, sigma, epsilon = nb.getExceptionParameters(index)
        nb.setExceptionParameters(index, i, j, float(charges[i] * charges[j]), sigma, epsilon)

    xml = mm.XmlSerializer.serialize(candidate)
    restored = mm.XmlSerializer.deserialize(xml)
    updated = _nonbonded(restored, mol)
    recovered = [updated.getParticleParameters(i)[0].value_in_unit(_E) for i in range(len(names))]
    if mm.XmlSerializer.serialize(restored) != xml or not np.array_equal(recovered, charges):
        raise ValueError("Charge candidate failed OpenMM XML readback")
    _validate_pairs(mol, restored, updated, charges)
    revised = _rewrite_stream(text, names, charges)
    checks = smoke_test(mol, restored, mol.GetConformer().GetPositions())
    files = ["charge_candidate.xml", "charge_candidate.str", "charge_candidate.json"]
    report = {
        "status": "review_required",
        "file": files[0],
        "stream": files[1],
        "files": files,
        "source_stream_sha256": hashlib.sha256(raw).hexdigest(),
        "net_charge_e": math.fsum(charges),
        "net_charge_if_rounded_to_6_decimals_e": math.fsum(float(f"{q:.6f}") for q in charges),
        "excluded_pairs": nb.getNumExceptions() - len(pairs),
        "unscaled_14_pairs": len(pairs),
        "candidate_smoke_test": checks,
        "warnings": [
            "Only the charges changed. The original stream penalties describe the source assignments.",
            "Rebuild the PSF from the candidate stream. Six-decimal PSF rounding can alter net charge.",
            "The isolated smoke test does not establish accuracy for condensed-phase simulations.",
        ],
    }
    folder.mkdir(parents=True, exist_ok=True)
    for filename in files:
        if (folder / filename).exists():
            raise FileExistsError(folder / filename)
    outputs = [xml, revised, json.dumps(report, indent=2, allow_nan=False) + "\n"]
    for filename, content in zip(files, outputs, strict=True):
        with (folder / filename).open("x") as handle:
            handle.write(content)
    return report
