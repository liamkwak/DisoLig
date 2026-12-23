"""Export an isolated GAFF2 or Sage OpenMM candidate with alternate charges."""

from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from rdkit import Chem

from .mechanics import smoke_test

# Standard AMBER divisors, https://ambermd.org/FileFormats.php
SCEE = 1.2
SCNB = 2.0
_CHARGE = unit.elementary_charge


def _nonbonded(system: mm.System) -> mm.NonbondedForce:
    forces = system.getForces()
    allowed = (
        mm.HarmonicBondForce,
        mm.HarmonicAngleForce,
        mm.PeriodicTorsionForce,
        mm.NonbondedForce,
        mm.CMMotionRemover,
    )
    if any(not isinstance(f, allowed) for f in forces):
        raise ValueError("Unexpected force in isolated GAFF2/Sage system")
    matches = [f for f in forces if isinstance(f, mm.NonbondedForce)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one GAFF2/Sage NonbondedForce")
    nb = matches[0]
    if nb.getNumParticleParameterOffsets() or nb.getNumExceptionParameterOffsets():
        raise ValueError("Cannot replace charges with particle or exception parameter offsets")
    if (
        nb.getNonbondedMethod() != mm.NonbondedForce.NoCutoff
        or nb.getNumParticles() != system.getNumParticles()
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
        or any(system.isVirtualSite(i) for i in range(system.getNumParticles()))
    ):
        raise ValueError(
            "Expected an unconstrained isolated GAFF2/Sage system without virtual sites"
        )
    return nb


def get_charges(system: mm.System) -> np.ndarray:
    """Return a copy of the baseline partial charges in elementary charge units."""
    nb = _nonbonded(system)
    charges = np.array(
        [nb.getParticleParameters(i)[0].value_in_unit(_CHARGE) for i in range(nb.getNumParticles())]
    )
    if not np.isfinite(charges).all():
        raise ValueError("Invalid baseline particle charges")
    return charges


def _validate_pairs(
    mol: Chem.Mol, system: mm.System, nb: mm.NonbondedForce, charges: np.ndarray
) -> list[int]:
    """Return indices of scaled pairs, including pairs whose old charge product is zero."""
    n = mol.GetNumAtoms()
    if n != system.getNumParticles() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected one particle per atom of a single ligand")
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    if not np.allclose(masses, [a.GetMass() for a in mol.GetAtoms()], atol=0.05, rtol=0):
        raise ValueError("GAFF2/Sage masses disagree with atom order or element identities")
    bonds = [
        tuple(sorted(force.getBondParameters(i)[:2]))
        for force in system.getForces()
        if isinstance(force, mm.HarmonicBondForce)
        for i in range(force.getNumBonds())
    ]
    graph = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    if len(bonds) != len(graph) or set(bonds) != graph:
        raise ValueError("GAFF2/Sage bonds disagree with the selected ligand graph")

    distances = Chem.GetDistanceMatrix(mol)
    expected = set(zip(*np.where(np.triu((distances > 0) & (distances <= 3))), strict=True))
    scaled = []
    for index in range(nb.getNumExceptions()):
        i, j, product, sigma, epsilon = nb.getExceptionParameters(index)
        pair = (min(i, j), max(i, j))
        if pair not in expected:
            raise ValueError("Duplicate or unexpected GAFF2/Sage exception")
        expected.remove(pair)
        qq = product.value_in_unit(_CHARGE**2)
        eps = epsilon.value_in_unit(unit.kilojoule_per_mole)
        if distances[i, j] < 3:
            if qq != 0 or eps != 0:
                raise ValueError("GAFF2 and Sage require complete 1-2 and 1-3 exclusions")
            continue

        _, si, ei = nb.getParticleParameters(i)
        _, sj, ej = nb.getParticleParameters(j)
        mixed_eps = np.sqrt((ei * ej).value_in_unit(unit.kilojoule_per_mole**2)) / SCNB
        mixed_sigma = ((si + sj) / 2).value_in_unit(unit.nanometer)
        # The prmtop stores rounded pair coefficients. Sigma is unused if epsilon is zero.
        if (
            not np.isclose(qq, charges[i] * charges[j] / SCEE, atol=1e-12, rtol=1e-10)
            or not np.isclose(eps, mixed_eps, atol=1e-10, rtol=1e-7)
            or (
                eps != 0
                and not np.isclose(
                    sigma.value_in_unit(unit.nanometer), mixed_sigma, atol=1e-10, rtol=1e-7
                )
            )
        ):
            raise ValueError("Nonstandard GAFF2/Sage 1-4 electrostatic or Lennard-Jones scaling")
        scaled.append(index)
    if expected:
        raise ValueError("Missing GAFF2/Sage exclusions or 1-4 exceptions")
    return scaled


def export_charged_system(
    folder: Path, mol: Chem.Mol, system: mm.System, charges: np.ndarray
) -> dict:
    """Apply fitted charges to a copy of a verified GAFF2 or Sage baseline."""
    baseline = get_charges(system)
    target = Chem.GetFormalCharge(mol)
    charges = np.asarray(charges, dtype=float)
    if (
        charges.shape != baseline.shape
        or not np.isfinite(charges).all()
        or abs(float(charges.sum()) - target) > 1e-6
        or abs(float(baseline.sum()) - target) > 1e-4
    ):
        raise ValueError("Expected finite charges matching the atom count and formal charge")
    candidate = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = _nonbonded(candidate)
    scaled = _validate_pairs(mol, candidate, nb, baseline)
    for i, q in enumerate(charges):
        _, sigma, epsilon = nb.getParticleParameters(i)
        nb.setParticleParameters(i, float(q), sigma, epsilon)
    for index in scaled:
        i, j, _, sigma, epsilon = nb.getExceptionParameters(index)
        product = float(charges[i] * charges[j] / SCEE)
        nb.setExceptionParameters(index, i, j, product, sigma, epsilon)

    xml = mm.XmlSerializer.serialize(candidate)
    restored = mm.XmlSerializer.deserialize(xml)
    if mm.XmlSerializer.serialize(restored) != xml or not np.array_equal(
        get_charges(restored), charges
    ):
        raise ValueError("The charge candidate did not survive OpenMM XML serialization")
    _validate_pairs(mol, restored, _nonbonded(restored), charges)
    checks = smoke_test(mol, restored, mol.GetConformer().GetPositions())
    path = folder / "charge_candidate.xml"
    with path.open("x") as handle:
        handle.write(xml)
    return {
        "status": "review_required",
        "file": path.name,
        "net_charge_e": float(charges.sum()),
        "excluded_pairs": nb.getNumExceptions() - len(scaled),
        "scaled_14_pairs": len(scaled),
        "candidate_smoke_test": checks,
    }
