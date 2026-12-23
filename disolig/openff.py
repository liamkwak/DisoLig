"""Assign Sage valence and Lennard-Jones parameters with supplied ESP charges."""

import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from rdkit import Chem

OFFXML = "openff_unconstrained-2.3.0.offxml"


def _interpreter() -> str:
    configured = os.environ.get("DISOLIG_OPENFF_PYTHON")
    if configured:
        return str(Path(configured).expanduser().absolute())
    local = Path(__file__).resolve().parents[1] / ".openff-env/bin/python"
    return str(local) if local.is_file() else sys.executable


def _parameterize() -> None:
    """Run only in the isolated OpenFF interpreter."""
    from importlib.resources import files

    import openff.interchange
    import openff.toolkit
    import openforcefields
    import openmm
    from openff.toolkit import ForceField, Molecule, RDKitToolkitWrapper
    from openff.toolkit.utils import ToolkitRegistry, toolkit_registry_manager
    from openff.units import unit
    from rdkit import rdBase

    request = json.load(sys.stdin)
    (rdmol,) = Chem.JSONToMols(request["rdkit_json"])
    for atom, name in zip(rdmol.GetAtoms(), request["atom_names"], strict=True):
        atom.SetProp("_Name", name)
    # Remove the default AshGC handler before parsing to avoid loading weights.
    # Interchange's charge_from_molecules supplies every partial charge.
    original = files("openforcefields").joinpath("offxml", OFFXML).read_bytes()
    xml = ET.fromstring(original)
    handler = xml.find("NAGLCharges")
    electrostatics = xml.find("Electrostatics")
    if handler is None or electrostatics is None:
        raise ValueError("Unexpected Sage charge model")
    xml.remove(handler)
    registry = ToolkitRegistry([RDKitToolkitWrapper()])
    with toolkit_registry_manager(registry):
        ligand = Molecule.from_rdkit(rdmol, hydrogens_are_explicit=True)
        ligand.name = "LIG"
        ligand.partial_charges = np.asarray(request["charges_e"]) * unit.elementary_charge
        ff = ForceField(io.StringIO(ET.tostring(xml, encoding="unicode")))
        interchange = ff.create_interchange(
            ligand.to_topology(), toolkit_registry=registry, charge_from_molecules=[ligand]
        )
        system = interchange.to_openmm(combine_nonbonded_forces=True)
        topology = interchange.to_openmm_topology(ensure_unique_atom_names=False)
        roundtrip = interchange.topology.molecule(0).to_rdkit()
        Chem.SanitizeMol(roundtrip)
        info = {
            "atom_names": [a.name for a in topology.atoms()],
            "atomic_numbers": [a.element.atomic_number for a in topology.atoms()],
            "coordinates_angstrom": interchange.positions.m_as(unit.angstrom).tolist(),
            "smiles": Chem.MolToSmiles(roundtrip),
            "offxml_sha256": hashlib.sha256(original).hexdigest(),
            "scale14_electrostatics": float(electrostatics.attrib["scale14"]),
            "versions": {
                "openff-toolkit": openff.toolkit.__version__,
                "openff-interchange": openff.interchange.__version__,
                "openff-forcefields": openforcefields.__version__,
                "rdkit": rdBase.rdkitVersion,
                "openmm": openmm.__version__,
            },
        }
    Path("system.xml").write_text(openmm.XmlSerializer.serialize(system))
    Path("result.json").write_text(json.dumps(info, allow_nan=False))


def _verify(mol: Chem.Mol, charges: np.ndarray, info: dict, path: Path) -> None:
    """Check the actual serialized OpenMM model in the parent environment."""
    import openmm as mm
    from openmm import unit

    atoms = list(mol.GetAtoms())
    if (
        info["atomic_numbers"] != [a.GetAtomicNum() for a in atoms]
        or info["smiles"] != Chem.MolToSmiles(mol)
        or not np.allclose(
            info["coordinates_angstrom"], mol.GetConformer().GetPositions(), atol=1e-6, rtol=0
        )
    ):
        raise ValueError("OpenFF changed the molecular structure, stereochemistry or coordinates")
    system = mm.XmlSerializer.deserialize(path.read_text())
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if (
        system.getNumParticles() != len(atoms)
        or system.getNumConstraints()
        or system.usesPeriodicBoundaryConditions()
        or len(nb) != 1
        or nb[0].getNumParticles() != len(atoms)
        or nb[0].getNonbondedMethod() != mm.NonbondedForce.NoCutoff
        or nb[0].getNumParticleParameterOffsets()
        or nb[0].getNumExceptionParameterOffsets()
    ):
        raise ValueError("Expected an unconstrained, isolated OpenFF ligand")
    for i, atom in enumerate(atoms):
        q = nb[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        mass = system.getParticleMass(i).value_in_unit(unit.dalton)
        if not math.isclose(q, charges[i], abs_tol=1e-8) or not math.isclose(
            mass, atom.GetMass(), abs_tol=0.02
        ):
            raise ValueError(f"OpenFF mass or ESP charge mismatch at atom {i + 1}")
    bonds = {
        frozenset(f.getBondParameters(i)[:2])
        for f in system.getForces()
        if isinstance(f, mm.HarmonicBondForce)
        for i in range(f.getNumBonds())
    }
    if bonds != {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}:
        raise ValueError("OpenFF bond graph differs from the prepared ligand")
    # Check custom charges on the scaled 1-4 interactions as well as particles.
    distances = Chem.GetDistanceMatrix(mol)
    pairs = set(zip(*np.where(np.triu(distances <= 3, k=1)), strict=True))
    for index in range(nb[0].getNumExceptions()):
        i, j, product, _, _ = nb[0].getExceptionParameters(index)
        scale = info["scale14_electrostatics"] if distances[i, j] == 3 else 0.0
        pair = (min(i, j), max(i, j))
        if pair not in pairs or not math.isclose(
            product.value_in_unit(unit.elementary_charge**2),
            scale * charges[i] * charges[j],
            abs_tol=1e-10,
        ):
            raise ValueError("OpenFF electrostatic exception differs from the supplied ESP charges")
        pairs.remove(pair)
    if pairs:
        raise ValueError("OpenFF system lacks electrostatic exceptions")


def run_openff(
    folder: Path, mol: Chem.Mol, charges: np.ndarray | None, *, dry_run: bool = False
) -> dict:
    """Build a research variant of Sage. Use a separate installation for OpenFF."""
    if any((folder / f).exists() for f in ("openff.json", "openff.log", "system.xml")):
        raise FileExistsError("Choose a new directory for OpenFF results")
    if (
        mol.GetNumConformers() != 1
        or not mol.GetConformer().Is3D()
        or not np.isfinite(mol.GetConformer().GetPositions()).all()
        or any(a.GetTotalNumHs() for a in mol.GetAtoms())
        or len(Chem.GetMolFrags(mol)) != 1
    ):
        raise ValueError("OpenFF requires one connected 3D molecule with explicit hydrogens")
    names = [f"{a.GetSymbol()}{a.GetIdx() + 1}" for a in mol.GetAtoms()]
    info: dict = {
        "force_field": "OpenFF Sage 2.3.0 with DisoLig ESP charges",
        "offxml": OFFXML,
        "parameters": {
            "author": "The Open Force Field Initiative",
            "release": "https://doi.org/10.5281/zenodo.18228115",
            "license": "https://creativecommons.org/licenses/by/4.0/",
            "modification": "Replace AshGC charges with supplied DisoLig ESP charges.",
        },
        "backend": "RDKit",
        "validation_status": "review_required",
        "atom_names": names,
        "status": "planned" if dry_run else "completed",
        "files": ["openff.json"],
        "warnings": ["The custom charge model requires independent validation with Sage."],
    }
    if not dry_run:
        if charges is None or charges.shape != (len(names),) or not np.isfinite(charges).all():
            raise ValueError("Supply one finite ESP charge per atom in ligand order")
        net = math.fsum(charges)
        if not math.isclose(net, Chem.GetFormalCharge(mol), abs_tol=1e-6):
            raise ValueError("ESP charges do not sum to the ligand formal charge")
        request = {
            "rdkit_json": Chem.MolsToJSON([mol]),
            "atom_names": names,
            "charges_e": charges.tolist(),
        }
        log = folder / "openff.log"
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            scratch = Path(tmp)
            # -I excludes this script's directory, preventing openff.py from
            # shadowing the OpenFF namespace in the worker.
            with log.open("w") as output:
                run = subprocess.run(
                    [_interpreter(), "-I", "-B", str(Path(__file__).resolve())],
                    input=json.dumps(request, allow_nan=False),
                    cwd=scratch,
                    text=True,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if run.returncode or not (scratch / "result.json").is_file():
                raise RuntimeError(f"OpenFF failed. Check DISOLIG_OPENFF_PYTHON and {log}")
            result = json.loads((scratch / "result.json").read_text())
            if result["atom_names"] != names:
                raise ValueError("OpenFF changed the atom names or order")
            xml = scratch / "system.xml"
            _verify(mol, charges, result, xml)
            info.update(result, net_charge_e=net, charges_e=charges.tolist())
            info["system_sha256"] = hashlib.sha256(xml.read_bytes()).hexdigest()
            info["files"].extend(["system.xml", "openff.log"])
            xml.rename(folder / "system.xml")
    (folder / "openff.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


if __name__ == "__main__":
    _parameterize()
