"""Isolated Psi4 rigid monomer interaction targets, with an axial search as in ffTK."""

import gc
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

CHECK_STEPS = (0.002, 0.01)  # Å, radians


def place_water(
    origin: np.ndarray,
    axis: np.ndarray,
    reference: np.ndarray,
    role: str,
    radius: float,
    twist: float,
    lengths: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Rigid O,H,H coordinates. Axis points from the ligand heavy atom to water O."""
    oxygen = origin + radius * axis
    side = np.cos(twist) * reference + np.sin(twist) * np.cross(axis, reference)
    if role == "donor":
        # Water accepts a D-H...O hydrogen bond. Both O-H bonds point outwards.
        half = angle / 2
        v = np.cos(half) * axis
        w = np.sin(half) * side
        directions = np.array([v + w, v - w])
    elif role == "acceptor":
        # Water donates its first H along the O-H...A axis.
        directions = np.array([-axis, -np.cos(angle) * axis + np.sin(angle) * side])
    else:
        raise ValueError("Unknown ligand interaction role")
    return np.vstack((oxygen, oxygen + directions * lengths[:, None]))


def search(site: dict, xyz: np.ndarray, lengths: np.ndarray, angle: float, objective) -> dict:
    """Optimize the full energy, then verify the minimum by central differences."""
    axis = np.array(site["axis"])
    reference = np.array(site["perpendicular"])
    origin = xyz[site["atom_index"]]
    role = site["role"]
    history = []
    # Scale the softer rotation so the trust region can explore it efficiently.
    scale = np.array([1.0, 0.2])

    def place(x):
        return place_water(origin, axis, reference, role, x[0], x[1], lengths, angle)

    def evaluate(x):
        energy = float(objective(place(x)))
        if not np.isfinite(energy):
            raise ValueError("Nonfinite water interaction")
        history.append([*x, energy])
        return energy

    candidates = []
    for initial in site["initial_twists_rad"]:
        result = minimize(
            lambda z: evaluate(z / scale),
            np.array([site["initial_distance_A"], initial]) * scale,
            method="COBYQA",
            bounds=[(2.2, 4.5), (None, None)],
            options={"initial_tr_radius": 0.08, "final_tr_radius": 0.00008, "maxfev": 80},
        )
        x = result.x / scale
        if not (result.success and 2.21 < x[0] < 4.49 and result.fun < 0):
            continue
        steps = np.array(CHECK_STEPS)
        plus, minus = np.array([[evaluate(x + d), evaluate(x - d)] for d in np.diag(steps)]).T
        jac = (plus - minus) / (2 * steps)
        curvature = (plus + minus - 2 * result.fun) / steps**2
        if np.max(np.abs(jac)) >= 0.01 or not np.all(curvature > 0):
            continue
        # The second difference along (dr, dphi) includes 2 dr dphi H_12.
        diagonal = evaluate(x + steps) + evaluate(x - steps) - 2 * result.fun
        mixed = float((diagonal - curvature @ steps**2) / (2 * np.prod(steps)))
        if np.prod(curvature) > mixed**2:
            candidates.append((float(result.fun), x, jac, curvature, mixed))
    if not candidates:
        raise ValueError(f"{site['id']}: no converged, interior attractive contact")
    energy, x, jac, curvature, mixed = min(candidates, key=lambda item: item[0])
    return {
        "water_xyz_A": place(x).tolist(),
        "distance_A": float(x[0]),
        "twist_rad": float(x[1]),
        "energy_kcal_mol": energy,
        "derivatives": jac.tolist(),
        "diagonal_curvatures": curvature.tolist(),
        "mixed_curvature": mixed,
        "evaluations": len(history),
        "converged_starts": len(candidates),
        "history": history,
    }


def calculate(request: dict) -> dict:
    import dftd4
    import psi4

    method = "r2scan3c/def2-mtzvpp"
    if request["method"] != method or not shutil.which("mctc-gcp"):
        raise ValueError("r²SCAN-3c requires mctc-gcp and DFTD4")
    psi4.core.set_output_file("psi4.out", False)
    psi4.set_memory("1 GB")
    psi4.set_num_threads(int(os.environ.get("DISOLIG_QM_THREADS", "1")))
    psi4.set_options(
        {
            "fail_on_maxiter": True,
            "e_convergence": 1e-9,
            "d_convergence": 1e-8,
            "g_convergence": "gau_tight",
        }
    )
    bohr = psi4.constants.bohr2angstroms
    kcal = request["kcal_mol_per_hartree"]

    def molecule(elements, xyz, charge):
        rows = [f"{charge} 1"]
        for element, p in zip(elements, xyz / bohr, strict=True):
            rows.append(element + " " + " ".join(f"{x:.15f}" for x in p))
        mol = psi4.geometry(
            "\n".join(rows + ["units bohr", "no_reorient", "no_com", "symmetry c1"])
        )
        mol.update_geometry()
        if not np.allclose(mol.geometry().np * bohr, xyz, atol=1e-8, rtol=0):
            raise ValueError("Psi4 changed the contact coordinate frame")
        return mol

    def verify(wfn):
        if (
            wfn.functional().name().upper() != "R2SCAN3C"
            or wfn.basisset().name().upper() != "DEF2-MTZVPP"
        ):
            raise ValueError("Unexpected electronic structure method")
        d4 = float(wfn.variable("R2SCAN3C DISPERSION CORRECTION ENERGY"))
        gcp = float(wfn.energy() - wfn.variable("DFT FUNCTIONAL TOTAL ENERGY") - d4)
        if not np.isfinite([d4, gcp]).all() or d4 == 0 or abs(gcp) < 1e-12:
            raise ValueError("Missing D4 or geometric counterpoise")
        return {"d4_hartree": d4, "gcp_hartree": gcp}

    elements = request["elements"]
    symbols = ["O", "H", "H"]
    charge = request["charge"]
    water = molecule(
        symbols, np.array([[0.0, 0.0, 0.0], [0.759, 0.0, 0.588], [-0.759, 0.0, 0.588]]), 0
    )
    print("Optimizing isolated water", flush=True)
    psi4.optimize(method, molecule=water, engine="optking")
    water_xyz = water.geometry().np.copy() * bohr
    v = water_xyz[1:] - water_xyz[0]
    lengths = np.linalg.norm(v, axis=1)
    angle = np.arccos((v[0] @ v[1]) / np.prod(lengths))
    water_energy, wfn = psi4.energy(method, molecule=water, return_wfn=True)
    data = {
        "method": method,
        "version": psi4.__version__,
        "scipy": scipy.__version__,
        "dftd4": dftd4.__version__,
        "gcp": shutil.which("mctc-gcp"),
        "bohr_angstrom": bohr,
        "water_xyz_A": water_xyz.tolist(),
        "water_hartree": float(water_energy),
        "water_corrections": verify(wfn),
        "frames": [],
    }
    for frame in request["frames"]:
        xyz = np.array(frame["ligand_xyz_A"])
        lig = molecule(elements, xyz, charge)
        energy, wfn = psi4.energy(method, molecule=lig, return_wfn=True)
        monomer = float(energy) + float(water_energy)
        info = {"ligand_hartree": float(energy), "ligand_corrections": verify(wfn), "sites": []}
        data["frames"].append(info)

        def interaction(coords, xyz=xyz, monomer=monomer):
            dimer = molecule(elements + symbols, np.vstack((xyz, coords)), charge)
            value, wfn = psi4.energy(method, molecule=dimer, return_wfn=True)
            verify(wfn)
            del wfn, dimer
            psi4.core.clean()
            gc.collect()
            return (float(value) - monomer) * kcal

        for site in frame["sites"]:
            print("Optimizing", site["id"], flush=True)
            fit = search(site, xyz, lengths, angle, interaction)
            # Evaluate the final dimer independently, checking the energy used by the search.
            dimer = molecule(elements + symbols, np.vstack((xyz, fit["water_xyz_A"])), charge)
            final, wfn = psi4.energy(method, molecule=dimer, return_wfn=True)
            if abs((final - monomer) * kcal - fit["energy_kcal_mol"]) > 1e-4:
                raise ValueError("Independent dimer single point disagrees with search energy")
            fit.update(
                id=site["id"],
                dimer_hartree=float(final),
                corrections=verify(wfn),
                energy_kcal_mol=(float(final) - monomer) * kcal,
            )
            info["sites"].append(fit)
            Path("progress.json").write_text(json.dumps(data, allow_nan=False) + "\n")
            print(
                f"{site['id']}: {fit['energy_kcal_mol']:.5f} kcal/mol at {fit['distance_A']:.4f} A",
                flush=True,
            )
            psi4.core.clean()
    psi4.core.close_outfile()
    return data


if __name__ == "__main__":
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    if sys.argv[1:] == ["--check"]:
        available = (
            np.lib.NumpyVersion(scipy.__version__) >= "1.14.0"
            and shutil.which("mctc-gcp")
            and all(importlib.util.find_spec(k) for k in ("psi4", "dftd4"))
        )
        sys.exit(0 if available else 1)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch:
        os.environ["PSI_SCRATCH"] = scratch
        result = calculate(json.loads(Path("request.json").read_text()))
        Path("results.json").write_text(json.dumps(result, allow_nan=False) + "\n")
