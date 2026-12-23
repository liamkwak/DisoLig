"""Isolated Psi4 process. All files go in a new job directory."""

import gc
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


def _numerical_hessian(psi4, molecule, method: str, step: float) -> tuple[np.ndarray, float]:
    """Central differences of full composite gradients in the fixed Cartesian frame."""
    origin = molecule.geometry().np.copy()
    hess = np.empty((origin.size, origin.size))
    for j in range(origin.size):
        gradients = []
        for sign in (-1, 1):
            point = origin.copy()
            point.flat[j] += sign * step
            displaced = molecule.clone()
            displaced.set_geometry(psi4.core.Matrix.from_array(point))
            displaced.update_geometry()
            if not np.allclose(displaced.geometry().np, point, rtol=0, atol=1e-10):
                raise ValueError("Psi4 changed the requested Cartesian displacement")
            grad = psi4.gradient(method, molecule=displaced)
            gradients.append(np.array(grad.np, copy=True).ravel())
            del grad, displaced
            psi4.core.clean()
            gc.collect()
        hess[:, j] = (gradients[1] - gradients[0]) / (2 * step)
    asymmetry = float(np.max(np.abs(hess - hess.T)))
    if not np.isfinite(asymmetry) or asymmetry > 1e-4:
        raise ValueError(f"Inconsistent numerical Hessian, max asymmetry {asymmetry} Ha/bohr²")
    return (hess + hess.T) / 2, asymmetry


def calculate(request: dict) -> dict:
    import psi4

    psi4.core.set_output_file("psi4.out", False)
    psi4.set_num_threads(int(os.environ.get("DISOLIG_QM_THREADS", "1")))
    psi4.set_memory("1 GB")
    bohr = psi4.constants.bohr2angstroms
    options: dict = {"fail_on_maxiter": True, "e_convergence": 1e-9, "d_convergence": 1e-8}
    if request["task"] == "scan":
        options["frozen_dihedral"] = " ".join(map(str, request["atom_indices"]))
    if request["task"] == "hessian":
        options["g_convergence"] = "gau_tight"
        if "displacement_bohr" in request:
            options.update(
                dft_radial_points=request["dft_grid"][0],
                dft_spherical_points=request["dft_grid"][1],
                e_convergence=1e-11,
                d_convergence=1e-10,
            )
    psi4.set_options(options)
    method = request["method"]
    result: dict = {
        "version": psi4.__version__,
        "bohr_angstrom": bohr,
        "method": method,
        "task": request["task"],
        "frames": [],
    }
    if method == "r2scan3c/def2-mtzvpp":
        import dftd4

        gcp = shutil.which("mctc-gcp")
        if not gcp:
            raise RuntimeError("r²SCAN-3c requires mctc-gcp from gcp-correction")
        result.update(dftd4=dftd4.__version__, gcp=gcp)
    for i, xyz in enumerate(request["positions_angstrom"]):
        print(f"Starting frame {i + 1}", flush=True)
        lines = [f"{request['charge']} 1"]
        for element, point in zip(request["elements"], np.asarray(xyz) / bohr, strict=True):
            lines.append(element + " " + " ".join(f"{v:.15f}" for v in point))
        lines += ["units bohr", "no_reorient", "no_com", "symmetry c1"]
        molecule = psi4.geometry("\n".join(lines))
        molecule.update_geometry()
        if not np.allclose(molecule.geometry().np * bohr, xyz, atol=1e-8, rtol=0):
            raise ValueError("Psi4 changed the input coordinate frame")
        details: dict = {}
        if request["task"] in ("esp", "evaluate", "single_points"):
            if request["task"] == "evaluate":
                grad, wfn = psi4.gradient(method, molecule=molecule, return_wfn=True)
                energy = wfn.energy()
                details["gradient_hartree_per_bohr"] = np.asarray(grad).tolist()
            else:
                energy, wfn = psi4.energy(method, molecule=molecule, return_wfn=True)
            if method.startswith("wb97m-v/"):
                actual = f"{wfn.functional().name()}/{wfn.basisset().name()}".lower()
                vv10 = float(wfn.variable("DFT VV10 ENERGY"))
                if (
                    actual != method
                    or not wfn.functional().needs_vv10()
                    or not np.isfinite(vv10)
                    or vv10 == 0
                ):
                    raise ValueError(f"Expected {method} with nonzero VV10, got {actual}")
                details.update(density_method=actual, vv10_hartree=vv10)
            if request["task"] in ("esp", "evaluate"):
                points = (
                    request["grids_angstrom"][i]
                    if "grids_angstrom" in request
                    else request["grid_angstrom"]
                )
                grid = psi4.core.Matrix.from_array(np.asarray(points) / bohr)
                calc = psi4.core.ESPPropCalc(wfn)
                potential = calc.compute_esp_over_grid_in_memory(grid)
                if "grids_angstrom" in request:
                    details["esp_hartree_per_e"] = np.asarray(potential).tolist()
                else:
                    result["esp_hartree_per_e"] = np.asarray(potential).tolist()
        else:
            # OptKing raises on failure. Recompute E on its returned geometry so
            # the energy and the coordinates used for OpenMM refer to one frame.
            psi4.optimize(method, molecule=molecule, engine="optking")
            if request["task"] == "hessian":
                optimum = molecule.geometry().np.copy()
                grad, wfn = psi4.gradient(method, molecule=molecule, return_wfn=True)
                energy = wfn.energy()
                details["gradient_hartree_per_bohr"] = np.asarray(grad).tolist()
                if method.startswith("r2scan3c/"):
                    step = request["displacement_bohr"]
                    hess, error = _numerical_hessian(psi4, molecule, method, step)
                    details.update(displacement_bohr=step, max_asymmetry_hartree_per_bohr2=error)
                else:
                    hess = psi4.hessian(method, molecule=molecule, dertype=2)
                if not np.allclose(molecule.geometry().np, optimum, atol=1e-8, rtol=0):
                    raise ValueError("Psi4 moved the optimized geometry during differentiation")
                details["hessian_hartree_per_bohr2"] = np.asarray(hess).tolist()
            else:
                energy, wfn = psi4.energy(method, molecule=molecule, return_wfn=True)
            if method.startswith("r2scan3c/"):
                if (
                    wfn.functional().name().upper() != "R2SCAN3C"
                    or wfn.basisset().name().upper() != "DEF2-MTZVPP"
                ):
                    raise ValueError("Expected full r²SCAN-3c with def2-mTZVPP")
                details["d4_hartree"] = float(wfn.variable("R2SCAN3C DISPERSION CORRECTION ENERGY"))
                details["d4_plus_gcp_hartree"] = float(
                    energy - wfn.variable("DFT FUNCTIONAL TOTAL ENERGY")
                )
        result["frames"].append(
            {
                **details,
                "number": i + 1,
                "elements": [molecule.symbol(j).capitalize() for j in range(molecule.natom())],
                "charge": molecule.molecular_charge(),
                "multiplicity": molecule.multiplicity(),
                "energy_hartree": float(energy),
                "positions_angstrom": (molecule.geometry().np * bohr).tolist(),
            }
        )
        psi4.core.clean()
    psi4.core.close_outfile()
    return result


if __name__ == "__main__":
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch:
        os.environ["PSI_SCRATCH"] = scratch
        data = calculate(json.loads(Path("request.json").read_text()))
        Path("results.json").write_text(json.dumps(data, allow_nan=False) + "\n")
