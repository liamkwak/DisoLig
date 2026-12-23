"""Verify the energy and coordinate handoff between the two quantum levels."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from disolig import psi_backend as backend
from disolig.charges import BOHR_ANGSTROM
from disolig.geometry import embed, read_input
from disolig.psi_worker import _numerical_hessian


def test_rescore_keeps_relaxed_geometry_and_retains_both_energies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mol, _ = embed(read_input("CCO", None), 3, 193)
    indices = (0, 1, 2, 8)
    backend.run_psi4(tmp_path / "scan", mol, "r2scan-3c", indices=indices, steps=12, dry_run=True)
    req = json.loads((tmp_path / "scan/request.json").read_text())
    frames = [
        {"positions_angstrom": np.array(xyz) + 0.7, "energy_hartree": -100 + i / 10000}
        for i, xyz in enumerate(req["positions_angstrom"])
    ]
    scan = backend._scan(mol, indices, np.asarray(req["targets_deg"]), frames)
    energies = -110 + np.arange(12) / 3000

    def fixed_job(folder, molecule, request, dry_run):
        folder.mkdir()
        assert request["method"] == "wb97m-v/def2-tzvpp"
        np.testing.assert_array_equal(request["positions_angstrom"], scan.positions)
        return {"files": []}, {
            "frames": [{"energy_hartree": e, "vv10_hartree": 0.1} for e in energies]
        }

    monkeypatch.setattr(backend, "_run", fixed_job)
    output = tmp_path / "sp"
    _, result = backend.single_points(
        output, mol, scan, geometry_method=req["method"], indices=indices, steps=12
    )
    assert result is not None
    np.testing.assert_array_equal(result.energies, energies)
    np.testing.assert_array_equal(result.angles, scan.angles)
    np.testing.assert_array_equal(result.positions, scan.positions)
    table = list(csv.DictReader((output / "energies.csv").read_text().splitlines()))
    np.testing.assert_array_equal([float(r["relaxed_hartree"]) for r in table], scan.energies)
    np.testing.assert_array_equal([float(r["single_point_hartree"]) for r in table], energies)
    assert np.all(scan.energies != result.energies)


def test_corrections_and_single_point_coordinates_are_required() -> None:
    mol, _ = embed(read_input("CCO", None), 3, 193)
    req = backend._request(mol, "r2scan-3c", "opt")
    frame = {
        "number": 1,
        "energy_hartree": -150.0,
        "elements": req["elements"],
        "charge": 0,
        "multiplicity": 1,
        "positions_angstrom": req["positions_angstrom"][0],
        "d4_hartree": -0.001,
        "d4_plus_gcp_hartree": 0.004,
    }
    result = {
        "version": "test",
        "task": "opt",
        "method": req["method"],
        "bohr_angstrom": BOHR_ANGSTROM,
        "frames": [frame],
        "dftd4": "test",
        "gcp": "mctc-gcp",
    }
    backend._check_results(mol, req, result)
    with pytest.raises(ValueError, match="counterpoise"):
        backend._check_results(
            mol, req, {**result, "frames": [dict(frame, d4_plus_gcp_hartree=-0.001)]}
        )
    req = backend._request(mol, backend.SINGLE_POINT, "single_points")
    result.update(task=req["task"], method=req["method"])
    with pytest.raises(ValueError, match="VV10"):
        backend._check_results(mol, req, result)
    frame["vv10_hartree"] = 0.02
    backend._check_results(mol, req, result)
    frame["positions_angstrom"] = np.asarray(frame["positions_angstrom"]) + 0.00001
    with pytest.raises(ValueError, match="geometry differs"):
        backend._check_results(mol, req, result)


def test_cartesian_differences_recover_cross_terms_and_reject_inconsistent_gradients() -> None:
    from types import SimpleNamespace

    origin = np.array([[2.0, 1.0, 0.0], [0.0, 4.0, -1.0]])
    matrix = np.eye(6)
    matrix[0, 4] = matrix[4, 0] = -0.35

    class Molecule:
        xyz = origin

        def clone(self):
            return Molecule()

        def geometry(self):
            return SimpleNamespace(np=self.xyz)

        def set_geometry(self, xyz):
            self.xyz = xyz

        def update_geometry(self):
            pass

    engine = SimpleNamespace(
        core=SimpleNamespace(Matrix=SimpleNamespace(from_array=np.asarray), clean=lambda: None),
        gradient=lambda method, molecule: SimpleNamespace(np=matrix @ molecule.xyz.ravel()),
    )
    mol = Molecule()
    hess, error = _numerical_hessian(engine, mol, "test", 0.003)
    np.testing.assert_allclose(hess, matrix, atol=1e-12)
    np.testing.assert_array_equal(mol.xyz, origin)
    assert error < 1e-12
    matrix[0, 4] = 0.35
    with pytest.raises(ValueError, match="asymmetry"):
        _numerical_hessian(engine, mol, "test", 0.003)
