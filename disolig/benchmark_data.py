"""Fixed, local four-ligand pilot. No MM scores enter selection of test geometries."""

import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolTransforms

from .charges import make_grid
from .curvature import internal_basis
from .geometry import check_geometry, prepare, read_input
from .psi_backend import _request, _run, run_esp, run_hessian

# CGenFF residue, input, one-based torsion with inequivalent terminal choices.
PANEL = {
    "ETOH": ("CCO", (1, 2, 3, 9)),
    "PROH": ("CCCO", (1, 2, 3, 4)),
    "METE": ("CCOC", (1, 2, 3, 4)),
    "BUTA": ("CCCC", (1, 2, 3, 4)),
}
TARGETS = (-140, -110, -25, 25, 110, 140)
LEVEL = "hf-6-31g-star"
SEED = 193


def _test_geometries(
    mol: Chem.Mol, xyz: np.ndarray, quartet: tuple[int, ...], seed: int
) -> tuple[np.ndarray, list[dict]]:
    """Symmetric perturbations probe near-minimum forces, rotations probe other poses."""
    basis = internal_basis(xyz)
    rng = np.random.default_rng(seed)
    frames = []
    labels = []
    for pair in range(3):
        change = (basis @ rng.normal(size=basis.shape[1])).reshape(xyz.shape)
        change *= 0.015 / np.sqrt(np.mean(change**2))
        for sign in (-1, 1):
            frames.append(xyz + sign * change)
            labels.append({"subset": "local", "pair": pair + 1, "sign": sign})
    i, j, k, last = (a - 1 for a in quartet)
    for target in TARGETS:
        pose = check_geometry(mol, xyz)
        conf = pose.GetConformer()
        rdMolTransforms.SetDihedralDeg(conf, i, j, k, last, float(target))
        frames.append(conf.GetPositions())
        labels.append({"subset": "rotated", "target_deg": target})
    return np.asarray(frames), labels


def hashes(folder: Path) -> dict[str, str]:
    files = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in {".csv", ".sdf", ".json", ".xml", ".prmtop", ".inpcrd"}
    )
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p != folder / "manifest.json"
    }


def generate_case(folder: Path, residue: str) -> None:
    smiles, quartet = PANEL[residue]
    folder.mkdir(parents=True, exist_ok=False)
    mol, identity = prepare(
        folder, read_input(smiles, None), ph=None, expected=0, count=40, seed=SEED
    )
    print(f"{residue} fitting ESP on three conformers", flush=True)
    esp = run_esp(folder / "esp", mol, LEVEL, count=3, trials=40, seed=SEED)
    print(f"{residue} computing analytic Hessian", flush=True)
    opt, curvature = run_hessian(folder / "hessian", mol, LEVEL)
    if curvature is None:
        raise ValueError("Missing reference Hessian")
    seed = SEED + list(PANEL).index(residue)
    frames, labels = _test_geometries(mol, curvature.xyz, quartet, seed)
    training = json.loads((folder / "esp/request.json").read_text())["positions_angstrom"]
    grids = []
    for frame in frames:
        if any(
            np.allclose(frame, other, rtol=0, atol=1e-6) for other in [*training, curvature.xyz]
        ):
            raise ValueError("Test geometry repeated a fitting frame")
        grid, reserved = make_grid(check_geometry(mol, frame))
        grids.append(grid[reserved].tolist())
    request = _request(mol, LEVEL, "evaluate")
    request.update(
        positions_angstrom=frames.tolist(),
        grids_angstrom=grids,
        labels=labels,
        atom_indices=quartet,
        displacement_rms_angstrom=0.015,
        seed=seed,
    )
    print(f"{residue} evaluating {len(frames)} fresh geometries", flush=True)
    evaluation, _ = _run(folder / "evaluation", mol, request, False)
    sources = [
        "benchmark_data",
        "geometry",
        "curvature",
        "psi_backend",
        "psi_worker",
        "charges",
        "ensemble",
        "conformers",
        "mechanics",
    ]
    info = {
        "residue": residue,
        "rdkit": rdBase.rdkitVersion,
        "ligand": identity,
        "esp": esp,
        "hessian": opt,
        "evaluation": evaluation,
        "sha256": hashes(folder),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for name in sources
            if (p := Path(__file__).with_name(name + ".py")).exists()
        },
    }
    (folder / "manifest.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(f"{residue} reference complete", flush=True)
