"""Exploratory single-conformer ridge fit of an electrostatic potential (ESP).

Use charges q in elementary charges, coordinates in Å and potentials v in
Hartree/e. At point j, A[j,i] = a0 / |grid[j] - atom[i]|, with a0 in Å.
For M training points and N atoms minimize

    sum_train((A q - v)^2) / M  +  1e-6 * sum(q^2) / N

subject to sum(q) = molecular formal charge and identical q within each
equivalence group. The quadratic restraint applies to every atom including H.
There is no offset, prior force field, or selection based on evaluation data.
All grid settings and the ridge weight are design choices for this prototype.
This is not the RESP protocol.

Bohr radius: https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf#page=45
Radii: https://www.rdkit.org/docs/cppapi/classRDKit_1_1PeriodicTable.html
Symmetry: https://www.rdkit.org/docs/source/rdkit.Chem.rdmolfiles.html#rdkit.Chem.rdmolfiles.CanonicalRankAtoms
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem

BOHR_ANGSTROM = 0.529177210544
RIDGE = 1.0e-6
TRAIN_SCALES = (1.4, 1.6, 1.8)
HELD_SCALE = 1.7


def _coordinates(mol: Chem.Mol) -> np.ndarray:
    if (
        not mol.GetNumAtoms()
        or mol.GetNumConformers() != 1
        or not mol.GetConformer().Is3D()
        or len(Chem.GetMolFrags(mol)) != 1
        or any(a.GetTotalNumHs() for a in mol.GetAtoms())
    ):
        raise ValueError("ESP fitting needs one connected 3D molecule with explicit H atoms")
    xyz = mol.GetConformer().GetPositions()
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("ESP fitting needs finite, distinct atom positions")
    return xyz


def make_grid(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """Return absolute Å points on the exposed surfaces of scaled van der Waals spheres.

    At each atom and scale use ceil(2 * 4π * radius²) Fibonacci directions.
    At index k=0,...,n-1, z=1-2(k+1/2)/n and azimuth=kπ(3-√5). Remove points
    inside any sphere on the same shell (1e-10 Å boundary tolerance). Rotate
    the separate evaluation directions about x by π/√7 before placing them.
    """
    xyz = _coordinates(mol)
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    if np.any(radii <= 0):
        raise ValueError("Missing van der Waals radius")
    points, masks = [], []
    for scale in (*TRAIN_SCALES, HELD_SCALE):
        shell = scale * radii
        for center, radius in zip(xyz, shell, strict=True):
            n = math.ceil(8 * math.pi * radius**2)
            k = np.arange(n)
            z = 1 - 2 * (k + 0.5) / n
            phi = k * math.pi * (3 - math.sqrt(5))
            rho = np.sqrt(1 - z**2)
            x, y = rho * np.cos(phi), rho * np.sin(phi)
            if scale == HELD_SCALE:
                angle = math.pi / math.sqrt(7)
                c, s = math.cos(angle), math.sin(angle)
                y, z = c * y - s * z, s * y + c * z
            candidates = center + radius * np.column_stack((x, y, z))
            distances = np.linalg.norm(candidates[:, None] - xyz, axis=2)
            exposed = candidates[(distances >= shell - 1e-10).all(axis=1)]
            points.append(exposed)
            masks.append(np.full(len(exposed), scale == HELD_SCALE))
    return np.vstack(points), np.concatenate(masks)


def _groups(mol: Chem.Mol) -> np.ndarray:
    """Use graph symmetry including specified chirality, ignoring atom map IDs.

    Also tie local resonance partners at a single unmarked center. Match only
    terminal O or S pairs (single anion vs neutral double) or two unsubstituted
    terminal NH2 groups (single neutral vs double cation). Skip marked stereo
    centers, isotope labels and stereo bonds. No proton is moved. Compare
    graph classes only, without changing the input molecule.
    """
    ranks = np.array(
        Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True, includeAtomMaps=False)
    )
    for pattern in (
        "[O-;D1]-[C,N+,P,S]=[O+0;D1]",
        "[S-;D1]-[C,P,S]=[S+0;D1]",
        "[N+0;H2;D3]-[C]=[N+;H2;D3]",
    ):
        for i, j, k in mol.GetSubstructMatches(Chem.MolFromSmarts(pattern)):
            atoms = [mol.GetAtomWithIdx(idx) for idx in (i, j, k)]
            if any(
                a.GetIsotope() or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in atoms
            ) or any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in atoms[1].GetBonds()):
                continue
            hs = [
                h for a in (atoms[0], atoms[2]) for h in a.GetNeighbors() if h.GetAtomicNum() == 1
            ]
            if any(h.GetIsotope() for h in hs):
                continue
            ranks[ranks == ranks[k]] = ranks[i]
            if hs:
                h_indices = [h.GetIdx() for h in hs]
                ranks[np.isin(ranks, ranks[h_indices])] = ranks[h_indices[0]]
    return np.unique(ranks, return_inverse=True)[1]


def _solve(
    design: np.ndarray, target: np.ndarray, groups: np.ndarray, charge: int
) -> tuple[np.ndarray, float | None]:
    """Solve only in the affine subspace satisfying the equality constraints.

    The columns of B are an orthonormal basis of tied charge increments with
    zero sum. Set q0=Q/N on each atom. For A B=U diag(s) Vᵀ, the solution is
    q=q0+B V diag(s/(s²+λ M/N)) Uᵀ(v-A q0). Reject numerical rank loss using
    s_min <= s_max * max(M,number of free charges) * float64 machine epsilon.
    """
    m, n = design.shape
    q0 = np.full(n, charge / n)
    counts = np.bincount(groups)
    if len(counts) == 1:
        return q0, None
    null = np.linalg.qr(np.sqrt(counts[:, None]), mode="complete")[0][:, 1:]
    basis = (null / np.sqrt(counts[:, None]))[groups]
    reduced = design @ basis
    u, s, vt = np.linalg.svd(reduced, full_matrices=False)
    if m < reduced.shape[1] or s[-1] <= s[0] * max(reduced.shape) * np.finfo(float).eps:
        raise ValueError("Training ESP grid is rank deficient after charge constraints")
    response = u.T @ (target - design @ q0)
    q = q0 + basis @ (vt.T @ ((s / (s**2 + RIDGE * m / n)) * response))
    return q, float(s[0] / s[-1])


def fit_charges(
    folder: Path,
    mol: Chem.Mol,
    grid: np.ndarray,
    esp: np.ndarray,
    held: np.ndarray,
    baseline: np.ndarray | None = None,
    *,
    bohr_angstrom: float = BOHR_ANGSTROM,
) -> dict:
    """Fit charges in atom order. A reference array only supplies comparison errors.

    Require distinct grid points at least 1e-6 Å from every nucleus. Accept up
    to 1e-4 e rounding error on the baseline sum and 1e-10 e on the fitted sum.
    RMSE is sqrt(mean((prediction - target)²)) on each point subset.
    """
    xyz = _coordinates(mol)
    frame = _frame(xyz, grid, esp, held, bohr_angstrom)
    return _fit_frames(folder, mol, [frame], baseline, bohr_angstrom)


@dataclass
class _Frame:
    grid: np.ndarray
    esp: np.ndarray
    held: np.ndarray
    design: np.ndarray


def _frame(
    xyz: np.ndarray, grid: np.ndarray, esp: np.ndarray, held: np.ndarray, bohr_angstrom: float
) -> _Frame:
    grid = np.asarray(grid, dtype=float)
    esp = np.asarray(esp, dtype=float)
    held = np.asarray(held)
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or esp.shape != (len(grid),)
        or held.shape != esp.shape
        or held.dtype != bool
        or not held.any()
        or held.all()
        or not np.isfinite(grid).all()
        or not np.isfinite(esp).all()
        or len(np.unique(grid, axis=0)) != len(grid)
    ):
        raise ValueError("Provide distinct finite ESP points and a boolean train/holdout split")
    distances = np.linalg.norm(grid[:, None] - xyz, axis=2)
    if np.any(distances < 1e-6) or not np.isfinite(distances).all():
        raise ValueError("Invalid grid distance to a nucleus")
    if not np.isclose(bohr_angstrom, BOHR_ANGSTROM, rtol=1e-8, atol=0):
        raise ValueError("Invalid Bohr to angstrom conversion")
    return _Frame(grid, esp, held, bohr_angstrom / distances)


def _errors(frame: _Frame, predicted: np.ndarray, reference: np.ndarray | None) -> dict[str, float]:
    metrics = {}
    for label, mask in (("train", ~frame.held), ("held", frame.held)):
        for prefix, values in (("", predicted), ("baseline_", reference)):
            if values is not None:
                rmse = float(np.sqrt(np.mean((values[mask] - frame.esp[mask]) ** 2)))
                if not math.isfinite(rmse):
                    raise ValueError("Nonfinite ESP error")
                metrics[f"{prefix}{label}_rmse_hartree_per_e"] = rmse
    return metrics


def _fit_frames(
    folder: Path,
    mol: Chem.Mol,
    frames: list[_Frame],
    baseline: np.ndarray | None,
    bohr_angstrom: float,
) -> dict:
    """Solve one constrained fit, giving each conformer equal total weight."""
    charge = Chem.GetFormalCharge(mol)
    if baseline is not None:
        baseline = np.asarray(baseline, dtype=float)
        if (
            baseline.shape != (mol.GetNumAtoms(),)
            or not np.isfinite(baseline).all()
            or abs(math.fsum(baseline) - charge) > 1e-4
        ):
            raise ValueError("Invalid baseline shape, values or total charge")
    groups = _groups(mol)
    counts = [int((~f.held).sum()) for f in frames]
    train_count = sum(counts)
    nframes = len(frames)
    # _solve divides squared error by the total number of training points.
    # Scaling both A and v gives each training point weight 1/(nframes*count).
    scale = [math.sqrt(train_count / (nframes * count)) for count in counts]
    design = np.vstack([f.design[~f.held] * s for f, s in zip(frames, scale, strict=True)])
    target = np.concatenate([f.esp[~f.held] * s for f, s in zip(frames, scale, strict=True)])
    q, condition = _solve(design, target, groups, charge)
    if not np.isfinite(q).all() or abs(math.fsum(q) - charge) > 1e-10:
        raise ValueError("Fitted charges failed the total charge constraint")
    predicted = [f.design @ q for f in frames]
    references = [None if baseline is None else f.design @ baseline for f in frames]
    details: list[dict] = []
    for i, (frame, values, ref) in enumerate(zip(frames, predicted, references, strict=True)):
        details.append(
            {
                "index": i + 1,
                "weight": 1 / nframes,
                "train_count": counts[i],
                "held_count": int(frame.held.sum()),
                "metrics": _errors(frame, values, ref),
            }
        )
    metrics = details[0]["metrics"]
    warnings = [
        (
            "The evaluation points use the same conformer and density. Test other conformers and "
            "force-field observables before adopting these exploratory charges."
        )
    ]
    if nframes > 1:
        metrics = {
            key: math.sqrt(math.fsum(row["metrics"][key] ** 2 for row in details) / nframes)
            for key in metrics
        }
        warnings = [
            (
                "Only grid points are held out. All conformers contribute to training. "
                "Test unseen conformers and force-field observables before using these charges."
            )
        ]
    if baseline is not None:
        score = "held_rmse_hartree_per_e"
        if metrics[score] >= metrics["baseline_" + score]:
            warnings.append(
                "The candidate did not reduce the held-out ESP error versus the baseline."
            )
        elif any(d["metrics"][score] >= d["metrics"]["baseline_" + score] for d in details):
            warnings.append(
                "At least one conformer did not improve. Inspect per_conformer metrics."
            )

    with (folder / "charges.csv").open("w", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(["index", "element", "group", "formal_charge_e", "charge_e", "baseline_e"])
        for i, atom in enumerate(mol.GetAtoms()):
            rows.writerow(
                [
                    i + 1,
                    atom.GetSymbol(),
                    groups[i] + 1,
                    atom.GetFormalCharge(),
                    q[i],
                    None if baseline is None else baseline[i],
                ]
            )
    with (folder / "esp_predictions.csv").open("w", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(
            (["conformer"] if nframes > 1 else [])
            + [
                "point",
                "split",
                "x_A",
                "y_A",
                "z_A",
                "esp_hartree_per_e",
                "prediction_hartree_per_e",
                "residual_hartree_per_e",
                "baseline_hartree_per_e",
            ]
        )
        for number, (record, pred, reference) in enumerate(
            zip(frames, predicted, references, strict=True), 1
        ):
            for i, point in enumerate(record.grid):
                rows.writerow(
                    ([number] if nframes > 1 else [])
                    + [
                        i + 1,
                        "held" if record.held[i] else "train",
                        *point,
                        record.esp[i],
                        pred[i],
                        pred[i] - record.esp[i],
                        None if reference is None else reference[i],
                    ]
                )
    report: dict = {
        "status": "completed",
        "method": "Single-conformer ESP ridge fit"
        if nframes == 1
        else "Multi-conformer ESP ridge fit",
        "ridge": RIDGE,
        "bohr_angstrom": bohr_angstrom,
        "train_count": train_count,
        "held_count": sum(d["held_count"] for d in details),
        "free_parameters": int(groups.max()),
        "training_condition_number": condition,
        "equivalence_groups": (groups + 1).tolist(),
        "charges": q.tolist(),
        "net_charge_e": math.fsum(q),
        "metrics": metrics,
        "warnings": warnings,
        "files": ["charges.csv", "esp_predictions.csv"],
    }
    if nframes > 1:
        report.update(conformer_count=nframes, per_conformer=details)
    return report
