# Parameter fitting

## Reference calculations

DisoLig fits an isolated ligand in the gas phase. The [10074-G5 example](usage.md#10074-g5) follows the sequence in [Heller et al., supplementary methods, p. 2 and Fig. S4](https://doi.org/10.1126/sciadv.abb5924). The main differences are the electronic structure methods and the treatment of water contacts.

| Target | Heller et al. | DisoLig defaults |
| --- | --- | --- |
| Ligand geometry | MP2/6-31G\* | r²SCAN-3c |
| Water interaction energies and distances | HF/6-31G\* with TIP3P for the MM fit | r²SCAN-3c with the [selected water model](water.md) for the MM fit |
| Bonds and angles | MP2/6-31G\* Hessian | r²SCAN-3c gradient and Hessian |
| Torsions | Relaxed MP2/6-31G\* scans every 15° | Relax at r²SCAN-3c every 15°, then evaluate ωB97M-V/def2-TZVPP single points |

[Psi4](https://psicode.org/psi4manual/1.10.x/gcp.html) runs r²SCAN-3c with def2-mTZVPP, D4 dispersion and geometric counterpoise. For inputs without a retained 3D pose, [RDKit](https://www.rdkit.org/docs/RDKit_Book.html#conformer-generation) generates up to 20 trial conformers with ETKDGv3. The lowest-energy converged MMFF94s conformer starts the optimization. Set `--conformers` and `--seed` to control the search.

Use `--no-water-fit`, `--no-fit-bonded` or `--no-torsions` to omit a step. For a GAFF2 or CGenFF assignment without QM, use `--skip-optimization --no-torsions`. Water and Hessian fitting default to on only for a single ligand force field with Psi4 at r²SCAN-3c. Changing the geometry method, requesting only an optimization or comparing GAFF2 charges against an ESP fit disables these defaults.

## Starting charges

- GAFF2 uses AM1-BCC. DisoLig distributes rounding errors equally across atoms up to the smaller of 0.005 e total and 0.0005 e per atom. Larger errors stop the run.
- CGenFF supplies charges in `LIG.str`. DisoLig checks the atom names, order, connectivity and net charge against the prepared ligand. Verify the stereochemistry and bond orders in the submitted MOL2.
- OpenFF uses [unconstrained Sage 2.3.0](https://github.com/openforcefield/openff-forcefields/releases/tag/2026.01.0) with fitted electrostatic potential (ESP) charges in place of AshGC. `openff/openff.json` records this substitution.

These starting charges restrain the [water fit](water.md#charge-fitting). The Hessian and torsion fits use the refined charges when available. Lennard-Jones parameters stay fixed.

## ESP charges

For OpenFF, the default ESP uses HF/6-31G\* and one conformer. This example fits a single charge vector across three ethanol conformers at a higher level and skips the subsequent refinements.

```bash
disolig --smiles 'CCO' --as-is --ff openff --conformers 40 \
  --esp-conformers 3 --esp-level wb97m-v-def2-tzvpp \
  --no-water-fit --no-fit-bonded --no-torsions --out runs/ethanol-esp
```

`--esp-level` sets the density independently of the geometry method. The `wb97m-v-def2-tzvppd` option adds diffuse functions. Use `--ff none --fit-charges` for a charge table alone. `--ff gaff2 --fit-charges` compares ESP and AM1-BCC charges separately and exports a candidate only if the reserved ESP error decreases and the system checks pass.

Additional conformers must differ by more than 0.25 Å in symmetry-aware all-atom RMSD. DisoLig checks for duplicates again after optimization. If too few survive, increase `--conformers` or reduce `--esp-conformers`.

Each conformer has equal weight. The [solver](../disolig/ensemble.py) minimizes mean squared ESP error plus 10⁻⁶ times the mean squared charge in atomic units, subject to the net charge and atom equivalences. Training points lie on exposed shells at 1.4, 1.6 and 1.8 times the van der Waals radii. A rotated 1.7 shell tests interpolation on those same conformers. See `psi4/esp/charges.csv`, `fit.json` and `esp_predictions.csv`.

## Bonds and angles

GAFF2 and OpenFF fit all supported bonds and angles. CGenFF fits terms with positive penalties, exact atom-type matches and complete symmetry groups. With CGenFF, `--bonded-scope full` extends the fit to all supported terms. Equivalent terms with matching initial parameters share one update. Urey–Bradley springs stay fixed.

One optimized geometry supplies the Hessian, even for a multi-conformer ESP fit. At r²SCAN-3c, central differences of gradients at ±0.003 bohr require six displaced calculations per atom. The DFT grid has 175 radial and 1454 angular points. DisoLig rejects a raw Hessian asymmetry above 10⁻⁴ Hartree/bohr² before symmetrization. The [minimum checks](../disolig/curvature.py) also reject gradient components above 5 × 10⁻⁵ Hartree/bohr and internal curvatures at or below 10⁻⁷ Hartree/bohr² after removing translations and rotations.

The [fit](../disolig/bonded.py) uses the complete MM gradient and a Hessian from force differences at ±0.0001 Å. It divides gradient residuals by 0.05 Å and applies a ridge penalty of 0.01 to normalized response columns. For an initial force constant `k` and equilibrium coordinate `q₀`, the updates are

```text
k′  = k (1 + a)
q₀′ = q₀ + b / (1 + a)
```

The bounds are ±0.5 for `a` and ±0.025 Å or ±2.5° for `b`. Check `bonded/parameters.csv` for the actual shifts and `bonded/fit.json` for terms that reached a bound. Both gradient and Hessian errors must decrease for DisoLig to export a candidate.

## Torsions

Automatic scans cover eligible acyclic single bonds. CGenFF further limits selection to explicitly penalized proper torsions, at most one per central bond. For a manual scan, pass `--torsion I J K L` using the one-based indices in `atoms.csv`. Reuse `ligand.sdf` with `--as-is` to preserve that numbering.

Psi4 starts each constrained optimization from the same pose. The default grid comprises 24 angles from −180° to 165°. `--points` accepts even counts of at least 12. At each relaxed geometry, DisoLig evaluates the MM energy and the [ωB97M-V](https://pubmed.ncbi.nlm.nih.gov/27276948/) single point. Use `--torsion-level geometry` to reuse the optimization energies.

The [joint fit](../disolig/joint.py) evaluates every selected torsion on every frame and fits cosine corrections to QM minus MM energy with a separate offset per scan. For distinct terminals, it holds out angles within 45° of zero. Equivalent heavy terminals at trigonal centers share harmonics 2 and 4, with points within 22.5° of 0° or 180° held out together.

Check `fit/energies.csv` and `fit/fit.json`. The pooled held-out RMSE must fall and no individual profile may worsen. This tests interpolation along the scanned coordinates. Other minima can still be missed.

## Alternative engines

`--qm-engine orca` uses a local [ORCA](https://www.faccts.de/orca/) executable for geometry optimization and serial relaxed scans. High-level torsion single points still use Psi4. ESP fitting requires Psi4.

For CHARMM, DisoLig builds the additive MM system with OpenMM by default. `--charmm-engine ffparam` uses the experimental [FFParam](https://ffparam.silcsbio.com/manual/workflow.html) adapter with `DISOLIG_FFPARAM_PYTHON` set to its Python interpreter. DisoLig performs the fitting. Both routes require an unpatched ligand without virtual sites, Drude particles or CMAP.
