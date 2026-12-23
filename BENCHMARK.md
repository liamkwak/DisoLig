# Four-molecule gas-phase benchmark

In this pilot, fitting bonds and angles reduced the error in relative energies near the optimized geometry. The fitted model also had the lowest overall force error. **For rigid rotations, both GAFF2 and native CGenFF gave smaller energy errors than the fitted model on all four molecules.**

These tables summarize the original pilot from version 0.3.0, before the DisoLig rename. They use current model labels. We verified the historical scores without repeating the QM calculations or rerunning the current workflow. The original calculation files are outside this repository.

## Results on 48 held-out geometries

Each entry is a root mean square error (RMSE) against gas-phase Psi4 HF/6-31G\*. Lower values indicate closer agreement with that reference. Energy columns measure differences between pairs of geometries in kcal/mol. Force and electrostatic potential (ESP) columns combine the two geometry subsets.

| Model | Near-minimum energy | Rigid rotation energy | Combined energy | Force components (kcal/mol/Å) | ESP (10⁻³ Hartree/e) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GAFF2 with AM1-BCC | 0.989 | 1.588 | 1.323 | 7.339 | 2.347 |
| Native CGenFF 5.0 | 1.563 | **0.694** | **1.209** | 10.086 | 2.805 |
| Sage with one-conformer ESP charges (`single`) | 0.745 | 2.746 | 2.012 | 6.887 | 2.178 |
| Sage with three-conformer ESP charges (`multi`) | 0.744 | 2.764 | 2.024 | 6.858 | **1.950** |
| Three-conformer model with Hessian fit (`DisoLig`) | **0.224** | 2.764 | 1.961 | **3.881** | **1.950** |

### What the controls show

Both controls used OpenFF Sage 2.3.0 and replaced its AshGC charges with [ESP-fitted charges](disolig/ensemble.py). Moving from one conformer to three reduced combined ESP RMSE by 10.5%. The result depended on the geometry. For rotations the error fell from 2.359 to 1.840 × 10⁻³ Hartree/e. Near the minimum it rose from 1.981 to 2.053 × 10⁻³ Hartree/e.

The [bond and angle fit](disolig/bonded.py) kept the three-conformer charges fixed. Near the minimum, pairwise energy RMSE fell from 0.744 to 0.224 kcal/mol. Across all frames, force RMSE fell from 6.858 to 3.881 kcal/mol/Å. Rigid rotations preserve every bond length and angle, so the harmonic energy contributions cancel in pairwise differences. This explains why the rotated energy RMSE remained 2.764 kcal/mol after fitting. The pilot omitted water fitting and torsion refinement.

AmberTools 23.6 supplied the GAFF2 baseline. The [CGenFF builder](disolig/cgenff_reference.py) used native residue definitions and matching base parameters. This comparison tests those templates directly. It cannot evaluate automatic CGenFF assignments or penalty scores for new chemical groups.

### Where the fitted model struggled

The two energy columns below show the Hessian-fitted model's pairwise RMSE in kcal/mol. The last column counts parameter groups where at least one fitted variable reached its allowed limit.

| Molecule | Native residue | Near minimum | Rigid rotations | Groups at a bound |
| --- | --- | ---: | ---: | ---: |
| Ethanol | ETOH | 0.269 | 0.678 | 5 of 12 |
| 1-Propanol | PROH | 0.253 | 0.750 | 7 of 18 |
| Methoxyethane | METE | 0.158 | 5.379 | 8 of 15 |
| n-Butane | BUTA | 0.198 | 0.775 | 3 of 10 |

The fit used ridge regularization with a coefficient of 0.01. It limited the fractional change in force constants to ±50% and the linearized equilibrium adjustment to ±0.025 Å for bonds or ±2.5° for angles. The latter limits apply to the fitting variable `b`. For a fractional change `a` in the force constant, the actual shift in the equilibrium coordinate is `b / (1 + a)`. Across all four molecules, 23 of 55 groups reached a bound. All four fits required review.

Methoxyethane rotations accounted for **94.1% of the fitted model's combined energy mean squared error**. This share is the squared RMSE for that subset divided by the sum of the eight squared RMSEs in the table, before rounding. For the rotation from −140° to −25°, Psi4 gave an energy increase of 11.30 kcal/mol. The fitted model gave 18.31 kcal/mol, GAFF2 gave 15.15 and CGenFF gave 12.61. The data cannot isolate the contribution of a particular torsion or nonbonded interaction.

## Reference data and scoring

The [reference generator](disolig/benchmark_data.py) used three distinct RDKit conformers per neutral ligand for the ESP panel. Conformer generation used 40 trials and random seed 193. The single-conformer control used the first of those poses. An unconstrained optimization and an analytic Hessian supplied the bonded targets. Psi4 1.11 used HF/6-31G\* for both fitting and evaluation.

Each molecule contributed 12 held-out geometries generated from its QM minimum.

- **Near the minimum**, three pairs of opposite Cartesian displacements excluded overall translation and rotation. The RMS displacement was 0.015 Å per Cartesian component.
- **For rigid rotations**, one dihedral was set to ±25°, ±110° and ±140°. The remaining internal coordinates stayed fixed.

Psi4 evaluated a single-point energy, gradient and ESP for each geometry. The ESP test grid used a separate shell at 1.7 times the van der Waals radii. The [scorer](disolig/scoring.py) evaluated every model at the same coordinates without MM relaxation.

For each six-frame subset, the scorer compared MM and QM energy differences for all 15 unordered pairs of frames. Pairs share frames and are correlated. Forces were the negative Cartesian gradients. Each geometry had equal weight in the ESP score regardless of its grid size. The combined scores averaged squared errors with equal weights for each molecule and each subset, then took the square root.

The held-out geometries came from the same four molecules used for fitting. The pilot included no independent molecules, solution measurements or protein simulations. It cannot establish accuracy for binding to intrinsically disordered proteins or general force-field performance.

## Run the benchmark with the current release

Follow the [installation instructions](README.md) and configure the Psi4 and OpenFF interpreters and AmberTools. Set `TOPPAR` to the directory containing the [nine required CHARMM base files](disolig/ffparam.py), including the matching CGenFF 5.0 topology and parameter files. Use new output directories. Run the following commands from the repository root with DisoLig installed.

```bash
disolig benchmark --toppar "$TOPPAR" --out comparison
python -m scripts.plot_benchmark comparison comparison/overview.png
```

The first command generates the QM panel in `comparison/qm` and writes `manifest.json`, `frames.csv`, `scores.csv` and `summary.csv` in `comparison`. The second command plots the fitted model and the GAFF2 and CGenFF baselines. The tables include both Sage controls.

To reuse a panel you have generated, supply its directory to the [benchmark command](disolig/benchmark.py). It verifies the recorded reference hashes and reconstructs the test geometry split before scoring.

```bash
disolig benchmark --toppar "$TOPPAR" --references comparison/qm --out rescored
```

### Historical result checks

An independent recalculation from the original Psi4 results and OpenMM systems verified all 240 model–geometry records, 40 per-molecule subset scores and 15 aggregate rows to within 10⁻⁹ in the reported units. The energy check used the identity that the mean squared error over all unordered energy differences equals twice the sample variance of the energy residuals. This checks the scoring arithmetic. A new calculation can differ with software versions, parameters or conformer generation.
