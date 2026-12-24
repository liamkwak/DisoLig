# Gas-phase benchmark

Version 0.3.0 tested the effect of fitting charges, bonds and angles on four small molecules. The Hessian fit reduced relative energy errors near the minimum. For rigid rotations, GAFF2 and native CGenFF gave smaller errors than the fitted model on all four molecules.

These results exclude water fitting and torsion refinement. The test geometries came from the same molecules used for fitting. The benchmark measures neither accuracy on new molecules nor binding to proteins.

## Results

The table shows root mean square errors against Psi4 HF/6-31G\* for 48 test geometries. Energies are pairwise differences in kcal/mol. The three Sage models use fitted electrostatic potential (ESP) charges in place of AshGC.

| Model | Near-minimum energy | Rigid rotation energy | Combined energy | Force components (kcal/mol/Å) | ESP (10⁻³ Hartree/e) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GAFF2 with AM1-BCC | 0.989 | 1.588 | 1.323 | 7.339 | 2.347 |
| Native CGenFF 5.0 | 1.563 | **0.694** | **1.209** | 10.086 | 2.805 |
| Sage with one-conformer ESP charges (`single`) | 0.745 | 2.746 | 2.012 | 6.887 | 2.178 |
| Sage with three-conformer ESP charges (`multi`) | 0.744 | 2.764 | 2.024 | 6.858 | **1.950** |
| Three-conformer model with Hessian fit (`DisoLig`) | **0.224** | 2.764 | 1.961 | **3.881** | **1.950** |

The Hessian fit kept the three-conformer charges fixed. Rigid rotations preserve bond lengths and angles, so the harmonic terms cancel in energy differences. That explains the identical rotation errors in the last two rows.

The breakdown below shows energy errors for the fitted model and the number of parameter groups that reached a [fitting bound](methods.md#bonds-and-angles).

| Molecule | Native residue | Near minimum | Rigid rotations | Groups at a bound |
| --- | --- | ---: | ---: | ---: |
| Ethanol | ETOH | 0.269 | 0.678 | 5 of 12 |
| 1-Propanol | PROH | 0.253 | 0.750 | 7 of 18 |
| Methoxyethane | METE | 0.158 | 5.379 | 8 of 15 |
| n-Butane | BUTA | 0.198 | 0.775 | 3 of 10 |

Methoxyethane rotations accounted for 94.1% of the fitted model's total squared energy error. For the rotation from −140° to −25°, the QM energy rose by 11.30 kcal/mol. The fitted model predicted 18.31 kcal/mol, GAFF2 predicted 15.15 and CGenFF predicted 12.61.

## Protocol

The original calculations used Psi4 1.11, AmberTools 23.6, OpenFF Sage 2.3.0 and native CGenFF 5.0 residue templates. No automatic CGenFF assignment was involved. RDKit generated up to 40 trial conformers per molecule with seed 193. The single-conformer fit used the first of the three selected poses.

Each molecule contributed six displacements around the optimized geometry and six rigid rotations of one dihedral. The displacements comprised three opposite pairs with translation and rotation removed and an RMS displacement of 0.015 Å per Cartesian component. The rotation angles were ±25°, ±110° and ±140°.

The [scorer](../disolig/scoring.py) compares all 15 energy differences within each six-frame set, Cartesian force components and ESP on a shell at 1.7 times the van der Waals radii. MM and QM use identical coordinates. Combined scores weight molecules and sets equally before taking the square root.

## Run the comparison

[Install Psi4, OpenFF and AmberTools](usage.md#installation). Set `TOPPAR` to the CHARMM base directory with matching CGenFF 5.0 files. The original calculation files are outside this repository. From the checkout, generate a new reference set and plot the results.

```bash
disolig benchmark --toppar "$TOPPAR" --out runs/comparison
python -m scripts.plot_benchmark runs/comparison runs/comparison/overview.png
```

`summary.csv` contains aggregate scores, `scores.csv` gives results by molecule and `frames.csv` lists individual geometries. To score again without repeating QM, reuse the saved references.

```bash
disolig benchmark --toppar "$TOPPAR" --references runs/comparison/qm --out runs/rescored
```
