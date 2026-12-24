# Water models

Use `--water-model` to override the [force field default](usage.md#force-fields). Repeat the flag to fit several models to the same QM contacts. The first model supplies the charges for the rest of the calculation. If that fit fails, DisoLig stops.

This example compares four-site OPC with three-site OPC3-B for methanol.

```bash
disolig --smiles 'CO' --as-is --water-model opc --water-model opc3-b \
  --dry-run --out runs/water-preview
```

Check `water.probe_parameters` in `manifest.json`. To run just the charge refinement, remove `--dry-run`, add `--no-fit-bonded --no-torsions` and use a fresh output directory. Compare the energy and distance errors in `water/comparison.csv`. The per-contact residuals are in `water/<model>/interactions.csv`.

## Charge fitting

Each contact pairs one ligand donor or acceptor with one water molecule. To select sites manually, use the one-based indices in `atoms.csv`. For example, `--water-site donor:2:6 --water-site acceptor:2` uses the same methanol oxygen as a donor through hydrogen 6 and as an acceptor. Without eligible sites, the default fit keeps the starting charges. Explicit requests for water contacts require at least one eligible site.

At a donor, the water oxygen lies along the ligand donor–H bond. At an acceptor, a water hydrogen points toward the ligand. DisoLig screens 24 rotations per candidate axis for clashes. `--water-starts` controls how many initial orientations to optimize per selected axis (one by default, up to six).

Psi4 optimizes the isolated water. With both monomers rigid, it minimizes `E(complex) − E(ligand) − E(water)` over the heavy atom–oxygen distance (2.2–4.5 Å) and rotation about the contact axis. The fit uses the lowest converged attractive minimum. DisoLig uses the r²SCAN-3c energies and distances directly, without the empirical adjustments used for HF targets in [ffTK](https://pmc.ncbi.nlm.nih.gov/articles/PMC3874408/).

The MM model preserves the water plane and bisector and uses the geometry below. Only the distance relaxes during charge fitting. For each trial set of ligand charges the [solver](../disolig/water_fit.py) minimizes the following objective.

```text
mean over contacts [(ΔE / 1 kcal mol⁻¹)² + (Δr / 0.1 Å)²]
+ mean over atoms [(Δq / 0.1 e)²]
```

ΔE and Δr compare MM and QM minima. Δq measures the change from the starting charge. The fit preserves net charge, ties equivalent atoms and limits each change to 0.25 e. With multiple OpenFF conformers, all contacts contribute to a single charge vector. Check both errors separately since one can increase even as the objective falls.

## Rigid probe parameters

Distances and σ are in Å, angles in degrees, charges in e and ε in kcal/mol. Each H has the listed charge. M is the massless site on the H–O–H angle bisector. Values marked ≈ are rounded.

| Key | O–H | H–O–H | O–M | q(O) | q(H) | q(M) | σ(O) | ε(O) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a99sb-disp` | 0.9572 | 104.52 | ≈0.1546 | 0 | 0.59 | −1.18 | 3.165 | 0.238764 |
| `tip4p-d` | 0.9572 | 104.52 | ≈0.1546 | 0 | 0.58 | −1.16 | 3.165 | 0.223841 |
| `tip4p-2005` | 0.9572 | 104.52 | ≈0.1546 | 0 | 0.5564 | −1.1128 | 3.15890 | 0.774898 / 4.184 |
| `ff03w-sc` | 0.9572 | 104.52 | ≈0.1546 | 0 | 0.5564 | −1.1128 | 3.15890 | 0.93762658 / 4.184 |
| `opc` | 0.87243313 | ≈103.59893 | 0.15939833 | 0 | 0.679142 | −1.358284 | 3.166552081964338 | 0.212800813 |
| `opc3-b` | 0.978882 | ≈109.47116 | — | −0.895170 | 0.447585 | — | ≈3.17427035 | 0.185188 |
| `tip3p` | 0.9572 | 104.52 | — | −0.834 | 0.417 | — | 3.150752406575124 | 0.152 |
| `charmm-tip3p` | 0.9572 | 104.52 | — | −0.834 | 0.417 | — | 3.150574226831496 | 0.1521 |

Only CHARMM-modified TIP3P has Lennard-Jones terms on H (σ = 0.4000135244450124 Å, ε = 0.046 kcal/mol). The [model definitions](../disolig/water_models.py) give the exact virtual site weights. The fit uses direct Coulomb interactions and Lorentz–Berthelot mixing without a cutoff. For CHARMM-modified TIP3P with CGenFF, conflicting ligand–water NBFIX terms stop the fit.

## Parameter sources

- [a99SB-disp](https://pubmed.ncbi.nlm.nih.gov/29735687/) and [TIP4P-D](https://pubmed.ncbi.nlm.nih.gov/25764013/) use the respective [a99SB-disp](https://github.com/paulrobustelli/Force-Fields/tree/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Desmond/a99SBdisp_viparr-ff/water.tip4pd-1.6) and [DES-Amber](https://github.com/paulrobustelli/Force-Fields/tree/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Desmond/des-amber-SF1.0/water.tip4pd) parameter files.
- [OPC](https://doi.org/10.1021/jz501780a), [TIP3P](https://github.com/openmm/openmm/blob/8.6.0/wrappers/python/openmm/app/data/tip3p.xml) and [CHARMM-modified TIP3P](https://github.com/openmm/openmm/blob/8.6.0/wrappers/python/openmm/app/data/charmm36/water.xml) follow the OpenMM definitions, including the virtual site in [opc.xml](https://github.com/openmm/openmm/blob/8.6.0/wrappers/python/openmm/app/data/opc.xml).
- [OPC3-B](https://doi.org/10.1021/acs.jctc.3c00297) uses [AMBER OP3 charges](https://github.com/HFChenLab/OPC3-B/blob/bf5f3dabad55805db7b4ecd43f15aeef6525a5f6/leaprc.water.opc3b). The [parameter file](https://github.com/HFChenLab/OPC3-B/blob/bf5f3dabad55805db7b4ecd43f15aeef6525a5f6/frcmod.opc3b) gives H–H = 1.598507 Å and oxygen Rmin/2 = 1.781499 Å. Ligand–water mixing uses ε = 0.185188 kcal/mol. The 0.163406 kcal/mol override applies only between water oxygens.
- [ff03w-sc](https://www.nature.com/articles/s41467-025-65603-4) keeps the [TIP4P/2005](https://pubmed.ncbi.nlm.nih.gov/16392929/) geometry and charges. In the [published topology](https://doi.org/10.5281/zenodo.17314994), `OW_tip4p2005s` has ε = 0.93762658 kJ/mol, with an oxygen–oxygen override of 0.774898 kJ/mol. Mixing with a new ligand type increases the well depth by a factor of `sqrt(0.93762658 / 0.774898) = 1.1`.
