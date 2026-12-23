# Fitting ligand charges to individual water contacts with DisoLig

DisoLig fits partial charges to the interaction energies and equilibrium distances of a ligand with individual water molecules. The default workflow uses gas-phase quantum mechanics (QM) calculations in Psi4 for the ligand, water contacts, bonded terms and torsion profiles.

[Heller et al., *Science Advances* (2020)](https://doi.org/10.1126/sciadv.abb5924) describe the objective in “Details of 10074-G5 parameterization” on page 2 of the supplement.

> Partial atomic charges were derived to reproduce interaction energies and distances with TIP3P water molecules, in a manner consistent with the CHARMM force field.

The article (p. 11) reports CHARMM22\*, TIP3P and a CGenFF starting assignment. DisoLig adapts the [published procedure](#which-parts-of-the-published-procedure-are-implemented) with different QM methods and a choice of [rigid water models](WATER_MODELS.md). The fitted parameters need independent validation before use in MD.

## Preview 10074-G5

After [installing DisoLig](GUIDE.md#installation-on-another-machine), preview the neutral structure listed for [Sigma-Aldrich G3798](https://www.merckmillipore.com/GW/en/product/sigma/g3798). `--as-is` retains the specified protonation state and `--expected-charge 0` checks its total charge. Omit `--as-is` to use [pKasso at pH 7.4](GUIDE.md#choose-the-chemical-state) by default. You can also start from `--sdf` or `--mol2`.

```bash
g5='[O-][N+](=O)c1ccc(Nc2ccccc2-c3ccccc3)c4nonc14'
disolig --smiles "$g5" --as-is --expected-charge 0 \
  --protein-ff charmm22-star --dry-run --out g5-preview
```

The [protein force-field selector](GUIDE.md#choose-a-force-field) chooses CGenFF and CHARMM-modified TIP3P for CHARMM22\*. It prepares the ligand alone. For a99SB-disp, use `--protein-ff a99sb-disp` to select GAFF2 and the corresponding water model.

The preview creates a new directory with the following files.

| File under `g5-preview/` | What to check |
| --- | --- |
| `ligand.sdf` and `atoms.csv` | Chemical state, geometry and one-based atom indices |
| `cgenff/LIG.mol2` | Structure to submit for a CGenFF assignment |
| `water/qm/request.json` | Proposed contact axes, starting rotations and skipped sites |
| `psi4/hessian/request.json` | Geometry and derivative request |
| `manifest.json` | Force field, water probe, bonded scope and warnings |

The preview uses initial coordinates. The calculation repeats site selection on the QM-optimized structure. Automatic CGenFF torsion selection remains pending until DisoLig reads a matching stream.

## Run the CHARMM calculation

Obtain a CGenFF assignment for `g5-preview/cgenff/LIG.mol2`. Keep its atom names, order and penalty comments. Replace both example paths below with the matching stream and [CHARMM base directory](GUIDE.md#additive-cgenff). If you have a local CGenFF executable, omit `--cgenff-stream` to generate the assignment locally. DisoLig does not distribute CGenFF parameters.

```bash
disolig --sdf g5-preview/ligand.sdf --as-is --expected-charge 0 \
  --protein-ff charmm22-star --toppar /path/to/toppar \
  --cgenff-stream /path/to/LIG.str --out g5-charmm
```

This command starts the QM calculations. To inspect the selected terms first, add `--dry-run` and use a separate output directory. The [installation guide](GUIDE.md#installation-on-another-machine) covers Psi4, DFTD4, mctc-gcp and OpenFF. The Psi4 interpreter also needs [SciPy 1.14 or later](https://docs.scipy.org/doc/scipy/release/1.14.0-notes.html) for COBYQA.

### CGenFF and bonded terms

The [penalty reader](disolig/penalties.py) matches explicit scores to parameter rows. Choose the [bond and angle fit](GUIDE.md#fit-bonds-and-angles-with-psi4) with `--bonded-scope` **only for CGenFF with Hessian fitting enabled**.

| Scope | Terms fitted to the same QM gradient and Hessian |
| --- | --- |
| `penalized` (default) | Bonds and angles with explicit positive penalties, exact atom-type matches and complete symmetry groups. If none match, DisoLig skips this fit. |
| `full` | All supported covalent bonds and harmonic angles. Equivalent resonance partners can share parameters when their starting values match. |

Both scopes regularize changes toward the starting parameters, keep Urey–Bradley springs fixed and retain the penalty report. To compare scopes, repeat the command with `--bonded-scope full` and a new `--out` directory. GAFF2 and OpenFF already fit all supported bonds and angles.

Automatic CGenFF scans select up to one eligible proper torsion per central bond with an explicit positive penalty. Check the manifest for unmatched, ambiguous and skipped rows. Wildcards, ring rotations, impropers and unresolved symmetry assignments receive no automatic corrections. Use `--torsion I J K L` to select a specific supported quartet. The charge fit covers the whole molecule in both scopes.

## Compare water models

To preview five separate fits with OpenFF Sage, reuse the prepared SDF and request a higher-level electrostatic potential (ESP) for the starting charges.

```bash
disolig --sdf g5-preview/ligand.sdf --as-is --expected-charge 0 \
  --ff openff --esp-level wb97m-v-def2-tzvpp \
  --water-model a99sb-disp --water-model opc --water-model opc3-b \
  --water-model tip3p --water-model tip4p-d \
  --dry-run --out g5-openff-preview
```

Omit `--dry-run` and choose a new output directory to calculate the contacts and fit the charges. Each probe starts from the same ligand charges and uses the same QM targets. **The first model supplies the charges for subsequent bonded and torsion fits and the final export.** If its fit is rejected, the run stops. Put a different model first in a new run to build a complete parameter set for that solvent.

For a smaller calculation, this methanol example selects one donor and one acceptor contact and skips the Hessian and torsion scans.

```bash
disolig --smiles CO --as-is --ff openff --no-fit-bonded --no-torsions \
  --water-site donor:2:6 --water-site acceptor:2 \
  --water-model tip3p --water-model opc --out meoh-water
```

Each `--water-site` describes the **ligand** role using one-based indices from `atoms.csv`. Here atom 2 is the oxygen and atom 6 its attached hydrogen. Repeat the flag to select more contacts. An unavailable explicit contact stops the run. Automatic selection reports inaccessible sites and proceeds if any remain accessible. Use `--water-starts` to try up to six distinct rotations per selected axis (default one) and retain the lowest converged contact.

When a molecule has no eligible donor or acceptor, the default workflow records a skipped fit in `manifest.json` and keeps the starting charges. Explicit water models, sites or extra rotations require an eligible contact. To retain the starting charges, omit the water model and site options and add `--no-water-fit`.

GAFF2 and CGenFF use their native charges as the restraint reference. OpenFF uses [DisoLig ESP charges](GUIDE.md#fit-charges-with-psi4), normally at HF/6-31G\*. With `--esp-conformers N`, OpenFF uses the same N optimized conformers for the ESP and water contacts. Each model has one shared charge vector for the selected chemical state, with equal weight per contact. The residuals in `psi4/esp/` describe the starting charges and can change after the water fit.

## Which parts of the published procedure are implemented?

| Step | Heller et al., supplementary methods p. 2 and fig. S4 | DisoLig |
| --- | --- | --- |
| Starting force field | CGenFF compatible with CHARMM22\* | CGenFF for CHARMM profiles, GAFF2 with AM1-BCC by default, or OpenFF Sage with ESP charges |
| Free ligand | MP2/6-31G\* | [r²SCAN-3c](https://psicode.org/psi4manual/1.10.x/gcp.html) with def2-mTZVPP, D4 and gCP |
| Water contacts | Donor and acceptor contacts with TIP3P, optimized at HF/6-31G\* | Optimize one QM water per contact at r²SCAN-3c and fit each selected rigid model to the same energies and distances |
| Bonds and angles | MP2/6-31G\* Hessian | Fit the gradient and Cartesian Hessian at one r²SCAN-3c minimum using water-refined charges when available |
| Torsions | Simultaneous fit to relaxed MP2/6-31G\* profiles at 15° intervals for penalized terms | Relax at r²SCAN-3c every 15° by default and fit supported profiles jointly against ωB97M-V/def2-TZVPP single points |

The [ffTK methods paper by Mayne et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3874408/) describes a linear hydrogen bond with variable distance and axial rotation, plus empirical adjustments for HF reference data. DisoLig uses **unscaled r²SCAN-3c energies and unshifted distances**. The fit includes neither a dipole target nor empirical HF corrections.

The numerical Hessian uses 175 radial and 1454 spherical DFT grid points with [stationarity, symmetry and curvature checks](GUIDE.md#fit-bonds-and-angles-with-psi4). GAFF2 and OpenFF scan eligible single bonds outside rings. The [joint torsion solver](disolig/joint.py) measures all selected angles on every relaxed frame. Equivalent heavy terminals at trigonal centers share even harmonics 2 and 4 across their quartets. Symmetry-related points 180° apart stay together in training or evaluation. This handles the nitro and biphenyl rotations in the OpenFF preview. The selection covers only part of supplementary fig. S4.

## Water geometry and charge fitting

### Select a hydrogen-bond axis

The [site selector](disolig/water_targets.py) uses RDKit donor and acceptor queries and excludes acidic hydroxyl acceptors. At a ligand donor, water O lies on the extension of the donor–H bond. At a ligand acceptor, one water H points at the site. DisoLig screens 24 rotations per proposed axis for steric accessibility and chooses one axis when the acceptor has two candidates.

### Find the QM contact

The [Psi4 worker](disolig/water_worker.py) optimizes isolated water and then holds both monomers rigid. It minimizes the gas-phase interaction energy `E(complex) − E(ligand) − E(water)` over two variables, the distance from the ligand heavy atom to water O and the water rotation around that axis. The axis stays fixed. This search finds a local contact.

The distance range is 2.2–4.5 Å. An accepted contact must be attractive, more than 0.01 Å from the bounds and have positive curvature in the two-dimensional search. Central differences with steps of 0.002 Å and 0.01 rad check that the absolute slopes are below 0.01 kcal/mol/Å and 0.01 kcal/mol/rad, respectively. An independent final dimer single point must agree within 0.0001 kcal/mol.

### Find the molecular mechanics contact

The [rigid probe](disolig/water_models.py) retains the QM plane and bisector and uses its own bond lengths, angle, charges and Lennard-Jones parameters. Four-site models include a massless charge site. For each trial charge vector, only the heavy atom–O distance relaxes along the QM axis. The [radial calculation](disolig/water_fit.py) uses direct Coulomb and Lorentz–Berthelot 12–6 interactions without a cutoff. It brackets the lowest sampled well and solves for zero radial slope. A fitted minimum on the search boundary disqualifies the candidate.

### Fit and review the charges

DisoLig preserves the net formal charge, ties [equivalent atoms and selected resonance partners](disolig/charges.py) and limits changes to 0.25 e per atom. It minimizes the sum of two means.

- Across contacts, the error is `(ΔE / 1 kcal mol⁻¹)² + (Δr / 0.1 Å)²`. ΔE and Δr compare the MM and QM minima.
- Across ligand atoms, the restraint is `(Δq / 0.1 e)²`. Δq is the change from the starting charge.

These weights and bounds are DisoLig choices. The restraint matters especially when there are fewer measurements than independent charges. Every selected contact contributes to training.

DisoLig exports a candidate when the optimizer succeeds, the charge checks pass, the fitted MM minima are interior and the joint objective improves. Inspect **both** root-mean-square errors (RMSEs) and the residuals for each contact. Either error can increase while the joint objective decreases.

## Inspect the results

Paths are relative to the output directory. Each model has a separate folder under `water/`.

| File | Contents |
| --- | --- |
| `water/qm/request.json` and `water/qm/results.json` | QM inputs, energy histories, convergence checks and correction terms |
| `water/targets.json` and `water/contacts.xyz` | Validated QM targets and geometries, ligand atoms followed by O, H, H |
| `water/comparison.csv` | Initial and fitted energy and distance RMSEs by water model |
| `water/<model>/fit.json` | Objective, settings, warnings and fit status |
| `water/<model>/charges.csv` and `water/<model>/interactions.csv` | Charge changes by atom and residuals by contact |
| `water/<model>/charge_candidate.xml` | Isolated OpenMM ligand with updated charges and 1–4 electrostatics before bonded and torsion fitting |
| `water/<model>/charge_candidate.str` | CGenFF charge changes only. Subsequent XML candidates carry the bonded and torsion corrections. |
| `manifest.json` | Selected force field, water fits, torsion selection, warnings and the final parameter file path |

A water fit marked `review_required` passed the numerical checks. Before using the parameters in binding simulations, test independent water arrangements, ligand conformers, hydration and ligand–protein contacts with the intended protein, solvent and ions. The lowest training error on selected gas-phase contacts alone cannot establish which model is most accurate in solution.
