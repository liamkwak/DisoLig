# DisoLig user guide

[Quick start](README.md) · [Installation](#installation-on-another-machine) · [Force fields](#choose-a-force-field) · [10074-G5 example](HELLER.md) · [Benchmark](BENCHMARK.md)

DisoLig prepares one small organic molecule from **SMILES, SDF or Tripos MOL2** for molecular dynamics. It parameterizes a single chemical state per run. Choose [AMBER with GAFF2 or CHARMM with CGenFF](#choose-a-force-field) by protein force field or family, or select OpenFF Sage directly. The default is GAFF2 with Psi4.

By default, DisoLig uses **pKasso at pH 7.4** to select the most probable protonation state and rebuild 3D coordinates, including during `--dry-run`. Use `--ph` to change the pH or `--as-is` to keep the input protonation state. These options are mutually exclusive.

```bash
disolig --smiles 'CCO' --dry-run --out runs/preview-ethanol
disolig --sdf ligand.sdf --ph 6.5 --dry-run --out runs/preview-sdf
disolig --mol2 ligand.mol2 --as-is --dry-run --out runs/preview-mol2
disolig --help
```

Quote an isomeric SMILES or supply one SDF record or Tripos MOL2 molecule. With `--as-is`, a 3D input supplies the starting coordinates. DisoLig generates a 3D pose for SMILES or 2D input. A preview writes `ligand.sdf`, `atoms.csv`, `manifest.json` and provisional QM requests in the output directory. To execute a previewed calculation, omit `--dry-run` and select a new `--out`.

The [MOL2 reader](disolig/mol2.py) expects explicit H atoms, sequential atom IDs starting at 1, organic SYBYL atom types and bond orders `1`, `2`, `3`, `ar` or `am`. Convert GAFF-typed files to SDF first. MOL2 partial charges do not enter the fit. A negatively charged O.3, S.3 or N.3 bonded exclusively to C.3 needs an explicit formal charge in `UNITY_ATOM_ATTR`. Check `input_atoms.csv` for the mapping to prepared indices. After a pH prediction, this mapping uses heavy atoms only and flags ambiguous matches.

## Fit charges to ligand–water contacts

The [default workflow adapts the method of Heller et al.](HELLER.md) to fit partial charges to **r²SCAN-3c interaction energies and distances**, refine bonds and angles against a Hessian and fit eligible torsions. Use `--protein-ff` to [select the ligand parameters and water model together](#choose-a-force-field).

To compare [water models](WATER_MODELS.md), repeat `--water-model`. Each model receives a separate charge fit to the same QM contacts. The first model supplies the charges used in further fitting.

```bash
disolig --smiles 'CO' --as-is \
  --water-model a99sb-disp --water-model opc --water-model opc3-b --water-model tip3p --water-model tip4p-d \
  --dry-run --out runs/preview-water
```

Use `--no-water-fit`, `--no-fit-bonded` and `--no-torsions` to skip individual stages. For example, `--no-fit-bonded --no-torsions` retains the water fit and skips the Hessian and scans.

## Default quantum protocol

1. Optimize the starting structure with **r²SCAN-3c**. The [Psi4 implementation](https://psicode.org/psi4manual/1.10.x/gcp.html) uses def2-mTZVPP, D4 and geometric counterpoise. DisoLig writes the starting pose to `initial.sdf` and uses the optimized coordinates in subsequent calculations.
2. Assign baseline charges from GAFF2/AM1-BCC, a CGenFF assignment or an OpenFF model with DisoLig ESP charges. OpenFF starts from HF/6-31G* by default. Use [higher-level ESPs](#fit-charges-with-psi4) or request additional conformers with `--esp-conformers`.
3. Refine the charges against optimized ligand–water contacts. When a ligand has no eligible hydrogen-bond donors or acceptors, the default workflow keeps its baseline charges.
4. [Fit bonds and angles](#fit-bonds-and-angles-with-psi4) to the gradient and Hessian at the optimized geometry. GAFF2 and OpenFF fit all supported bonds and angles. CGenFF defaults to terms with explicit positive penalties. Only CGenFF accepts `--bonded-scope full` to extend the fit to all supported terms.
5. Relax each selected torsion at r²SCAN-3c, then fit against **ωB97M-V/def2-TZVPP** single-point energies on the relaxed coordinates. The default of 24 grid points requires 24 optimizations and 24 single points per selected bond for each state. Preview the selection before starting expensive calculations.

The default water and Hessian fits apply to a single force field with Psi4 r²SCAN-3c. Choosing a different geometry level or engine, `--ff none`, `--ff both`, `--qm-opt`, `--skip-optimization` or a separate GAFF2 ESP comparison disables both defaults. `--ff none` alone performs structure preparation. `--qm-opt` requests free optimization without scanning. `--skip-optimization` omits free geometry optimization, including for additional ESP poses, and leaves constrained scans enabled. Use `--skip-optimization --no-torsions` for conventional GAFF2 or CGenFF assignment without QM.

## Run the open-source workflow

Choose `--ff openff` for [RDKit](https://www.rdkit.org/docs/Overview.html), pKasso with MolGpKa, [Psi4](https://github.com/psi4/psi4), DisoLig’s own fitters, [OpenFF](https://github.com/openforcefield/openff-toolkit) and [OpenMM](https://docs.openmm.org/latest/userguide/library/01_introduction.html#license). This branch needs no AmberTools, CGenFF, FFParam or ORCA installation. Choose it explicitly to use Sage in place of the default GAFF2 assignment.

From the project directory, use a new output directory for each calculation.

```bash
disolig --smiles 'CC(=O)O' --expected-charge -1 --ff openff --out runs/my-acetate
disolig --smiles 'CCO' --as-is --ff openff --conformers 40 \
  --esp-conformers 3 --dry-run --out runs/my-ethanol-plan
disolig --help
```

## Inspect the ligand output

Open `manifest.json` first. Check the selected SMILES, charge, alternatives, geometry source and warnings. For a completed single force field run, `parameters` identifies the selected file. Candidates that pass the numerical checks still carry `review_required`. If the torsion fit is rejected, DisoLig selects the preceding model.

For a single GAFF2 or OpenFF model, DisoLig [exports the isolated ligand](disolig/gromacs.py) to `gromacs/` under the output directory. Keep `ligand.top`, `atomtypes.itp`, `ligand.itp` and `ligand.gro` together. Check `gromacs/export.json` for the OpenMM energy comparison after reading the topology back. When `gmx` is on PATH or supplied with `--gmx`, DisoLig also runs [grompp](https://manual.gromacs.org/2025.1/onlinehelp/gmx-grompp.html) and writes `gromacs/grompp.log` and `gromacs/check.tpr` for verification.

CGenFF keeps its native files in `cgenff/`. The [water charge stream](HELLER.md#inspect-the-results) contains charge updates only. Bonded and torsion corrections reside in the corresponding OpenMM XML candidates.

## Choose the chemical state

| Option | Behavior |
| --- | --- |
| No state flag | Use pKasso at pH 7.4 with MolGpKa, save the reported microstates to `protonation.json`, and prepare the state with the highest predicted probability. Regenerate 3D coordinates even for a 3D input. |
| `--ph PH` | Run the same prediction at the specified pH (0 through 14). |
| `--as-is` | Bypass pKasso and retain the specified protonation state. Use supplied 3D coordinates as the starting pose. Generate coordinates for SMILES or 2D input. |
| `--expected-charge Q` | Stop before parameter assignment if the selected state differs from integer charge Q. |
| `--ff none` | Prepare only the structure, plus any requested QM reference. |
| `--dry-run` | Perform state selection and 3D preparation, inspect any supplied stream, and write calculation inputs. Skip external parameter assignment, quantum calculations, fitting and system building. |

[pKasso](https://github.com/bindresearch/pkasso) estimates solution populations. Its [authors describe limitations](https://bindresearch.org/news/taking-charge-making-protonation-state-prediction-accessible-with-pkasso/) for protein binding and quantitative microstate populations. DisoLig disables tautomer search. Review other plausible tautomers and binding-site states individually with `--as-is`. Use a separate directory per state.

The current scope is an unlabeled, connected, closed-shell organic molecule containing C and any of H, N, O, F, P, S, Cl, Br or I. Resolve disconnected salts, atom-map labels and unspecified stereochemistry before running. The supported elements do not guarantee available parameters. The code rejects open-shell radicals and assumes multiplicity 1.

For generated geometries, [RDKit ETKDGv3](https://www.rdkit.org/docs/RDKit_Book.html#conformer-generation) starts up to 20 conformers by default. DisoLig keeps the lowest MMFF94s energy among converged conformers after RMSD pruning. This is a starting geometry. `--conformers` and `--seed` control that search. The coordinate checks look for nonfinite values, gross bond changes, clashes and inversion of specified stereochemistry.

## Choose a force field

Use `--protein-ff` to select the ligand force field and water probe for an intended protein force field. If only the family is known, `--ff-family amber` selects GAFF2 and `--ff-family charmm` selects additive CGenFF. Use `--ff` to specify the ligand model directly. Contradictory choices stop before any QM work.

| Protein target | `--protein-ff` | Family | Ligand | Default water probe |
| --- | --- | --- | --- | --- |
| AMBER ff03w-sc | `ff03w-sc` | AMBER | GAFF2 | `ff03w-sc` with the published TIP4P/2005 mixing parameters |
| a99SB-disp | `a99sb-disp` | AMBER | GAFF2 | `a99sb-disp` |
| DES-Amber | `des-amber` | AMBER | GAFF2 | `tip4p-d` |
| DES-Amber with unscaled charges | `des-amber-sf1.0` | AMBER | GAFF2 | `tip4p-d` |
| CHARMM36m | `charmm36m` | CHARMM | CGenFF | `charmm-tip3p` |
| CHARMM22* | `charmm22-star` or `'CHARMM22*'` | CHARMM | CGenFF | `charmm-tip3p` |

```bash
disolig --smiles 'CCO' --as-is --ff-family amber --dry-run --out runs/amber-preview
disolig --smiles 'CCO' --as-is --protein-ff a99sb-disp \
  --dry-run --out runs/disp-preview
disolig --smiles 'CCO' --as-is --protein-ff charmm22-star \
  --dry-run --out runs/charmm-preview
```

All names are case-insensitive. Quote an asterisk in a shell or use `charmm22-star`. Inspect `force_field_selection` in `manifest.json` after choosing a family or protein force field. Without a named protein force field, GAFF2 and OpenFF default to standard TIP3P and CGenFF defaults to CHARMM-modified TIP3P. Explicit `--water-model` flags override these defaults. Choosing a probe alone does not imply a protein family.

These choices guide ligand preparation. Validate the resulting protein–ligand combination independently.

- The [ff03w-sc study](https://www.nature.com/articles/s41467-025-65603-4) and [authors’ files](https://doi.org/10.5281/zenodo.17314994) motivate a distinct probe. Their GROMACS oxygen type increases the mixed well depth by 10% for new ligand atom types, with an explicit water–water exception. See [the mixing calculation](WATER_MODELS.md#tip4p2005-and-ff03w-sc) for the distinction from plain `tip4p-2005`.
- The [a99SB-disp and DES-Amber parameter notes](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/README.md) specify different waters and ions. DES-Amber scales charges on charged groups and ions by 0.9. DisoLig preserves the formal ligand charge. Check that this convention suits the intended simulation. Select SF1.0 for the unscaled variant.
- [CHARMM36m](https://pmc.ncbi.nlm.nih.gov/articles/PMC5199616/) and the [Heller CHARMM22* example](https://doi.org/10.1126/sciadv.abb5924) inform the CHARMM defaults. Conventional CHARMM-modified TIP3P is DisoLig's choice for both. Heller et al. name TIP3P without specifying the hydrogen Lennard-Jones parameters in the supplementary protocol.

### OpenFF Sage with DisoLig ESP starting charges

The [OpenFF adapter](disolig/openff.py) reads the Open Force Field Initiative’s [unconstrained Sage 2.3.0 parameters](https://github.com/openforcefield/openff-forcefields/releases/tag/2026.01.0). It replaces the default AshGC charge assignment in memory with the fitted ESP charges. It uses the RDKit backend in [OpenFF Toolkit](https://github.com/openforcefield/openff-toolkit) and [Interchange](https://github.com/openforcefield/openff-interchange) to build `openff/system.xml`. This research variant requires independent validation. Its charge model differs from the one used to develop Sage 2.3.0.

The adapter checks molecular identity, coordinates, atom order, masses, bonds, per-atom charges, electrostatic exclusions and scaled 1–4 products after reading the serialized XML. Keep `openff/openff.json` alongside the XML for parameter provenance, attribution and the charge modification. Use `ligand.sdf` for the corresponding structure. The original ESP-charged system stays in place if a later fit writes a separate candidate.

### GAFF2 with AM1-BCC starting charges

`--ff gaff2` is the default. [AmberTools](https://ambermd.org/tutorials/basic/tutorial4b/index.php) runs Antechamber, parmchk2 and LEaP. The [adapter](disolig/amber.py) requests GAFF2 explicitly at every stage. It checks the AM1 convergence log, rejects flagged missing parameters and reads the topology and restart with OpenMM. It compares atom identities, order, bond graph, coordinates, partial charges and net charge.

DisoLig saves the raw MOL2 and distributes small residual charge equally across all atoms. The default maximum residual is the smaller of 0.005 e total and 0.0005 e per atom times the atom count. Larger discrepancies stop the run. These are local software thresholds. The final topology must be within 0.0001 e of the selected charge. See `charge_normalization`, `ligand.raw.mol2`, `ligand.mol2`, `ligand.frcmod` and `tleap.log` under the GAFF2 results.

### Additive CGenFF

```bash
disolig --smiles 'CCO' --as-is --ff cgenff --dry-run --out runs/preview
disolig --sdf runs/preview/ligand.sdf --as-is --ff cgenff \
  --cgenff-stream /path/to/LIG.str --toppar /path/to/toppar --out runs/charmm
```

The preview creates `cgenff/LIG.mol2` and `cgenff/FFParam.md`. Obtain an assignment for **that specific molecule**. A local [CGenFF executable](https://docs.silcsbio.com/2026/cgenff/usage.html) runs when `--cgenff-stream` is omitted. An imported stream must contain one residue named LIG with the generated atom names and order, matching elements, bond connectivity and total charge. These checks cannot prove that a supplied stream belongs to the requested stereoisomer or bond-order pattern. Compare the original submission too.

Inspect the charge and parameter penalties. The [CGenFF developer’s guidance](https://kenno.org/pro/cgenff/program.php) calls for basic validation at 10–50 and more extensive assessment above 50. `--ff both` keeps force fields, charges, and fitted candidates in separate directories.

The default CGenFF fit requires `--toppar`. For a checked assignment alone, use `--skip-optimization --no-torsions` and omit `--toppar`. With `--toppar`, [ParmEd](https://github.com/ParmEd/ParmEd) generates a ligand PSF or you can supply a matching `--psf`. The [CHARMM adapter](disolig/ffparam.py) checks PSF terms and masses and reads the base files listed in `BASE_FILES`. Supply one directory with matching protein, nucleic acid, carbohydrate and CGenFF topology and parameter files plus `toppar_water_ions.str`. The MM path currently supports unpatched additive ligands without virtual sites, Drude particles or CMAP. Recognized halogen lone pairs can be inspected in a stream but cannot enter the current CHARMM energy calculation.

The default `--charmm-engine openmm` builds the MM system directly. To request the experimental FFParam adapter, use `--charmm-engine ffparam` and set `DISOLIG_FFPARAM_PYTHON` to the absolute Python executable in an FFParam environment. It targets the 1.2.0 `OmmCalc` interface, exports the additive system and verifies it in OpenMM. DisoLig handles quantum energies and regression independently. The [documented FFParam workflow](https://ffparam.silcsbio.com/manual/workflow.html) provides Gaussian and Psi4 QM interfaces. Native FFParam fitting and direct ORCA import into its GUI have not been established here.

## Fit charges with Psi4

Select the QM density used to calculate the electrostatic potential independently of the geometry and torsion settings. Supplying `--esp-level` enables charge fitting. Use `--ff none` for a charge table alone or `--ff openff` for a Sage model initialized with the fitted charges.

| `--esp-level` | Gas-phase density | Use |
| --- | --- | --- |
| `hf-6-31g-star` | HF/6-31G* | Existing charge fit default and comparison protocol |
| `wb97m-v-def2-tzvpp` | ωB97M-V/def2-TZVPP | Use the same level as the default torsion single points |
| `wb97m-v-def2-tzvppd` | ωB97M-V/def2-TZVPPD | Add [diffuse functions](https://basissets.turbomole.org/def2-tzvppd/), an option to test for anions |

```bash
disolig --smiles 'CCO' --as-is --ff openff --esp-conformers 3 --conformers 40 \
  --esp-level wb97m-v-def2-tzvpp --no-water-fit --no-fit-bonded --no-torsions --out runs/ethanol-dft
disolig --smiles 'CC(=O)[O-]' --as-is --ff openff --expected-charge -1 \
  --esp-level wb97m-v-def2-tzvppd --no-water-fit --no-fit-bonded --no-torsions --out runs/acetate-dft
```

These examples isolate the ESP fit. Omit all three skip flags to refine these starting charges against water contacts and fit bonded terms and torsions. For each [ωB97M-V](https://pubmed.ncbi.nlm.nih.gov/27276948/) calculation the worker checks the functional, orbital basis and nonzero VV10 term before evaluating the ESP. Inspect `density_method` and `vv10_hartree` for every frame in `psi4/esp/results.json`. The same constrained ridge solver fits all levels. Each conformer of a given state contributes equally to a shared charge vector.

Compare alternative charges against a common reference on geometries outside training. Errors against different QM targets alone cannot rank the methods for MD. For aqueous use, evaluate hydration and ligand–water interactions with the intended nonbonded parameters and water model. The [RESP2 study](https://www.nature.com/articles/s42004-020-0291-4) illustrates the dependence of condensed-phase performance on charge polarization and Lennard-Jones fitting. DisoLig's higher-level options use gas-phase densities and no solvent mixing.

### Standalone and GAFF2 fits

```bash
disolig --smiles 'CCO' --as-is --ff none --fit-charges --out runs/esp-only
disolig --smiles 'CC[NH3+]' --as-is --ff gaff2 --fit-charges --out runs/gaff2-esp
```

`--ff openff` always fits charges. For a charge table alone use `--ff none --fit-charges`. With `--ff gaff2 --fit-charges`, DisoLig compares against AM1-BCC and exports a separate `gaff2/charge_candidate.xml` only when reserved ESP error decreases and [charge and OpenMM checks](disolig/charge_system.py) pass. This GAFF2 comparison runs separately from water, Hessian and torsion fitting. To combine ESP charges with these refinements, use `--ff openff`. The ESP option is unavailable for CGenFF or ORCA.

The [Psi4 worker](disolig/psi_worker.py) evaluates a gas-phase [ESP](https://psicode.org/psi4manual/master/api/psi4.core.ESPPropCalc.html) on each selected conformer with translation and reorientation disabled. It converts the atom and grid coordinates from Å to bohr using Psi4’s own conversion constant. The ESP default is HF/6-31G*. Use `--esp-level pbe0-def2-svp` to request PBE0/def2-SVP. `--qm-level` controls the free optimization, relaxed scans and Hessian independently of the ESP level. HF/3-21G is available for software tests.

The [charge fitter](disolig/charges.py) minimizes mean squared ESP error plus 10⁻⁶ times mean squared atomic charge, in atomic units. It solves in a subspace with the required total charge, tying graph-equivalent atoms and selected resonance partners. This is a custom quadratic restraint, distinct from the RESP protocol. Inspect the reported equivalence groups. Training points lie on exposed shells at 1.4, 1.6 and 1.8 times RDKit van der Waals radii. A separately rotated 1.7 shell tests the same conformers and densities. This grid test cannot establish transferability to unseen conformers or environments.

### Multi-conformer ESP fitting

`--esp-conformers N` requests exactly N training poses. The default is one. Values above one imply charge fitting. The [selector](disolig/conformers.py) starts with the prepared pose, then orders additional converged MMFF94s conformers by energy. It accepts a candidate if its [symmetry-aware all-atom RMSD](https://www.rdkit.org/docs/source/rdkit.Chem.rdMolAlign.html#rdkit.Chem.rdMolAlign.GetBestRMS) exceeds 0.25 Å from every retained pose, considering up to 10,000 mappings. Additional poses undergo free optimization in `psi4/esp_opt` by default. A second distance check rejects duplicate minima. Explicit hydrogens allow hydroxyl rotamers to differ. If too few poses qualify, increase the trial count with `--conformers` or request fewer poses. The program stops instead of duplicating poses.

The [ensemble solver](disolig/ensemble.py) assigns each conformer an equal weight. Within one conformer, every training point has the same weight. The objective averages the conformer mean squared errors before adding the single restraint on the shared charge vector. The solution preserves the molecular charge and atom equivalences. No Boltzmann populations are assumed. In multi-conformer runs `conformers.sdf` shows the selected structures, `fit.json` includes each conformer’s diagnostics, and `request.json` contains full-precision coordinates, grids and masks.

| File under `psi4/esp/` | Contents |
| --- | --- |
| `request.json`, `results.json` | Original coordinates, grid, point split, energy, potential and engine metadata |
| `charges.csv` | One-based atom indices, equivalence groups, formal and fitted charges in e, optional AM1-BCC baseline |
| `esp_predictions.csv` | Reference, predicted potential and residual per point in Hartree/e |
| `fit.json` | Fit settings, counts, net charge, condition number, training and held-out errors |
| `worker.log`, `psi4.out` | Process and quantum calculation logs |

## Fit bonds and angles with Psi4

For CGenFF, `--bonded-scope penalized` is the default. Choose `--bonded-scope full` with Hessian fitting enabled to let every supported covalent bond and harmonic angle move under a restraint toward its starting parameters. Both settings use the same QM calculation and automatic torsion selection. GAFF2 and OpenFF already fit all supported terms and do not use this option.

```bash
disolig --sdf ligand.sdf --as-is --protein-ff charmm22-star \
  --cgenff-stream LIG.str --toppar /path/to/toppar --bonded-scope full \
  --dry-run --out runs/full-preview
```

Full mode shares parameters between symmetry-equivalent terms and recognizes equivalent resonance terminals, such as the two oxygens of a nitro group, when their starting parameters match. Urey–Bradley springs stay fixed. Check `cgenff/bonded/fit.json` for the number of variables, equivalence groups, fixed springs and bounds reached. Inspect changes in `parameters.csv`. Both gradient and Hessian errors must decrease and an OpenMM smoke test must pass for a candidate to be written.

The [comparison code](disolig/compare_bonded.py) scores original CGenFF, penalized and full models using previously validated derivatives. A bonded control fixes the original charges and torsions. A complete comparison shares one water fit between both refinements and refits their torsions separately. The [scorer](disolig/bonded_benchmark.py) compares the resulting XML models at a common QM geometry, after independent minimization and on the same held-out scan angles. Residuals at the fitted QM minimum alone cannot establish transferability.

An OpenFF example with the original ESP charges follows.

```bash
disolig --smiles 'CCCO' --as-is --ff openff --conformers 40 \
  --esp-conformers 3 --no-water-fit --no-torsions --out runs/propanol-fit
```

The default Hessian calculation starts with an unconstrained gas-phase optimization using [OptKing](https://psicode.org/psi4manual/master/optking.html), followed by the [gradient](https://psicode.org/psi4manual/master/api/psi4.driver.gradient.html) and unweighted [Cartesian Hessian](https://psicode.org/psi4manual/master/api/psi4.driver.hessian.html) at the returned geometry. DisoLig uses central differences of r²SCAN-3c gradients at ±0.003 bohr in each Cartesian coordinate, with 175 radial and 1454 spherical DFT grid points. It checks the largest asymmetry against 0.0001 Hartree/bohr² before symmetrizing. This requires six displaced gradient evaluations per atom. Use `--no-fit-bonded` to omit this calculation. At other supported Psi4 geometry levels, explicitly request `--fit-bonded` for analytic second derivatives. The separate comparison pilot used HF/6-31G*. One geometry supplies the Hessian even for a multi-conformer ESP fit. The default bonded fit uses [water-refined charges](HELLER.md) when available. The example above uses the original ESP charges.

The [stationary point checks](disolig/curvature.py) reject nonfinite or asymmetric Hessians, linear molecules, gradient components above 5 × 10⁻⁵ Hartree/bohr, and internal eigenvalues at or below 10⁻⁷ Hartree/bohr² after projecting out rigid translation and rotation. These are numerical screening criteria. The eigenvalues describe Cartesian curvature and have no mass weighting.

The [fitter](disolig/bonded.py) evaluates the complete MM gradient and uses central force differences at ±0.0001 Å for the MM Hessian. This retains the existing nonbonded and torsional contributions. For each [harmonic term](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html) of stiffness k and equilibrium value q₀, the fit sets k′ = k(1 + a) and q₀′ = q₀ + b/(1 + a). This makes the gradient and Hessian changes linear in a and b. Equivalent terms with identical baseline parameters share one update. The fit uses Å, radians and kcal/mol. The gradient residual is divided by 0.05 Å before combining it with Hessian residuals. The ridge weight is 0.01 on normalized response columns. Bounds are |a| ≤ 0.5 and |b| ≤ 0.025 Å or 2.5°. The bound on b is distinct from the resulting equilibrium shift. Near-linear angles are unsupported.

* `psi4/hessian/opt.sdf` and `results.json` contain the optimized geometry and raw quantum derivatives.
* `openff/bonded/parameters.csv` lists original and fitted equilibrium values and force constants. `fit.json` records training errors, bound hits and checks. The corresponding GAFF2 files use the `gaff2/` directory.
* `bonded/candidate.xml` is exported after both training errors decrease and XML consistency and vacuum checks pass. Its status is `review_required`. For selected torsions, this candidate becomes the torsion baseline. A rejected bonded fit stops a requested combined torsion fit.

## Examine a torsion

Automatic scans cover eligible acyclic single bonds in OpenFF and GAFF2. For CGenFF, [explicit positive penalties](disolig/penalties.py) guide selection. A CGenFF preview without an assignment stream leaves this selection pending. The [selector](disolig/refinement.py) lists included quartets and excluded bonds with reasons. For multiple profiles the [joint fit](disolig/joint.py) uses every selected angle at every QM geometry, separate offsets per profile and a shared correction for each quartet. The fit rejects any increase in held-out error for an individual profile. Its scan files live under `torsions/scan-NN/` and the joint fit exports a single energy table.

Use `atoms.csv` from a preview to identify the **one-based indices in the prepared structure**, including hydrogen atoms. To reuse that order, pass the prepared SDF with `--as-is`. The example scans ethanol’s C–C–O–H torsion.

```bash
disolig --sdf runs/preview/ligand.sdf --as-is --ff gaff2 \
  --torsion 1 2 3 9 --points 24 --out runs/gaff2-psi4
```

The default [Psi4 adapter](disolig/psi_backend.py) starts each angle independently from a copy of the prepared pose. [OptKing](https://psicode.org/psi4manual/master/optking.html) freezes that dihedral during relaxation. DisoLig recomputes a single-point energy at each returned geometry, checks the atom sequence and geometry, and requires every measured angle to be within 0.5° of its target modulo 360°. See `psi4/scan/scan.xyz` and `psi4/scan/results.json`. The [second level](https://psicode.org/psi4manual/master/dft_byfunctional.html) uses Psi4 ωB97M-V/def2-TZVPP with VV10. See `psi4/single_points/energies.csv` for both sets of energies. `--torsion-level geometry` explicitly reuses the relaxed profile energies. A single starting pose per angle can miss other local minima.

The optional [ORCA adapter](disolig/qm.py) (`--qm-engine orca`) uses a serial [relaxed scan](https://www.faccts.de/docs/orca/6.0/manual/contents/typical/optimizations.html) in the gas phase. It converts indices to zero-based ORCA notation, checks convergence at each point and compares the energy table, XYZ frames and measured angles. The ORCA default level is r²SCAN-3c. High-level torsion single points still use Psi4 unless you choose `--torsion-level geometry`. `--qm-level hf-3-21g` is a software check. Use `--qm-opt` instead of `--torsion` for a separate optimized structure in `orca/opt.sdf`. Optimization by itself does not refit parameters or establish a vibrational minimum.

Each scan covers one acyclic single bond at 24 unique angles on [−180°, 180°) by default. The [fitter](disolig/mechanics.py) evaluates the complete MM potential on each **fixed QM geometry**. For a single quartet with distinct terminals, it fits a constant offset and three cosine coefficients to QM minus MM energies, with a ridge penalty of 0.01 on the coefficients. Requested angles with absolute value below 45° are excluded from training and offset estimation. This tests interpolation on the same scan. Neighboring geometries are correlated.

For supported equivalent heavy terminals at trigonal centers, the [joint fit](disolig/joint.py) shares harmonics 2 and 4 across equivalent quartets. It reserves points within 22.5° of 0° or 180° for evaluation, keeping symmetry-related points together.

| File in each `fit/` directory | How to use it |
| --- | --- |
| Single scan with distinct terminals, `profile.png`, `energies.csv` | Compare aligned energies and see the angles kept out of training. Energy zero is the first QM point. |
| `fit.json` | Read baseline and corrected errors, periodicities, phases, force constants and the decision. |
| `candidate.xml` | A ligand-only OpenMM System, exported only when held-out RMSE decreases and the numerical checks pass. It includes the original system **plus** the correction for the selected torsions. |

The implementation uses [OpenMM periodic torsions](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#periodictorsionforce) and verifies the serialized energy change against the fitted curve. It leaves the original Amber and CHARMM parameters in place. The correction is ligand-specific. Lennard-Jones parameters come from the selected force field. The Hessian fit modifies only harmonic bonds and angles.

Every built system undergoes a vacuum minimization and 20 Verlet steps at 0.5 fs. This checks numerical behavior. Before applying a correction to research simulations, compare against independent conformations, other relevant torsions and properties that matter for the target environment. A lower error on a single scan can reflect compensation for errors elsewhere.

## Compare DisoLig with GAFF2 and CGenFF

The [benchmark command](disolig/benchmark.py) needs the Psi4 and OpenFF interpreters, AmberTools, and a local directory containing the nine [CHARMM base files](disolig/ffparam.py) with matching CGenFF parameter and topology versions. The reference builder reads [native residue templates](disolig/cgenff_reference.py) from those files. It checks connectivity and all equivalent atom mappings for invariant charges and types. It does not invoke the CGenFF assignment program. The benchmark uses four fixed neutral molecules, ethanol, 1-propanol, methoxyethane and n-butane.

```bash
disolig benchmark --toppar "$TOPPAR" --out runs/comparison
disolig benchmark --toppar "$TOPPAR" --references runs/comparison/qm --out runs/rescored
python -m scripts.plot_benchmark runs/comparison runs/comparison/overview.png
```

Run these commands from the repository root. The first command generates the [Psi4 panel](disolig/benchmark_data.py) locally. The second reuses its hash-checked reference files. Set `TOPPAR` to the directory containing `top_all36_cgenff.rtf` and the other base files. For the native template integration tests, export `DISOLIG_TEST_TOPPAR="$TOPPAR"`.

The five models are GAFF2/AM1-BCC, native CGenFF, Sage with one ESP conformer (`single`), Sage with three ESP conformers (`multi`), and the latter with bonds and angles refitted (`DisoLig`). Each uses the same 12 test geometries per molecule. Six apply three opposite pairs of Cartesian perturbations with translations and rotations removed and 0.015 Å RMS per component. Six rotate one torsion to ±25°, ±110° and ±140° without relaxing the remaining coordinates. This separate benchmark omits water fitting and leaves torsion parameters unchanged.

Read `summary.csv` for [aggregate errors](disolig/scoring.py), `scores.csv` for the per-molecule results and `frames.csv` for each evaluation. All scoring uses vacuum single points at the same geometries. Relative energy RMSE uses all 15 unordered energy differences within each set of six. Force RMSE uses Cartesian components, with the force equal to the negative gradient. ESP RMSE uses the separate 1.7 shell on each test geometry, with equal weight per geometry. Aggregate RMSE is the square root of equally weighted mean squared errors across molecules and subsets. This is a pilot against HF/6-31G* on fitted molecules. It cannot establish independent chemical or condensed-phase accuracy.

## Installation on another machine

From the root of a source checkout, create a Python 3.12 environment. The following installation includes pKasso and development tools. Omit the `dev` extra for routine use. For a preview with `--as-is`, the base installation is sufficient.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[ph,dev]'
disolig --help
```

The source launcher `./prepare_ligand.py` detects project-local `.venv`, `.psi4-env` and `.openff-env` environments. To recreate the two external interpreters with the tested main package versions, run these commands from the project root with micromamba installed. The installed `disolig` command can use the same interpreters through the exports below.

```bash
micromamba create -y --override-channels -c conda-forge -p "$PWD/.psi4-env" \
  python=3.12 psi4=1.11 dftd4-python=4.3.1 gcp-correction=2.3.1 'scipy>=1.14' 'libblas=*=*openblas'
micromamba create -y --override-channels -c conda-forge -p "$PWD/.openff-env" \
  python=3.12 openff-toolkit-base=0.19.1 openff-interchange-base=0.5.5 \
  openff-forcefields=2026.11.0 rdkit openmm 'libblas=*=*openblas'
export DISOLIG_PSI4_PYTHON="$PWD/.psi4-env/bin/python"
export DISOLIG_OPENFF_PYTHON="$PWD/.openff-env/bin/python"
```

With no override or project environment the workers try DisoLig’s own Python. Each Psi4 process requests 1 GB memory and uses one thread by default. Set `DISOLIG_QM_THREADS` to change the thread count. Both workers use local files and fail the job if a requested component is missing. The open workflow uses the base OpenFF packages. A standalone Psi4 fit needs no OpenFF environment.

Default runs and custom pH predictions require pKasso. Install the `ph` extra as shown above or set `DISOLIG_PKASSO_PYTHON` to an existing Python interpreter with pKasso. Runs with `--as-is` do not require pKasso. Set `AMBERHOME` to the AmberTools installation prefix, and put its `bin` directory on `PATH` for the AmberTools integration tests.

External programs and parameter files are separate installations. Put [ORCA](https://www.faccts.de/orca/) and the [CGenFF binary](https://kenno.org/pro/cgenff/) on `PATH` for their respective calculations. CGenFF can also be found via `SILCSBIODIR`. Obtain [FFParam](https://ffparam.silcsbio.com/about.php) from its distributors. These tools have distinct access and licensing terms. The package does not bundle them or upload structures to external services.

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check disolig tests scripts prepare_ligand.py
.venv/bin/ruff format --check disolig tests scripts prepare_ligand.py
.venv/bin/mypy disolig tests scripts prepare_ligand.py
```

Tests requiring external packages skip when the corresponding installations are unavailable. ORCA output checks use synthetic fixtures in the test suite. See [verification and testing](VERIFICATION.md) for the checks that can run without external engines. Release archives omit private calculation outputs and external installations.

## License

DisoLig’s original code and documentation are available under the [MIT License](LICENSE). Include the copyright and permission notices when sharing copies or substantial portions of the software.

The [Psi4 code](https://github.com/psi4/psi4#license) is LGPL-3.0. [pKasso](https://github.com/bindresearch/pkasso) and [MolGpKa](https://github.com/Xundrug/MolGpKa/blob/master/LICENSE.md) use MIT. This workflow requests MolGpKa only. pKasso documents separate noncommercial terms for the optional Uni-pKa model. The Open Force Field Initiative distributes [Sage parameters under CC BY 4.0](https://github.com/openforcefield/openff-forcefields). When sharing derived parameters, credit the Initiative, link the [Sage release](https://doi.org/10.5281/zenodo.18228115) and [license](https://creativecommons.org/licenses/by/4.0/), and describe the ESP substitution and any bonded or torsion corrections. Include the relevant fit records.

Third-party programs, force field files and calculation data remain subject to their own terms. Check the applicable agreements before redistributing parameters or other results, especially those derived from [ORCA calculations](https://orcaforum.kofo.mpg.de/app.php/privacypolicy/policy).
