# DisoLig

**QM-guided ligand parameterization for molecular dynamics simulations of small molecule binding to intrinsically disordered proteins.**

DisoLig takes one small molecule as SMILES, SDF or MOL2 format. Select the protein force field you plan to use, and DisoLig chooses a ligand force field and water model for the fit. It prepares the isolated ligand. You supply the protein ensemble and assemble the simulation system separately.

[User guide](GUIDE.md) · [10074-G5 walkthrough](HELLER.md) · [Water models](WATER_MODELS.md) · [Benchmark](BENCHMARK.md) · [Verification](VERIFICATION.md)

## Try a preview

From a checkout of the repository, create a Python 3.12 environment. The preview below needs only the base package. It keeps the input protonation state and skips external parameter assignment and QM calculations.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
disolig --version
disolig --smiles 'CCO' --as-is --protein-ff a99sb-disp \
    --dry-run --out runs/ethanol
```

Open `runs/ethanol/manifest.json`. The status should be `planned`, with GAFF2 for the ligand and `a99sb-disp` for the water probe. Inspect `ligand.sdf`, `atoms.csv` and the proposed QM inputs before running a fit. Each invocation needs a new output directory.

For the default **pKasso prediction at pH 7.4**, install `python -m pip install '.[ph]'` and omit `--as-is`. Use `--ph` to change the pH. Prediction rebuilds the coordinates, even for a 3D input.

## Choose a force field

| Intended protein model | `--protein-ff` | Ligand | Water probe |
|---|---|---|---|
| a99SB-disp | `a99sb-disp` | GAFF2 | a99SB-disp |
| AMBER ff03w-sc | `ff03w-sc` | GAFF2 | TIP4P/2005 with ff03w-sc mixing |
| DES-Amber | `des-amber` or `des-amber-sf1.0` | GAFF2 | TIP4P-D |
| CHARMM36m | `charmm36m` | CGenFF | CHARMM-modified TIP3P |
| CHARMM22* | `charmm22-star` | CGenFF | CHARMM-modified TIP3P |

The [force field guide](GUIDE.md#choose-a-force-field) explains charge conventions and water overrides. To compare OPC and OPC3-B, add `--water-model opc --water-model opc3-b`. The first model supplies charges for subsequent fitting. For an OpenFF Sage starting model with fitted ESP charges, use `--ff openff` on its own.

With CGenFF, the default bonded fit targets explicitly penalized terms. To preview regularized fitting of all supported bonds and angles, run the following command.

```bash
disolig --smiles 'CCO' --as-is --protein-ff charmm22-star \
    --bonded-scope full --dry-run --out runs/ethanol-charmm
```

Use the resulting `cgenff/LIG.mol2` to obtain a matching CGenFF assignment. See the [CGenFF instructions](GUIDE.md#additive-cgenff) for importing a stream. GAFF2 and OpenFF already fit all supported bonds and angles when bonded fitting is enabled.

## Run a fit

Install the [external engines for your workflow](GUIDE.md#installation-on-another-machine) first. A default GAFF2 calculation requires AmberTools and Psi4 with D4 and geometric counterpoise support. The [OpenFF workflow](GUIDE.md#run-the-open-source-workflow) uses its own parameter assignment environment. To execute a preview, omit `--dry-run` and select a fresh `--out`.

1. Optimize the ligand in the gas phase at r²SCAN-3c.
2. Fit charges to the interaction energies and distances of accessible ligand–water contacts, when present.
3. Refine bond and angle parameters against the QM gradient and Hessian, with restraints toward the starting values.
4. Relax selected torsions every 15° and fit their energy profiles to ωB97M-V/def2-TZVPP single points.

The [protocol notes](HELLER.md) explain the adaptation of the 10074-G5 workflow and its limitations. Read `manifest.json` for the selected parameters, fit status and warnings. **Candidates require scientific review.** The [four-molecule pilot](BENCHMARK.md) evaluates isolated molecules in vacuum. It does not establish binding accuracy for disordered proteins.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite DisoLig. Record the version, chemical state, force field, water model and QM settings with your results.

DisoLig is distributed under the [MIT License](LICENSE). External software and parameter libraries have [separate terms](GUIDE.md#license) and are installed independently.
