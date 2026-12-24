# Running DisoLig

## Installation

The [base installation](../README.md#quick-start) can prepare a structure with `--as-is` and preview a calculation. For [pKasso](https://github.com/bindresearch/pkasso), run `python -m pip install '.[ph]'` from the repository root or point `DISOLIG_PKASSO_PYTHON` at an interpreter with pKasso installed.

A full fit needs Psi4 and a source of ligand parameters.

| Ligand model | What to install |
| --- | --- |
| GAFF2 | [AmberTools](https://ambermd.org/tutorials/basic/tutorial4b/index.php) with `antechamber`, `parmchk2` and `tleap` on `PATH`. Set `AMBERHOME` to the installation directory. |
| CGenFF | A matching assignment stream or a local [CGenFF executable](https://kenno.org/pro/cgenff/), plus the [CHARMM base files](../disolig/ffparam.py) listed in `BASE_FILES`. |
| OpenFF Sage | OpenFF Toolkit, Interchange and the Sage parameters. |

The following commands create separate Python environments with micromamba. Run them from the checkout. For GAFF2 and CGenFF, you can skip the OpenFF environment.

```bash
micromamba create -y --override-channels -c conda-forge -p "$PWD/.psi4-env" \
  python=3.12 psi4=1.11 dftd4-python=4.3.1 gcp-correction=2.3.1 \
  'scipy>=1.14' 'libblas=*=*openblas'
export DISOLIG_PSI4_PYTHON="$PWD/.psi4-env/bin/python"
```

```bash
micromamba create -y --override-channels -c conda-forge -p "$PWD/.openff-env" \
  python=3.12 openff-toolkit-base=0.19.1 openff-interchange-base=0.5.5 \
  openff-forcefields=2026.11.0 rdkit openmm 'libblas=*=*openblas'
export DISOLIG_OPENFF_PYTHON="$PWD/.openff-env/bin/python"
```

Set the relevant `DISOLIG_*_PYTHON` variables again in a new shell. Psi4 uses one thread by default. Set `DISOLIG_QM_THREADS` to change it.

## Input and protonation

Give DisoLig one connected, closed-shell molecule with defined stereochemistry. Remove salts, isotope labels and atom maps. The molecule must contain carbon and may also contain H, N, O, F, P, S, Cl, Br or I.

```bash
disolig --smiles 'CC(=O)O' --ph 7.4 --expected-charge -1 --ff none --out runs/acetate
disolig --sdf ligand.sdf --as-is --dry-run --out runs/from-sdf
disolig --mol2 ligand.mol2 --as-is --dry-run --out runs/from-mol2
```

By default, pKasso uses MolGpKa at pH 7.4, including during `--dry-run`. DisoLig saves the predicted states in `protonation.json`, selects the most probable state and rebuilds its coordinates. It skips tautomer search. To test a particular tautomer or keep a supplied 3D pose as the starting geometry, use `--as-is`. Use `--expected-charge` to catch an unexpected net charge.

Supply one SDF record. For Tripos MOL2, use explicit hydrogens, consecutive IDs starting at 1, SYBYL types and bond orders `1`, `2`, `3`, `ar` or `am`. Specify ambiguous formal charges in `UNITY_ATOM_ATTR`. DisoLig ignores MOL2 partial charges. Convert GAFF-typed MOL2 files to SDF first.

## Force fields

`--protein-ff` selects both the ligand model and the water used to fit charges.

| `--protein-ff` | Ligand | Water |
| --- | --- | --- |
| `a99sb-disp` | GAFF2 | `a99sb-disp` |
| `ff03w-sc` | GAFF2 | `ff03w-sc` |
| `des-amber` or `des-amber-sf1.0` | GAFF2 | `tip4p-d` |
| `charmm36m` or `charmm22-star` | CGenFF | `charmm-tip3p` |

If you only know the family, use `--ff-family amber` or `--ff-family charmm`. To choose the ligand model directly, use `--ff gaff2` (default), `--ff cgenff` or `--ff openff`. Without a protein profile, GAFF2 and OpenFF use TIP3P and CGenFF uses CHARMM-modified TIP3P. You can [override the water model](water.md).

[DES-Amber](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/README.md) scales charged groups and ions by 0.9. DisoLig preserves the ligand's formal charge. Check this convention for charged ligands. The SF1.0 variant uses unscaled charges.

## 10074-G5

[Heller et al.](https://doi.org/10.1126/sciadv.abb5924) studied 10074-G5 binding to amyloid-β with CHARMM22\* and CGenFF. Start with the [neutral molecule](https://www.merckmillipore.com/GW/en/product/sigma/g3798) and generate the CGenFF input.

```bash
g5='[O-][N+](=O)c1ccc(Nc2ccccc2-c3ccccc3)c4nonc14'
disolig --smiles "$g5" --as-is --expected-charge 0 \
  --protein-ff charmm22-star --dry-run --out runs/g5-preview
```

Submit `runs/g5-preview/cgenff/LIG.mol2` to CGenFF. Save the returned stream as `LIG.str`, keeping residue `LIG`, atom names, order and penalty comments intact. Set `TOPPAR` to the directory containing the matching CHARMM base files. Reuse the prepared SDF to preserve atom numbering.

```bash
disolig --sdf runs/g5-preview/ligand.sdf --as-is --expected-charge 0 \
  --protein-ff charmm22-star --cgenff-stream LIG.str --toppar "$TOPPAR" \
  --out runs/g5
```

Omit `--cgenff-stream LIG.str` if CGenFF is installed locally. To see which terms the penalties select before starting QM, add `--dry-run` and use a fresh output directory. For a fit of all supported bonds and angles, add `--bonded-scope full`. This leaves torsion selection unchanged.

This example uses [different QM methods](methods.md#reference-calculations) from the paper. Expect the fitted parameters to differ.

## Output

Each run needs a new `--out` directory. Start with `manifest.json`. A dry run reports `planned`. After a single force field calculation, `parameters` gives the file DisoLig selected. If the torsion fit failed to improve the model, this field points to the preceding fit.

- `ligand.sdf` and `atoms.csv` give the structure and one-based atom indices. After optimization, `initial.sdf` holds the starting pose.
- GAFF2 and OpenFF write `ligand.top`, `atomtypes.itp`, `ligand.itp` and `ligand.gro` under `gromacs/`. Keep them together. `export.json` records the energy check. If `gmx` is available, DisoLig also runs `grompp`.
- CGenFF keeps the original assignment in `cgenff/LIG.str`. The water fit writes a stream with charge changes only. Bonded and torsion corrections are in the OpenMM XML files.

`review_required` means the candidate passed numerical checks. Inspect the [fit residuals](methods.md) and test independent conformations before using it in a protein simulation.

## Tests

```bash
python -m pip install '.[dev]'
python -m pytest -q -rs
ruff check .
ruff format --check .
mypy disolig tests scripts prepare_ligand.py
```

Pytest lists skipped integrations. Set `DISOLIG_TEST_TOPPAR` to your CHARMM base directory for the CGenFF template tests. The [CI workflow](../.github/workflows/ci.yml) also builds and checks the installed wheel.

## License

DisoLig uses the [MIT license](../LICENSE). External programs and parameter files have their own terms. When sharing modified [Sage parameters](https://doi.org/10.5281/zenodo.18228115), credit the Open Force Field Initiative, link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and describe the charge and bonded changes.
