# Verifying DisoLig

[Quick start](README.md) · [User guide](GUIDE.md) · [Benchmark](BENCHMARK.md)

## Test a checkout

From the root of the repository, use a fresh Python 3.12 environment. These commands run the same software checks as the [GitHub Actions workflow](.github/workflows/ci.yml).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]' build
ruff check disolig tests scripts prepare_ligand.py
ruff format --check disolig tests scripts prepare_ligand.py
mypy disolig tests scripts prepare_ligand.py
python -m pytest -q -rs
python -m build
```

The base suite checks chemical state handling, atom mapping, force field selection, numerical fits, parameter export and failure handling. Pytest lists skipped integrations with their reasons. A pass with synthetic fixtures alone gives no information about an external engine installation.

## Check optional integrations

Follow the [installation instructions](GUIDE.md#installation-on-another-machine) for the engines you use. Run `python -m pytest -q -rs` again with the relevant settings.

| Integration | What the tests need |
|---|---|
| [Protonation](tests/test_protonation.py) | The `ph` extra or `DISOLIG_PKASSO_PYTHON` pointing to a Python executable with pKasso |
| [AmberTools](tests/test_amber.py) | `antechamber`, `parmchk2` and `tleap` on `PATH`, with `AMBERHOME` set for your installation |
| [CGenFF templates](tests/test_cgenff_reference.py) | `DISOLIG_TEST_TOPPAR` pointing to a local CHARMM directory with all nine files listed in [`BASE_FILES`](disolig/ffparam.py) |
| [OpenFF](tests/test_openff.py) | The local `.openff-env` or `DISOLIG_OPENFF_PYTHON` |
| [Psi4](tests/test_psi4.py) | The local `.psi4-env` or `DISOLIG_PSI4_PYTHON` |
| [GROMACS](tests/test_gromacs.py) | `gmx` on `PATH` |

## Verify the installed package

After building, install the wheel in the active environment. Run the commands outside the checkout to ensure that Python uses the installed package.

```bash
python -m pip install --force-reinstall --no-deps dist/*.whl
python -m pip check
cd "$(mktemp -d)"
disolig --version
python -m disolig --help
disolig benchmark --help
disolig --smiles 'CCO' --as-is --protein-ff a99sb-disp --dry-run --out amber
disolig --smiles 'CCO' --as-is --protein-ff charmm22-star \
  --bonded-scope full --dry-run --out charmm
```

Both manifests should report the installed DisoLig version and `status` of `planned`. Check the following fields and files.

| Output | `force_field_selection.ligand_ff` | `water.selected` | File to inspect |
|---|---|---|---|
| `amber/` | `gaff2` | `a99sb-disp` | `gaff2/commands.json` |
| `charmm/` | `cgenff` | `charmm-tip3p` | `cgenff/LIG.mol2` |

Only the CGenFF preview should have `bonded.scope` set to `full`. These two previews skip protonation prediction, external assignment and QM calculations.

## Review a parameter set

For a real calculation, verify the chemical state, atom ordering and total charge. Inspect the selected water contacts, QM convergence, Hessian quality, parameter bounds, torsion coverage and fit residuals. Compare the candidate with its starting model on independent geometries. The [10074-G5 walkthrough](HELLER.md) explains how to inspect the outputs.

The [four-molecule benchmark](BENCHMARK.md) reports gas-phase tests of an earlier fitting protocol. Neither those tests nor the 10074-G5 walkthrough establish accuracy for ligand binding to an intrinsically disordered protein.
