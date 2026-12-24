# DisoLig

**QM-guided ligand parameterization for molecular dynamics simulations of small molecule binding to intrinsically disordered proteins.**

DisoLig takes one small molecule as SMILES, SDF or MOL2 format. Select the protein force field you plan to use, and DisoLig chooses a ligand force field and water model for the fit. It prepares the isolated ligand. You supply the protein ensemble and assemble the simulation system separately.

## Quick start

```bash
git clone https://github.com/liamkwak/DisoLig.git
cd DisoLig
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .

disolig --smiles 'CCO' --as-is --protein-ff a99sb-disp --dry-run --out runs/ethanol
```

This prepares ethanol for a GAFF2 fit with a99SB-disp water. It writes the structure to
`runs/ethanol/ligand.sdf` and the calculation plan to `runs/ethanol/manifest.json` without running QM.

`--as-is` keeps the input protonation state. To let pKasso predict it at pH 7.4, run
`python -m pip install '.[ph]'` and omit `--as-is`.

To run the fit, [install Psi4 and AmberTools](docs/usage.md#installation), remove `--dry-run` and choose a new output directory.

## Examples and methods

- [Parameterize 10074-G5 for CHARMM22*](docs/usage.md#10074-g5)
- [Choose a force field](docs/usage.md#force-fields) or [compare water models such as OPC and OPC3-B](docs/water.md)
- [Fit charges, bonds, angles and torsions](docs/methods.md)
- [Compare against GAFF2 and CGenFF](docs/benchmark.md)
