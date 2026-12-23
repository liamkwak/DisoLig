# Rigid water probes in DisoLig

DisoLig uses one rigid water molecule at a time to [fit ligand charges](HELLER.md#water-geometry-and-charge-fitting)
to gas-phase interaction energies and distances. Choose the water parameters you intend to
use in MD. A probe comparison alone cannot establish the compatibility of the ligand, protein,
water and ions or predict a hydration free energy.

## Choose a probe

Use [`--protein-ff`](GUIDE.md#choose-a-force-field) to select the ligand force field and water
probe together. Without a named protein model, GAFF2 and OpenFF use `tip3p`, while CGenFF
uses `charmm-tip3p`. An explicit `--water-model` overrides the default probe. For example,
`--water-model a99sb-disp` selects only the water parameters, while `--protein-ff a99sb-disp`
also selects GAFF2.

To compare probes, repeat `--water-model` in the order you want. This preview requests
a99SB-disp water, OPC and OPC3-B for the same ligand.

```bash
disolig --smiles CO --as-is --protein-ff a99sb-disp \
  --water-model a99sb-disp --water-model opc --water-model opc3-b \
  --dry-run --out water-preview
```

Check `water.selected` and `water.probe_parameters` in `water-preview/manifest.json`.
To perform the fits, [install the required engines](GUIDE.md#installation-on-another-machine),
omit `--dry-run` and choose a fresh output directory. Each model gets a separate charge
vector fitted to the same quantum mechanics (QM) targets. **Only the first model supplies charges for further
fitting and the final ligand export.** Inspect `water/comparison.csv` and the [per-contact results](HELLER.md#inspect-the-results)
before choosing parameters.

## Parameters

The keys below match `--water-model` and the [model definitions](disolig/water_models.py).
O–H and O–M distances and Lennard-Jones σ are in Å. The H–O–H angle is in degrees,
charges are in elementary charges and ε is in kcal/mol. H entries apply to **each** hydrogen.
M is a massless charge site along the angle bisector from O toward the midpoint of the hydrogens.
Geometry values marked ≈ are rounded for display.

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

Only `charmm-tip3p` has hydrogen Lennard-Jones interactions, with σ(H) = 0.4000135244450124 Å
and ε(H) = 0.046 kcal/mol. All M sites and the remaining H sites have ε = 0. DisoLig sets their
unused σ to zero.

The [pair energy calculation](disolig/water_fit.py) includes all ligand–water charge pairs
and all ligand–water pairs with nonzero mixed ε. It excludes pairs within a water molecule.
The 12–6 Lennard-Jones energy is `4 ε [(σ/r)^12 − (σ/r)^6]`. Lorentz–Berthelot mixing
uses the arithmetic mean of the two σ values and the geometric mean of the two ε values.

For CGenFF with `charmm-tip3p`, DisoLig [checks the CHARMM parameter files](disolig/charmm_charges.py)
for ligand–OT and ligand–HT NBFIX overrides. The fit stops if an override changes the
intermolecular interaction from ordinary mixing.

## Pose and virtual sites

In [`disolig.water_models`](disolig/water_models.py), `MODELS[key].sites(water_xyz)` takes
three rows of QM coordinates in Å, ordered O, H1, H2. It returns the rigid coordinates in
the same order with M appended for a four-site model. The oxygen stays at its input position.
Normalizing each input O→H vector before computing their sum and difference preserves the
angle bisector, plane and H ordering even when the two QM bond lengths differ. The output uses
the model's fixed geometry. Coincident or collinear sites cannot define a pose.

The virtual site follows `M = O + w [(H1 − O) + (H2 − O)]`. The `a99sb-disp`, `tip4p-d`,
`tip4p-2005` and `ff03w-sc` probes use `w = 0.131937768`. OPC uses `w = 0.1477206094707121` and an angle of
1.8081424254418306 radians. A QM water geometry and a rigid probe can differ, so an interaction
energy residual can include a geometry contribution.

## TIP4P/2005 and ff03w-sc

Choose `tip4p-2005` for an unscaled [TIP4P/2005](https://pubmed.ncbi.nlm.nih.gov/16392929/)
interaction. Choose `ff03w-sc` for the ligand–water interaction produced by adding new
ligand atom types to the [published ff03w-sc](https://www.nature.com/articles/s41467-025-65603-4)
GROMACS topology. In the [authors’ forcefields.tar.xz archive](https://doi.org/10.5281/zenodo.17314994),
`amber03wsc.ff/tip4p2005s.itp` supplies the rigid geometry, charges and atom order
OW, HW1, HW2, MW. The oxygen type `OW_tip4p2005s` in `ffnonbonded.itp` has
σ = 0.315890 nm and ε = 0.93762658 kJ/mol. Its explicit oxygen–oxygen pair retains
the same σ and restores ε = 0.774898 kJ/mol for water–water interactions.

Under [GROMACS combination rule 2](https://manual.gromacs.org/2025.1/reference-manual/functions/nonbonded-interactions.html),
the mixed ε for each new ligand type scales by `sqrt(0.93762658 / 0.774898) = 1.1`.
This 10% increase follows from applying the published topology to unlisted ligand atom types.
The protein study does not establish its accuracy for GAFF2 ligands. Use the larger ε
only for mixing with ligand types in this probe. Water–water energies require the override.

## Sources and scope

- **a99SB-disp.** [Robustelli, Piana and Shaw](https://pubmed.ncbi.nlm.nih.gov/29735687/)
  describe the force field. Parameters follow [Robustelli's water.tip4pd-1.6 files](https://github.com/paulrobustelli/Force-Fields/tree/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Desmond/a99SBdisp_viparr-ff/water.tip4pd-1.6).
  In the [GROMACS water topology](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Gromacs_FFs/a99SBdisp.ff/a99SBdisp_water.itp)
  the correct oxygen type is `OW_tip4pd` in [ffnonbonded.itp](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Gromacs_FFs/a99SBdisp.ff/ffnonbonded.itp).
  The [author's README](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/README.md)
  specifies a99SB-disp water and c22 ions for this protein force field.
- **TIP4P-D.** [Piana and colleagues](https://pubmed.ncbi.nlm.nih.gov/25764013/) describe
  the original model. Values follow [Robustelli's water.tip4pd files](https://github.com/paulrobustelli/Force-Fields/tree/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Desmond/des-amber-SF1.0/water.tip4pd)
  with the [GROMACS water topology](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Gromacs_FFs/des-amber-SF1.0.ff/tip4pd.itp)
  and [OW parameters](https://github.com/paulrobustelli/Force-Fields/blob/25e729d64065aa4f5f61dc5e9036f8e6dd070a36/Gromacs_FFs/des-amber-SF1.0.ff/ffnonbonded.itp)
  as a cross-check. The latter file also contains a magnesium–water override outside the
  scope of these ligand probes. The author identifies the VIPARR files as personal implementations.
- **OPC.** [Izadi, Anandakrishnan and Onufriev](https://doi.org/10.1021/jz501780a)
  describe the four-site model. Geometry, charges, virtual weights and oxygen parameters follow
  [OpenMM 8.6.0 opc.xml](https://github.com/openmm/openmm/blob/8.6.0/wrappers/python/openmm/app/data/opc.xml).
- **OPC3-B.** The [three-site model](https://doi.org/10.1021/acs.jctc.3c00297) uses
  [AMBER's OP3 template](https://github.com/HFChenLab/OPC3-B/blob/bf5f3dabad55805db7b4ecd43f15aeef6525a5f6/leaprc.water.opc3b)
  for charges. The [authors’ parameters](https://github.com/HFChenLab/OPC3-B/blob/bf5f3dabad55805db7b4ecd43f15aeef6525a5f6/frcmod.opc3b)
  give O–H and H–H lengths of 0.978882 and 1.598507 Å and oxygen Rmin/2 of 1.781499 Å.
  Ligand–water mixing uses ε = 0.185188 kcal/mol. The OW–OW override of 0.163406 kcal/mol
  applies only between waters.
- **TIP3P variants.** The standard probe uses [OpenMM 8.6.0 tip3p.xml](https://github.com/openmm/openmm/blob/8.6.0/wrappers/python/openmm/app/data/tip3p.xml).
  The modified CHARMM probe uses the OT and HT terms in the separate LennardJonesForce section
  of [OpenMM 8.6.0 charmm36/water.xml](https://github.com/openmm/openmm/blob/8.6.0/wrappers/python/openmm/app/data/charmm36/water.xml).
  These per-site parameters omit pair-specific overrides such as NBFIX. Check the intended
  simulation topology for any such ligand–water terms.

OpenMM XML and GROMACS use nm and kJ/mol. Multiply lengths by 10 and divide energies by 4.184
to obtain Å and kcal/mol. The a99SB-disp and TIP4P-D probes use the VIPARR values directly in Å and kcal/mol.
The GROMACS files round the H–H constraint to 0.15139 nm and the oxygen well depths to
0.998989 and 0.9365507 kJ/mol, respectively. The [regression tests](tests/test_water_models.py)
check those rounded values and compare OPC and both TIP3P variants with OpenMM water dimer energies.
