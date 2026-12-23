import csv
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from disolig.geometry import prepare, read_input
from disolig.mol2 import map_source, read_mol2

_CHIRAL = """@<TRIPOS>MOLECULE
Chiral ammonium
8 7 0 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
1 N1   0.754256 -0.022759  0.017734 N.4 1 LIG -0.42
2 C1  -0.689269 -0.033080  0.126446 C.3 1 LIG  0.55
3 F1  -1.094213 -1.228263 -0.338246 F   1 LIG -0.20
4 CL1 -1.254806  1.268903 -0.886560 Cl  1 LIG -0.18
5 H1   0.978173 -0.160688 -0.971139 H   1 LIG  0.40
6 H2   1.134780  0.874328  0.324554 H   1 LIG  0.40
7 H3   1.150739 -0.796396  0.554379 H   1 LIG  0.40
8 H4  -0.979660  0.097956  1.172832 H   1 LIG  0.05
@<TRIPOS>UNITY_ATOM_ATTR
1 2
charge 1
AtomExpr 1
@<TRIPOS>BOND
1 1 2 1
2 2 3 1
3 2 4 1
4 1 5 1
5 1 6 1
6 1 7 1
7 2 8 1
"""

_ACETATE = """@<TRIPOS>MOLECULE
Acetate
7 6 0 0 0
SMALL
NO_CHARGES
@<TRIPOS>ATOM
1 C1 -0.629 -0.085  0.089 C.3
2 C2  0.862  0.111 -0.122 C.2
3 O1  1.536 -0.952 -0.230 O.co2
4 O2  1.238  1.316 -0.164 O.co2
5 H1 -1.184  0.388 -0.726 H
6 H2 -0.931  0.370  1.037 H
7 H3 -0.892 -1.147  0.116 H
@<TRIPOS>BOND
1 1 2 1
2 2 3 ar
3 2 4 ar
4 1 5 1
5 1 6 1
6 1 7 1
"""


def _read(path: Path, text: str) -> Chem.Mol:
    path.write_text(text)
    return read_input(None, None, path)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_explicit_h_charge_chirality_and_atom_correspondence(tmp_path: Path) -> None:
    mol = _read(tmp_path / "input.mol2", _CHIRAL)
    prepared, report = prepare(tmp_path, mol, ph=None, expected=1, count=1, seed=19)
    assert report["charge"] == 1
    assert report["input_smiles"] == "[NH3+][C@H](F)Cl"
    assert prepared.GetNumAtoms() == 8
    assert prepared.GetAtomWithIdx(0).GetFormalCharge() == 1
    np.testing.assert_array_equal(
        prepared.GetConformer().GetPositions(), mol.GetConformer().GetPositions()
    )
    path = tmp_path / "map.csv"
    map_source(path, mol, prepared, rebuilt=False)
    rows = _rows(path)
    assert [row["mol2_name"] for row in rows] == ["N1", "C1", "F1", "CL1", "H1", "H2", "H3", "H4"]
    assert all(row["possible_prepared_indices"] == row["mol2_id"] for row in rows)
    swapped = Chem.RenumberAtoms(prepared, [0, 1, 2, 3, 5, 4, 6, 7])
    with pytest.raises(ValueError, match="order"):
        map_source(tmp_path / "wrong.csv", mol, swapped, rebuilt=False)


def test_rebuilt_mapping_is_conservative_under_symmetry_and_new_protonation(tmp_path: Path) -> None:
    mol = _read(tmp_path / "anion.mol2", _ACETATE)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "CC(=O)[O-]"
    protonated = Chem.AddHs(Chem.MolFromSmiles("OC(=O)C"))
    path = tmp_path / "map.csv"
    map_source(path, mol, protonated, rebuilt=True)
    rows = _rows(path)
    assert [r["possible_prepared_indices"] for r in rows] == ["4", "2", "1 3", "1 3", "", "", ""]
    assert [r["mapping"] for r in rows] == ["unique"] * 2 + ["ambiguous"] * 2 + ["unassigned"] * 3
    with pytest.raises(ValueError, match="connectivity"):
        map_source(tmp_path / "changed.csv", mol, Chem.MolFromSmiles("OCCO"), rebuilt=True)


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        (_CHIRAL + _CHIRAL, "single MOL2"),
        (_CHIRAL.replace("8 H4", "7 H4"), "sequential"),
        (_CHIRAL.replace("0.754256", "nan"), "finite"),
        (_CHIRAL.replace("C.3", "C.junk"), "Tripos"),
        (_CHIRAL.replace("C.3", "c3"), "Tripos"),
        (_CHIRAL.replace("2 2 3 1", "1 2 3 1"), "bond IDs"),
        (_CHIRAL.replace("2 2 3 1", "2 2 3 un"), "bond orders"),
        (_CHIRAL.replace("2 2 3 1", "2 2 9 1"), "endpoints"),
        (_CHIRAL.replace("charge 1", "charge -1"), "Conflicting"),
        (_CHIRAL.replace("charge 1", "charge 0.4"), "integer formal charge"),
        (_CHIRAL.replace("-0.42", "nan"), "finite"),
        (_CHIRAL.replace("1 2\ncharge", "Z 1\ncharge"), "attribute count"),
        (_CHIRAL.replace("1 2\ncharge", "1 3\ncharge"), "UNITY_ATOM_ATTR"),
    ],
)
def test_reject_ambiguous_or_invalid_mol2(tmp_path: Path, invalid: str, reason: str) -> None:
    path = tmp_path / "bad.mol2"
    path.write_text(invalid)
    with pytest.raises(ValueError, match=reason):
        read_mol2(path)


def test_unprotonated_mol2_needs_explicit_hydrogens(tmp_path: Path) -> None:
    block = """@<TRIPOS>MOLECULE
Methanol
2 1 0 0 0
SMALL
NO_CHARGES
@<TRIPOS>ATOM
1 C1 0 0 0 C.3
2 O1 1.42 0 0 O.3
@<TRIPOS>BOND
1 1 2 1
"""
    with pytest.raises(ValueError, match="explicit hydrogens"):
        _read(tmp_path / "missing.mol2", block)


def test_missing_hydroxyl_h_requires_explicit_anion_charge(tmp_path: Path) -> None:
    incomplete = """@<TRIPOS>MOLECULE
Methyl
5 4 0 0 0
SMALL
NO_CHARGES
@<TRIPOS>ATOM
1 C1 -0.366 -0.007  0.063 C.3
2 O1  1.006 -0.038  0.412 O.3
3 H1 -0.966 -0.096  0.972 H
4 H2 -0.595  0.941 -0.430 H
5 H3 -0.592 -0.842 -0.604 H
@<TRIPOS>BOND
1 1 2 1
2 1 3 1
3 1 4 1
4 1 5 1
"""
    with pytest.raises(ValueError, match="explicit hydrogens"):
        _read(tmp_path / "ambiguous.mol2", incomplete)
    explicit = incomplete.replace(
        "@<TRIPOS>BOND", "@<TRIPOS>UNITY_ATOM_ATTR\n2 1\ncharge -1\n@<TRIPOS>BOND"
    )
    mol = _read(tmp_path / "methoxide.mol2", explicit)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "C[O-]"
