"""Invented atom labels, parameter values and penalties for selection tests."""

import json
from pathlib import Path

import pytest
from rdkit import Chem

from disolig.penalties import penalty_evidence, select_penalized


def _sample(
    tmp_path: Path, smiles: str, params: str, *, common_types: bool = False, improper: str = ""
) -> tuple[Chem.Mol, Path, list[str]]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    types = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    names = [f"{t}{i}" for i, t in enumerate(types, 1)]
    rows = [
        "read rtf card append",
        "RESI LIG 0 ! param penalty= 97.1 ; charge penalty= 85.2",
        "GROUP",
    ]
    for name, t in zip(names, types, strict=True):
        rows.append(f"ATOM {name} {t if common_types else name} 0 ! 85.2")
    for bond in mol.GetBonds():
        rows.append(f"BOND {names[bond.GetBeginAtomIdx()]} {names[bond.GetEndAtomIdx()]}")
    rows.extend([improper, "END", "read param card flex append", params, "END", "RETURN"])
    path = tmp_path / "test.str"
    path.write_text("\n".join(rows))
    return mol, path, names


def test_penalties_are_line_specific_and_match_both_directions(tmp_path: Path) -> None:
    inputs = _sample(
        tmp_path,
        "CCCO",
        """BONDS
C2 C1 100 1.5 ! LIG, penalty= 97.1
ANGLES
C1 C2 C3 55 120 4 2.2 ! LIG, penalty= 89
DIHEDRALS
O4 C3 C2 C1 0.25 2 180 ! LIG, from C C C C, penalty= 1.75
IMPROPERS
C2 C1 C3 H8 80.0 0 0.0 ! LIG, penalty= 75.5
C1 C2 C3 O4 80.0 0 0.0 ! LIG, penalty= 96
NONBONDED nbxmod 5
C1 C2 C3 O4 1.0 1 0.0 ! penalty= 93
""",
        improper="IMPR C2 C1 C3 H8",
    )
    records = penalty_evidence(*inputs)
    assert json.loads(json.dumps(records, allow_nan=False)) == records
    assert [r["kind"] for r in records] == ["bond", "angle", "proper", "improper", "improper"]
    assert [r["score"] for r in records] == [97.1, 89, 1.75, 75.5, 96]
    assert [r["matches"] for r in records] == [
        [[2, 1]],
        [[1, 2, 3]],
        [[4, 3, 2, 1]],
        [[2, 1, 3, 8]],
        [],
    ]
    raw = inputs[1].read_text().splitlines()
    for record in records:
        assert raw[record["line"] - 1] == f"{record['term']} ! {record['comment']}"
    assert select_penalized(*inputs) == ([(3, 2, 1, 0)], [])
    selected, skipped = select_penalized(*inputs, threshold=1.75)
    assert not selected and len(skipped) == 1
    assert skipped[0]["bond"] == [2, 3] and "threshold" in skipped[0]["reason"]


def test_only_explicit_proper_penalties_count(tmp_path: Path) -> None:
    inputs = _sample(
        tmp_path,
        "CCCO",
        """DIHE
C1 C2 C3 O4 1.0 1 180
C1 C2 C3 O4 2.0 2 0 ! penalty= 0
C1 C2 C3 O4 3.0 3 0 ! charge penalty= 98
IMPHI
C1 C2 C3 O4 10.0 0 0 ! penalty= 94""",
    )
    selected, skipped = select_penalized(*inputs)
    assert not selected
    assert [r["score"] for r in skipped] == [None, 0, None]


def test_one_scan_per_bond_highest_eligible_score_then_heavy_terminals(tmp_path: Path) -> None:
    inputs = _sample(
        tmp_path,
        "FC(Cl)COC",
        """DIHEDRALS
H7 C2 C4 O5 1.0 1 180 ! penalty= 13
F1 C2 C4 O5 1.0 1 180 ! penalty= 7
F1 C2 C4 O5 2.0 2 180 ! penalty= 8
CL3 C2 C4 O5 1.0 1 180 ! penalty= 13
C2 C4 O5 C6 1.0 1 180 ! penalty= 21""",
    )
    selected, skipped = select_penalized(*inputs)
    assert selected == [(1, 3, 4, 5), (2, 1, 3, 4)]
    assert len(skipped) == 3
    assert all(r["bond"] == [2, 4] and "already covered" in r["reason"] for r in skipped)


def test_type_reuse_is_ambiguous_and_palindromic_paths_are_counted_once(tmp_path: Path) -> None:
    inputs = _sample(tmp_path, "CCCCC", "DIHE\nC C C C 1 2 180 ! penalty= 50", common_types=True)
    selected, skipped = select_penalized(*inputs)
    assert not selected and "Ambiguous" in skipped[0]["reason"]
    assert skipped[0]["matches"] == [[1, 2, 3, 4], [2, 3, 4, 5]]
    assert skipped[0]["bond"] is None
    inputs = _sample(tmp_path, "CCCC", "DIHE\nC C C C 1 2 180 ! penalty= 50", common_types=True)
    assert select_penalized(*inputs) == ([(0, 1, 2, 3)], [])


def test_paired_aromatic_terminals_require_complete_exact_coverage(tmp_path: Path) -> None:
    inputs = _sample(
        tmp_path, "COc1ccccc1", "DIHE\nC O C C 1 2 180 ! penalty= 16", common_types=True
    )
    assert penalty_evidence(*inputs)[0]["matches"] == [[1, 2, 3, 4], [1, 2, 3, 8]]
    assert not select_penalized(*inputs)[0]
    assert select_penalized(*inputs, allow_paired=True) == ([(0, 1, 2, 3)], [])
    # With distinct labels on equivalent aromatic atoms, this parameter
    # provides evidence for only one member of a twofold group.
    one = _sample(tmp_path, "COc1ccccc1", "DIHE\nC1 O2 C3 C4 1 2 180 ! penalty= 16")
    selected, skipped = select_penalized(*one, allow_paired=True)
    assert not selected and "incomplete" in skipped[0]["reason"]


def test_biphenyl_four_equivalent_combinations_get_one_scan(tmp_path: Path) -> None:
    inputs = _sample(tmp_path, "c1ccccc1-c1ccccc1", "DIHE\nCR CI CI CR 1 2 180 ! penalty= 16")
    text = inputs[1].read_text()
    for i in range(1, 13):
        kind = "CI" if i in (6, 7) else "CR"
        text = text.replace(f"ATOM C{i} C{i} ", f"ATOM C{i} {kind} ")
    inputs[1].write_text(text)
    assert len(penalty_evidence(*inputs)[0]["matches"]) == 4
    selected, skipped = select_penalized(*inputs, allow_paired=True)
    assert len(selected) == 1 and not skipped and set(selected[0][1:3]) == {5, 6}


@pytest.mark.parametrize(
    "smiles,pattern",
    [
        ("COc1cc(F)ccc1", "C O C C"),  # One bond, inequivalent aromatic termini
        ("CCCCC", "C C C C"),  # Same type pattern on different bonds
        ("CCCO", "H C C O"),  # Equivalent methylene hydrogens
    ],
)
def test_paired_mode_still_rejects_unrelated_or_hydrogen_matches(
    tmp_path: Path, smiles: str, pattern: str
) -> None:
    inputs = _sample(tmp_path, smiles, f"DIHE\n{pattern} 1 2 180 ! penalty= 16", common_types=True)
    selected, skipped = select_penalized(*inputs, allow_paired=True)
    assert not selected and skipped[0]["reason"] and len(skipped[0]["matches"]) == 2


@pytest.mark.parametrize(
    "smiles,pattern,reason",
    [
        ("CCCO", "X C2 C3 X", "Wildcard"),
        ("CCCO", "C1 C3 C2 O4", "No exact"),
        ("CCCO", "H8 C2 C3 O4", "Equivalent outer"),
        ("CCCCC", "C1 C2 C3 C4", "Symmetry-related"),
        ("CC=CO", "C1 C2 C3 O4", "acyclic single"),
        ("C1CCC1", "C1 C2 C3 C4", "acyclic single"),
        ("CC#CCO", "C2 C3 C4 O5", "linear central"),
    ],
)
def test_unsupported_or_unsafe_assignments(
    tmp_path: Path, smiles: str, pattern: str, reason: str
) -> None:
    inputs = _sample(tmp_path, smiles, f"DIHE\n{pattern} 1 3 180 ! penalty= 90")
    selected, skipped = select_penalized(*inputs)
    assert not selected and reason in skipped[0]["reason"]


def test_conflicting_modes_and_invalid_periodicity_are_flagged(tmp_path: Path) -> None:
    inputs = _sample(
        tmp_path,
        "CCCO",
        """DIHEDRALS
C1 C2 C3 O4 1 2 180 ! penalty= 50
O4 C3 C2 C1 2 2 180 ! penalty= 51
C1 C2 C3 O4 2 0 0 ! penalty= 52""",
    )
    selected, skipped = select_penalized(*inputs)
    assert not selected and len(skipped) == 3
    assert all("multiplicity" in row["reason"] for row in skipped)


def test_reject_mismapped_stream_and_invalid_scores(tmp_path: Path) -> None:
    mol, path, names = _sample(tmp_path, "CCCO", "DIHE\nC1 C2 C3 O4 1 2 180 ! penalty= 50")
    with pytest.raises(ValueError, match="atom names"):
        select_penalized(mol, path, names[::-1])
    for threshold in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="threshold"):
            select_penalized(mol, path, names, threshold)
    text = path.read_text()
    for invalid in ("nan", "-0.5", "1 ; penalty= 2"):
        path.write_text(text.replace("penalty= 50", f"penalty= {invalid}"))
        with pytest.raises(ValueError, match="penalty"):
            select_penalized(mol, path, names)
