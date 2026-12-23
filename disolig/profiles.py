"""Resolve the intended protein model to an isolated ligand assignment."""

import argparse
from typing import NamedTuple


class Profile(NamedTuple):
    family: str
    water: str


FAMILIES = {"amber": "gaff2", "charmm": "cgenff"}
PROFILES = {
    "ff03w-sc": Profile("amber", "ff03w-sc"),
    "a99sb-disp": Profile("amber", "a99sb-disp"),
    "des-amber": Profile("amber", "tip4p-d"),
    "des-amber-sf1.0": Profile("amber", "tip4p-d"),
    "charmm36m": Profile("charmm", "charmm-tip3p"),
    "charmm22*": Profile("charmm", "charmm-tip3p"),
}


def _protein(value: str) -> str:
    name = value.lower().replace("_", "-")
    aliases = {
        "amber-ff03w-sc": "ff03w-sc",
        "ff03wsc": "ff03w-sc",
        "a99sbdisp": "a99sb-disp",
        "desamber": "des-amber",
        "charmm22-star": "charmm22*",
        "charmm22star": "charmm22*",
    }
    return aliases.get(name, name)


def options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Protein and ligand force fields")
    group.add_argument(
        "--ff-family",
        type=str.lower,
        choices=list(FAMILIES),
        help="choose AMBER for GAFF2 ligands or CHARMM for CGenFF ligands",
    )
    group.add_argument(
        "--protein-ff",
        type=_protein,
        choices=list(PROFILES),
        help="infer ligand family and water model from the target force field. Accepts charmm22-star",
    )
    group.add_argument(
        "--ff",
        type=str.lower,
        choices=["openff", "gaff2", "cgenff", "both", "none"],
        help="ligand assignment. Defaults to GAFF2 unless a target force field is selected",
    )


def resolve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject conflicting choices before opening an output folder or launching QM."""
    profile = PROFILES.get(args.protein_ff)
    if profile:
        if args.ff_family and args.ff_family != profile.family:
            parser.error(f"--protein-ff {args.protein_ff} belongs to --ff-family {profile.family}")
        args.ff_family = profile.family
    if args.ff_family:
        required = FAMILIES[args.ff_family]
        if args.ff and args.ff != required:
            parser.error(
                f"--ff-family {args.ff_family} requires --ff {required}. Omit --ff or select {required}"
            )
        args.ff = required
    if args.ff is None:
        args.ff = "gaff2"
    args.profile_water = profile.water if profile else None


def describe(args: argparse.Namespace, report: dict) -> None:
    if not args.ff_family:
        return
    water = args.water_model[0] if args.water_model else None
    report["force_field_selection"] = {
        "family": args.ff_family,
        "protein_ff": args.protein_ff,
        "ligand_ff": args.ff,
        "profile_water": args.profile_water,
        "fitted_water": water,
        "scope": "Ligand assignment for the intended host. Protein parameters must be supplied separately.",
    }
    label = args.protein_ff or args.ff_family
    print(
        f"Protein target {label} selects {args.ff.upper() if args.ff == 'gaff2' else 'CGenFF'}",
        flush=True,
    )
    if args.profile_water and water and water != args.profile_water:
        report.setdefault("warnings", []).append(
            f"Explicit {water} water overrides the {args.profile_water} choice for {label}. Check the intended solvent topology."
        )
    if args.protein_ff == "des-amber":
        report.setdefault("warnings", []).append(
            "DES-Amber scales charged groups and ions. GAFF2 ligand charges retain their formal total. Review this pairing for charged ligands."
        )
