"""Substrate crystals used to align reciprocal space maps."""

import warnings

import xrayutilities as xu

_PEROVSKITE = ("1a", "1b", "3c")
_ORTHORHOMBIC = ("4c", "4b", "4c", "8d")

# abbreviation: (formula, space group, lattice parameters (angstrom), atoms, sites)
#
# To add a substrate, add a line. Only the lattice parameters matter for aligning a
# map. The sites of the orthorhombic crystals, of LiNbO3 and of Sr2AlTaO6 (in LSAT)
# are incomplete: structure factors cannot be calculated from them, and xrayutilities
# raises an error if you try.
SUBSTRATES = {
    "LAO": ("LaAlO3", 221, (3.784,), ("La", "Al", "O2m"), _PEROVSKITE),
    "YAO": ("YAlO3", 62, (5.18, 5.33, 7.37), ("Y", "Al", "O2m"), _ORTHORHOMBIC),
    "DSO": ("DyScO3", 62, (5.44, 5.717, 7.903), ("Dy", "Sc", "O2m"), _ORTHORHOMBIC),
    "TSO": ("TbScO3", 62, (5.466, 5.731, 7.917), ("Tb", "Sc", "O2m"), _ORTHORHOMBIC),
    "GSO": ("GdScO3", 62, (5.48, 5.746, 7.932), ("Gd", "Sc", "O2m"), _ORTHORHOMBIC),
    "SSO": ("SmScO3", 62, (5.527, 5.758, 7.965), ("Sm", "Sc", "O2m"), _ORTHORHOMBIC),
    "NSO": ("NdScO3", 62, (5.575, 5.776, 8.003), ("Nd", "Sc", "O2m"), _ORTHORHOMBIC),
    "LNO": ("LiNbO3", 161, (5.14829, 13.8631), ("Li", "Nb", "O2m"), ("6a", "6a", "18b")),
}


def _crystal(formula, space_group, lattice, atoms, sites):
    elements = [getattr(xu.materials.elements, atom) for atom in atoms]
    return xu.materials.Crystal(
        formula,
        xu.materials.SGLattice(
            space_group, *lattice, atoms=elements, pos=list(sites)
        ),
    )


def _lsat():
    """(LaAlO3)0.29(Sr2AlTaO6)0.71 as an alloy of its two end members."""
    return xu.materials.CubicAlloy(
        _crystal("LaAlO3", 221, (3.79,), ("La", "Al", "O2m"), _PEROVSKITE),
        _crystal(
            "Sr2AlTaO6",
            221,
            (3.898,),
            ("Sr", "Al", "Ta", "O2m"),
            ("8c", "4a", "4b", "24c"),
        ),
        0.71,
    )


def get_substrate(substrate):
    """
    Look up a substrate crystal.

    Parameters
    ----------
    substrate : str or xrayutilities.materials.Crystal
        "STO", "LSAT" or one of the abbreviations in `SUBSTRATES`. A crystal is
        returned unchanged, so you can pass your own for anything not listed.

    Returns
    -------
    xrayutilities.materials.Crystal
    """
    if isinstance(substrate, xu.materials.Crystal):
        return substrate
    if substrate == "STO":
        return xu.materials.SrTiO3
    if substrate == "LSAT":
        return _lsat()
    if substrate not in SUBSTRATES:
        known = ", ".join(sorted([*SUBSTRATES, "LSAT", "STO"]))
        raise ValueError(
            f"Unknown substrate {substrate!r}. Use one of {known}, "
            "or pass an xrayutilities Crystal."
        )
    if substrate == "YAO":
        warnings.warn(
            "YAlO3 is an orthorhombic substrate. Remember to take this into account "
            "when inputting measured RSM reflections."
        )
    return _crystal(*SUBSTRATES[substrate])
