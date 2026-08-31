"""Non-plotting precursor-family classification used by transfer analysis."""

from __future__ import annotations

import re


# Classification order is intentional: e.g. lignin waste remains lignin.
FAMILY_KEYWORDS = [
    ("lignin/lignosulfonate", ("lignin", "lignosulfonate")),
    (
        "polymer/resin",
        (
            "polymer",
            "resin",
            "phenolic",
            "pani",
            "polyacrylonitrile",
            "acrylonitrile",
            "melamine",
            "formaldehyde",
            "polystyrene",
            "polyamide",
            "polyethylene",
            "polypropylene",
            "pam",
            "pan ",
            "pan-",
            "pan@",
            "ion exchange",
        ),
    ),
    (
        "coal/pitch/tar/coke",
        (
            "coal",
            "pitch",
            "tar",
            "coke",
            "bitumen",
            "petroleum",
            "anthracite",
            "lignite",
            "peat",
            "yall",
            "aduun",
            "tugrug",
            "yang",
            "ovoo",
            "baganuur",
            "pendopo",
            "adaro",
            "mullier",
        ),
    ),
    (
        "sludge/biowaste",
        (
            "sludge",
            "waste",
            "biowaste",
            "sewage",
            "digestate",
            "manure",
            "coffee",
            "grounds",
            "spent",
            "peel",
            "fish",
            "scale",
            "tea",
            "pomace",
            "pulp",
            "food",
            "brewery",
            "distillery",
        ),
    ),
    (
        "straw/husk/stalk/agro-residue",
        (
            "straw",
            "husk",
            "stalk",
            "agro",
            "residue",
            "bagasse",
            "cob",
            "pod",
            "bran",
            "leaf",
            "leaves",
            "grass",
            "reed",
            "frond",
            "fiber",
            "fibre",
            "potato",
            "starch",
            "rice",
            "bean",
            "soy",
            "castor",
            "palm",
        ),
    ),
    (
        "nut/shell/seed",
        (
            "shell",
            "seed",
            "walnut",
            "coconut",
            "almond",
            "hazelnut",
            "apricot",
            "jujube",
            "pistachio",
            "kernel",
            "pit",
            "nut",
        ),
    ),
    (
        "wood/sawdust/bamboo",
        (
            "wood",
            "sawdust",
            "bamboo",
            "pine",
            "cedar",
            "poplar",
            "branch",
            "balsa",
            "timber",
            "oak",
            "fir",
            "spruce",
            "birch",
            "maple",
            "eucalyptus",
            "lumber",
            "bark",
        ),
    ),
]


def clean_text(value: object) -> str:
    """Return a whitespace-normalized string, treating null-like values as blank."""

    if value is None:
        return ""
    try:
        if value != value:  # NaN without importing a numerical package.
            return ""
    except (TypeError, ValueError):
        pass
    return re.sub(r"\s+", " ", str(value).replace("\n", " ")).strip()


def map_precursor_family(value: object) -> str:
    """Map a reported precursor description to the frozen family taxonomy."""

    text = clean_text(value).lower()
    for family, keywords in FAMILY_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return family
    return "other"
