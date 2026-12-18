"""Attribute vocabularies and normalisation (colour, material, category).

Catalogue metadata is free text ("Dark Grey", "Espresso", "Solid Oak"), so it is
mapped onto small fixed vocabularies that the re-ranker and the UI filters use.
"""

from __future__ import annotations

import re

# Basic colour palette: name -> representative RGB (used for dominant-colour matching).
COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (25, 25, 25),
    "white": (240, 240, 235),
    "grey": (128, 128, 128),
    "beige": (215, 195, 160),
    "brown": (110, 70, 40),
    "red": (180, 35, 35),
    "orange": (225, 120, 40),
    "yellow": (225, 200, 60),
    "green": (60, 130, 70),
    "blue": (45, 80, 165),
    "purple": (110, 60, 140),
    "pink": (225, 150, 170),
}
COLORS = list(COLOR_PALETTE)

# Free-text keywords -> canonical colour. Order matters: first match wins.
_COLOR_KEYWORDS: list[tuple[str, str]] = [
    (r"\b(off[- ]?white|ivory|cream|white|snow|alabaster)\b", "white"),
    (r"\b(black|ebony|onyx|charcoal black|jet)\b", "black"),
    (r"\b(gr[ae]y|charcoal|graphite|slate|silver|ash|pewter|stone)\b", "grey"),
    (r"\b(beige|tan|sand|khaki|linen|natural|oatmeal|taupe|camel|champagne)\b", "beige"),
    (r"\b(brown|walnut|espresso|oak|mahogany|chestnut|cherry|teak|coffee|chocolate|mocha|wood|bronze|cognac)\b", "brown"),
    (r"\b(red|burgundy|maroon|crimson|wine|rust)\b", "red"),
    (r"\b(orange|terracotta|copper|amber)\b", "orange"),
    (r"\b(yellow|mustard|gold|golden|ochre)\b", "yellow"),
    (r"\b(green|olive|emerald|sage|mint|teal)\b", "green"),
    (r"\b(blue|navy|indigo|turquoise|aqua|cobalt|denim)\b", "blue"),
    (r"\b(purple|violet|lavender|plum|lilac|mauve)\b", "purple"),
    (r"\b(pink|blush|rose|coral|fuchsia)\b", "pink"),
]

MATERIALS = ["wood", "metal", "fabric", "leather", "plastic", "glass", "rattan", "stone"]
_MATERIAL_KEYWORDS: list[tuple[str, str]] = [
    (r"\b(leather|faux leather|leatherette|pu|bonded leather)\b", "leather"),
    (r"\b(rattan|wicker|cane|seagrass|bamboo|jute)\b", "rattan"),
    (r"\b(marble|stone|granite|concrete|ceramic|terrazzo)\b", "stone"),
    (r"\b(glass|tempered glass|mirror)\b", "glass"),
    (r"\b(metal|steel|iron|aluminum|aluminium|brass|chrome)\b", "metal"),
    (r"\b(fabric|polyester|linen|velvet|cotton|upholster\w*|microfiber|chenille|boucle|wool|textile)\b", "fabric"),
    (r"\b(plastic|polypropylene|acrylic|resin|abs|pvc)\b", "plastic"),
    (r"\b(wood|wooden|oak|pine|walnut|mdf|engineered wood|plywood|teak|acacia|birch|beech|mango)\b", "wood"),
]

# ABO ``product_type`` value -> project category. Anything unmapped is dropped.
ABO_CATEGORY_MAP: dict[str, str] = {
    "CHAIR": "chair",
    "STOOL_SEATING": "stool",
    "SOFA": "sofa",
    "OTTOMAN": "ottoman",
    "BENCH": "bench",
    "TABLE": "table",
    "DESK": "desk",
    "BED": "bed",
    "BED_FRAME": "bed",
    "HEADBOARD": "headboard",
    "LAMP": "lamp",
    "LIGHT_FIXTURE": "light_fixture",
    "SHELF": "shelf",
    "BOOKCASE": "shelf",
    "CABINET": "cabinet",
    "DRESSER": "dresser",
    "STORAGE_RACK": "storage_rack",
    "HOME_MIRROR": "mirror",
    "MIRROR": "mirror",
    "RUG": "rug",
    "PLANTER": "planter",
    "VASE": "vase",
    "PILLOW": "pillow",
    "CURTAIN": "curtain",
    "CLOCK": "clock",
    "FURNITURE_COVER": "furniture_cover",
    "MATTRESS": "mattress",
    "TV_STAND": "tv_stand",
    "NIGHTSTAND": "nightstand",
}


def _first_match(text: str, rules: list[tuple[str, str]]) -> str | None:
    text = text.lower()
    for pattern, label in rules:
        if re.search(pattern, text):
            return label
    return None


def normalize_color(text: str | None) -> str | None:
    if not text:
        return None
    if text.lower() in COLOR_PALETTE:
        return text.lower()
    return _first_match(text, _COLOR_KEYWORDS)


def normalize_material(text: str | None) -> str | None:
    if not text:
        return None
    if text.lower() in MATERIALS:
        return text.lower()
    return _first_match(text, _MATERIAL_KEYWORDS)


def normalize_category(product_type: str | None) -> str | None:
    if not product_type:
        return None
    return ABO_CATEGORY_MAP.get(product_type.upper())
