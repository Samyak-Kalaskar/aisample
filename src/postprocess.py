"""Post-processing helpers for mapping crop predictions to business outputs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WasteMetadata:
    usability: str
    suggested_reuse: str
    estimated_value: float


WASTE_RULES: dict[str, WasteMetadata] = {
    "Rice Husk": WasteMetadata(
        usability="Biochar",
        suggested_reuse="Convert to silica-rich biochar for soil amendment and carbon sequestration.",
        estimated_value=8.5,
    ),
    "Wheat Straw": WasteMetadata(
        usability="Animal Feed",
        suggested_reuse="Process into treated fodder mix for ruminants or pelletized roughage.",
        estimated_value=6.0,
    ),
    "Sugarcane Bagasse": WasteMetadata(
        usability="Biogas",
        suggested_reuse="Use as feedstock in anaerobic digestion for methane-rich biogas production.",
        estimated_value=7.2,
    ),
    "Vegetable Waste": WasteMetadata(
        usability="Compost",
        suggested_reuse="Shred and compost for organic manure in local farming systems.",
        estimated_value=4.5,
    ),
}


def build_response(crop_type: str) -> dict[str, str | float]:
    """Build a JSON-serializable response from the crop type prediction."""
    if crop_type not in WASTE_RULES:
        raise ValueError(f"Unsupported crop type '{crop_type}'.")

    details = WASTE_RULES[crop_type]
    return {
        "crop_type": crop_type,
        "usability": details.usability,
        "suggested_reuse": details.suggested_reuse,
        "estimated_value": details.estimated_value,
    }
