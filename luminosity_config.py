#!/usr/bin/env python3
"""Shared projected- and generated-luminosity configuration for the workflow."""

from __future__ import annotations


DEFAULT_BEAM_CONFIG = "10x130"
DEFAULT_PROJECTED_LUMINOSITY_FB = 10.0

GENERATED_LUMINOSITY_FB = {
    "10x250": {
        1: 0.007,
        10: 0.083,
        100: 2.256,
        1000: 18.975,
    },
    "10x130": {
        1: 0.008,
        10: 0.105,
        100: 3.425,
        1000: 62.686,
    },
}

GENERATED_EVENT_COUNTS_MILLIONS = {
    "10x250": {
        1: 4.97,
        10: 4.97,
        100: 4.99,
        1000: 0.50,
    },
    "10x130": {
        1: 4.96,
        10: 4.98,
        100: 4.97,
        1000: 0.50,
    },
}


def validate_beam_config(beam_config: str) -> str:
    """Return the normalized beam configuration or raise for unsupported input."""
    if beam_config not in GENERATED_LUMINOSITY_FB:
        valid = ", ".join(sorted(GENERATED_LUMINOSITY_FB))
        raise ValueError(f"unsupported beam_config '{beam_config}'. Expected one of: {valid}")
    return beam_config


def get_generated_luminosity_fb(min_q2: int, beam_config: str = DEFAULT_BEAM_CONFIG) -> float:
    """Return the generated integrated luminosity for one Q² bin."""
    beam_config = validate_beam_config(beam_config)
    try:
        return GENERATED_LUMINOSITY_FB[beam_config][min_q2]
    except KeyError as exc:
        raise ValueError(f"no generated luminosity configured for min_q2={min_q2} and beam_config={beam_config}") from exc


def format_luminosity_value(luminosity_fb: float) -> str:
    """Format a luminosity value without trailing zero noise."""
    return f"{luminosity_fb:.3f}".rstrip("0").rstrip(".")


def format_luminosity_plain(luminosity_fb: float) -> str:
    """Format a luminosity value for plain-text logs and help strings."""
    return f"{format_luminosity_value(luminosity_fb)} fb-1"


def format_luminosity_latex(luminosity_fb: float) -> str:
    """Format a luminosity value for ROOT TLatex labels."""
    return f"{format_luminosity_value(luminosity_fb)} fb^{{-1}}"


def format_beam_label(beam_config: str = DEFAULT_BEAM_CONFIG) -> str:
    """Format the beam-energy label used in the result plots."""
    beam_config = validate_beam_config(beam_config)
    electron_energy, proton_energy = beam_config.split("x", maxsplit=1)
    return f"{electron_energy} x {proton_energy} GeV"
