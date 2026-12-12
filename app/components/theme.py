"""Design tokens and global styling of SteelVision AI.

The same values are used by assets/style.css (as CSS variables) and by the Altair charts, so the
whole product shares one palette. Streamlit's own widgets take theirs from .streamlit/config.toml.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# surfaces
BG, PANEL, RAISED, LINE = "#0B0D10", "#12151A", "#1A1F26", "#2B323B"
# text
TEXT, SILVER, MUTED = "#F2F4F6", "#C9D0D8", "#9AA5B1"
# data colours (checked for colour-vision separation on PANEL)
ORANGE, BLUE, STEEL = "#F26A1B", "#4E93D2", "#8C97A3"
ORANGE_HI = "#FF8A3D"
# sequential ramp for heatmaps: panel -> orange
RAMP = ["#171B21", "#3A2A22", "#6E3A1C", "#AE4F18", "#F26A1B", "#FFB27A"]

HEADING_FONT = "Bahnschrift, 'DIN Alternate', 'Segoe UI Variable Display', 'Segoe UI', sans-serif"
BODY_FONT = "'Source Sans', 'Source Sans 3', 'Segoe UI', sans-serif"


def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml," + quote(svg)


def brushed_steel_uri(opacity: float = 0.5, seed: int = 4) -> str:
    """Brushed-metal grain drawn with SVG turbulence (no image file needed)."""
    return _svg_uri(
        "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='500'>"
        f"<filter id='f' x='0' y='0' width='100%' height='100%'><feTurbulence type='fractalNoise' stitchTiles='stitch' baseFrequency='0.004 0.85' numOctaves='3' seed='{seed}'/>"
        "<feColorMatrix values='0 0 0 0 0.75  0 0 0 0 0.79  0 0 0 0 0.84  0.9 0 0 0 -0.28'/></filter>"
        f"<rect width='900' height='500' filter='url(#f)' opacity='{opacity}'/></svg>")


def logo_uri() -> str:
    """Brand mark: a steel plate seen edge-on, crossed by a scan line."""
    return _svg_uri(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'>"
        "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#E6EAEE'/>"
        "<stop offset='.5' stop-color='#8C97A3'/><stop offset='1' stop-color='#D5DBE1'/></linearGradient></defs>"
        "<path d='M24 5 43 15.5 24 26 5 15.5Z' fill='url(#g)'/>"
        "<path d='M5 22.5 24 33l19-10.5v5L24 38 5 27.500Z' fill='#5B6570'/>"
        "<path d='M5 31.500 24 42l19-10.500' fill='none' stroke='#F26A1B' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/>"
        "</svg>")


def scratch_uri() -> str:
    """Illustrative surface scratch used on the hero plate."""
    return _svg_uri(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 108' fill='none' stroke-linecap='round'>"
        "<g stroke='#07090B' opacity='.85'><path d='M16 92C34 70 52 48 84 14' stroke-width='5'/>"
        "<path d='M30 96C48 76 66 54 90 30' stroke-width='3'/><path d='M12 70C24 56 40 40 58 18' stroke-width='2'/></g>"
        "<g stroke='#E6EAEE' opacity='.55'><path d='M18 94C36 72 54 50 86 16' stroke-width='1.200'/>"
        "<path d='M32 98C50 78 68 56 92 32' stroke-width='.8'/></g></svg>")


@st.cache_data(show_spinner=False)
def _css(mtime: float) -> str:
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    tokens = {
        "bg": BG, "panel": PANEL, "raised": RAISED, "line": LINE, "text": TEXT, "silver": SILVER, "muted": MUTED,
        "orange": ORANGE, "orange-hi": ORANGE_HI, "blue": BLUE, "steel": STEEL, "head": HEADING_FONT,
        "grain": f'url("{brushed_steel_uri(0.5)}")', "plate-grain": f'url("{brushed_steel_uri(0.95, 9)}")',
        "scratch": f'url("{scratch_uri()}")',
    }
    root = ":root{" + "".join(f"--sv-{k}:{v};" for k, v in tokens.items()) + "}"
    return f"<style>{root}\n{css}</style>"


def inject() -> None:
    st.html(_css((ASSETS / "style.css").stat().st_mtime))
