"""Reusable interface pieces (HTML rendered through st.html, styled by assets/style.css)."""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from components import theme
from components.data import nice
from steel_defects import inference as I


def icon(name: str) -> str:
    """Material Symbols glyph (the icon font ships with Streamlit)."""
    return f'<span class="sv-ico" aria-hidden="true">{name}</span>'


def brand() -> None:
    st.html(f'<div class="sv-brand"><img src="{theme.logo_uri()}" alt=""><div><b>SteelVision <i>AI</i></b>'
            "<span>Steel quality control</span></div></div>")


def page_header(title: str, text: str) -> None:
    st.html(f'<div class="sv-head"><h1>{escape(title)}</h1><p>{escape(text)}</p></div>')


def section(title: str, text: str = "") -> None:
    st.html(f'<div class="sv-section"><h2>{escape(title)}</h2>' + (f"<p>{escape(text)}</p>" if text else "") + "</div>")


def subhead(title: str, text: str = "") -> None:
    st.html(f'<div class="sv-sub"><h3>{escape(title)}</h3>' + (f"<p>{escape(text)}</p>" if text else "") + "</div>")


def note(text: str, kind: str = "", glyph: str = "info") -> None:
    st.html(f'<div class="sv-note {kind}">{icon(glyph)}<span>{escape(text)}</span></div>')


def _rolling(value: str) -> str:
    """Digits roll into place like a mechanical counter; the plain value stays available to screen readers."""
    out = []
    for k, ch in enumerate(value):
        if ch.isdigit():
            n = int(ch)
            reel = "".join(f"<i>{d}</i>" for d in range(n + 1))
            out.append(f'<span class="sv-d"><span style="--to:-{n * 1.1:.1f}em;--w:{k * 0.07:.2f}s;'
                       f'transform:translateY(-{n * 1.1:.1f}em)">{reel}</span></span>')
        else:
            out.append(f"<span>{escape(ch)}</span>")
    return f'<span class="sv-sr">{escape(value)}</span><span aria-hidden="true" style="display:flex">{"".join(out)}</span>'


def stats(items: list[tuple[str, str]], highlight: int | None = None) -> None:
    """Row of key figures: (value, caption)."""
    cells = "".join(f'<div class="sv-stat"><div class="sv-num{" hot" if k == highlight else ""}">{_rolling(v)}</div>'
                    f"<small>{escape(c)}</small></div>" for k, (v, c) in enumerate(items))
    st.html(f'<div class="sv-stats">{cells}</div>')


def facts(rows: list[tuple[str, str]]) -> None:
    st.html('<dl class="sv-facts">' + "".join(f"<dt>{escape(a)}</dt><dd>{escape(b)}</dd>" for a, b in rows) + "</dl>")


def footer() -> None:
    st.html('<div class="sv-foot">SteelVision AI supports a decision; the inspector has the final say. It classifies measurements '
            "that you supply and does not connect to cameras or production lines. Data: UCI Steel Plates Faults (CC BY 4.0).</div>")


# ----------------------------------------------------------------------------- inspection result
def disposition(row: pd.Series, threshold: float) -> tuple[str, str, str, str]:
    """(css kind, icon, short label, sentence) for the routing decision made by inference.predict."""
    if not row["known_setting"]:
        return ("hold", "person_search", "Send to inspector",
                "This production setting (conveyor length, thickness and steel type) never appeared in training. "
                "Accuracy there is expected to be lower, so the plate goes to an inspector.")
    if row["decision"] == "auto-sort":
        return "pass", "check_circle", "Auto-sort", f"Confidence is at or above the review threshold ({threshold:.2f})."
    return "hold", "person_search", "Send to inspector", f"Confidence is below the review threshold ({threshold:.2f})."


def report_header(title: str, subtitle: str, row: pd.Series, threshold: float) -> None:
    kind, glyph, label, _ = disposition(row, threshold)
    st.html(f'<div class="sv-rep"><div><h2>{escape(title)}</h2><p>{escape(subtitle)}</p></div>'
            f'<span class="sv-badge {kind}">{icon(glyph)}{label}</span></div>')


def result_metrics(row: pd.Series, threshold: float) -> None:
    c1, c2, c3 = st.columns([1.05, 0.75, 1.5])
    c1.metric("Predicted fault", nice(row["predicted_fault"]))
    c2.metric("Confidence", f"{row['confidence']:.1%}", help="Calibrated probability of the predicted fault.")
    c3.metric("Runner-up", f"{nice(row['runner_up'])} ({row['runner_up_prob']:.0%})")
    kind, glyph, _, sentence = disposition(row, threshold)
    note(sentence, kind, glyph)


def probability_bars(row: pd.Series, threshold: float) -> None:
    """All seven calibrated probabilities, highest first, with the review threshold marked."""
    probs = row[[f"p_{c}" for c in I.CLASSES]].astype(float).rename(lambda s: s[2:]).sort_values(ascending=False)
    cells = []
    for k, (fault, p) in enumerate(probs.items()):
        top = " top" if k == 0 else ""
        cells.append(f'<span class="n{top}">{nice(fault)}</span><span class="t{top}"><i style="width:{p:.2%};--w:{k * 0.05:.2f}s"></i>'
                     f'<u style="left:{threshold:.0%}"></u></span><span class="v{top}">{p:.1%}</span>')
    st.html(f'<div class="sv-bars">{"".join(cells)}</div>'
            f'<p class="sv-cap">Calibrated probabilities. The dashed line is the review threshold ({threshold:.2f}).</p>')


def position_strip(values: pd.Series) -> None:
    """Where the defect lies across the conveyor, from X_Minimum, X_Maximum and Length_of_Conveyer."""
    length = float(values["Length_of_Conveyer"])
    lo, hi = float(values["X_Minimum"]), float(values["X_Maximum"])
    left = min(max(lo / length, 0.0), 0.995)
    width = min(max((hi - lo) / length, 0.0), 1 - left)
    st.html(f'<div class="sv-pos"><div class="rail" role="img" aria-label="Defect from {lo:g} to {hi:g} on a conveyor of {length:g}">'
            f'<i style="left:{left:.2%};width:{width:.2%}"></i></div><div class="ends"><span>0</span>'
            f"<span>defect from {lo:g} to {hi:g}</span><span>{length:g}</span></div></div>")


def show_issues(v: I.Validation, single: bool = False) -> None:
    """Validation outcome: file problems, rejected rows, and warnings on accepted rows."""
    for e in v.schema_errors:
        st.error(e, icon=":material/error:")
    if len(v.errors):
        n = v.errors["row"].nunique()
        st.error("This plate was not classified. Correct the values below and try again." if single
                 else f"{n} {'row was' if n == 1 else 'rows were'} rejected and not sent to the model.", icon=":material/block:")
        st.dataframe(v.errors.drop(columns="row") if single else v.errors, hide_index=True, width="stretch",
                     column_config={"row": "Row", "column": "Measurement", "message": "Problem"})
    if len(v.warnings):
        with st.expander(f"Warnings: {len(v.warnings)}" + ("" if single else f", on {v.warnings['row'].nunique()} accepted rows"), icon=":material/warning:"):
            st.caption("Warnings do not block a prediction, but they make it less trustworthy "
                       "(values outside what the model saw in training, or inconsistent derived measurements).")
            st.dataframe(v.warnings, hide_index=True, width="stretch")
