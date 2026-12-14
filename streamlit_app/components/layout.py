"""Éléments de mise en page partagés par les pages Avifaune."""

from __future__ import annotations

import html
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import streamlit as st

from services import config


@lru_cache(maxsize=1)
def _theme_css() -> str:
    return (config.STYLES_DIR / "main.css").read_text(encoding="utf-8")


def configure_page(title: str) -> None:
    icon_path = config.ASSETS_DIR / "favicon.png"
    icon: str = str(icon_path) if icon_path.is_file() else "🪶"
    st.set_page_config(
        page_title=title,
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def apply_theme() -> None:
    st.markdown(f"<style>{_theme_css()}</style>", unsafe_allow_html=True)


def render_sidebar() -> None:
    st.sidebar.markdown(
        """
        <div class="av-side-brand">
          <div class="av-brand-mark">A</div>
          <div>
            <span class="av-brand-name">Avifaune</span>
            <span class="av-brand-sub">Classification multimodale</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="av-side-label">Navigation</div>', unsafe_allow_html=True)
    st.sidebar.page_link("app.py", label="Accueil", icon=":material/home:")
    st.sidebar.page_link(
        "pages/1_Classification.py",
        label="Classification",
        icon=":material/biotech:",
    )
    st.sidebar.page_link(
        "pages/3_Prediction_par_lot.py",
        label="Prédiction par lot",
        icon=":material/dataset:",
    )
    st.sidebar.page_link(
        "pages/4_Zero_Shot_CLIP.py",
        label="Zero-Shot CLIP",
        icon=":material/auto_awesome:",
    )
    st.sidebar.page_link("pages/2_A_propos.py", label="À propos", icon=":material/info:")

    st.sidebar.markdown(
        """
        <div class="av-side-card">
          <div class="av-side-card-title">Modèle actif</div>
          <strong>F2 · Early Fusion</strong>
          <small>MobileNetV3-Small + E2 TF-IDF<br>Seed 44 · 150 espèces vues</small>
        </div>
        <div class="av-side-foot">
          Démonstration académique<br>
          Master Data Science &amp; Engineering<br>
          Résultats : Test interne uniquement
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="av-page-head">
          <div class="av-eyebrow">{html.escape(kicker)}</div>
          <h1 class="av-page-title">{html.escape(title)}</h1>
          <p class="av-page-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(kicker: str, title: str, subtitle: str = "") -> None:
    sub = f'<p class="av-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="av-section-head">
          <div class="av-kicker">{html.escape(kicker)}</div>
          <h2 class="av-section-title">{html.escape(title)}</h2>
          {sub}
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_grid(items: Sequence[tuple[str, str, str]]) -> None:
    cards = "".join(
        '<div class="av-kpi">'
        f'<div class="av-kpi-value">{html.escape(value)}</div>'
        f'<div class="av-kpi-label">{html.escape(label)}</div>'
        f'<div class="av-kpi-note">{html.escape(note)}</div>'
        "</div>"
        for value, label, note in items
    )
    st.markdown(f'<div class="av-kpi-grid">{cards}</div>', unsafe_allow_html=True)


def feature_grid(items: Sequence[tuple[str, str, str]]) -> None:
    cards = "".join(
        '<div class="av-feature">'
        f'<div class="av-feature-icon">{html.escape(icon)}</div>'
        f"<h3>{html.escape(title)}</h3>"
        f"<p>{html.escape(body)}</p>"
        "</div>"
        for icon, title, body in items
    )
    st.markdown(f'<div class="av-feature-grid">{cards}</div>', unsafe_allow_html=True)


def callout(title: str, body: str, tone: str = "") -> None:
    extra = " av-callout-gold" if tone == "gold" else ""
    st.markdown(
        f"""
        <div class="av-callout{extra}">
          <div class="av-callout-title">{html.escape(title)}</div>
          <p>{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(text: str, tone: str = "") -> str:
    extra = f" av-badge-{tone}" if tone else ""
    return f'<span class="av-badge{extra}">{html.escape(text)}</span>'


def render_footer() -> None:
    st.markdown(
        """
        <div class="av-footer">
          <div><strong>Avifaune</strong> · Classification multimodale des oiseaux</div>
          <span>CUB-200-2011 · Modèle F2 seed 44 · Démonstration académique</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
