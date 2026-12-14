"""Ressources Streamlit mises en cache pour l'application."""

from __future__ import annotations

import streamlit as st

from .prediction import ModelBundle, load_models


@st.cache_resource(show_spinner=False, max_entries=1)
def get_model_bundle() -> ModelBundle:
    """Charge F2, Image-only, E2 et le TF-IDF une seule fois par session serveur."""
    return load_models(strict_hashes=True)
