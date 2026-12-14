"""Affichage des résultats d'inférence."""

from __future__ import annotations

import html

import streamlit as st

from components.charts import build_top5_chart, top5_frame
from components.visuals import feather_svg
from services.inference import PredictionResult
from services.project_data import format_percent


def render_empty_result() -> None:
    st.markdown(
        f"""
        <div class="av-empty">
          <div class="av-empty-icon">{feather_svg(32)}</div>
          <h3>La prédiction apparaîtra ici</h3>
          <p>
            Ajoutez une photographie et une description en anglais, puis lancez
            l'analyse multimodale. Le modèle F2 restitue un classement Top-5.
          </p>
          <div class="av-empty-steps">
            <span class="av-empty-step">01 · Image</span>
            <span class="av-empty-step">02 · Description</span>
            <span class="av-empty-step">03 · Analyse</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _rank_rows(result: PredictionResult) -> str:
    rows = []
    for item in result.top5:
        width = max(0.0, min(100.0, 100.0 * item.score))
        rows.append(
            '<div class="av-rank-row">'
            f'<span class="av-rank-index">{item.rank:02d}</span>'
            f'<span class="av-rank-name">{html.escape(item.display_name)}</span>'
            f'<span class="av-rank-score">{format_percent(item.score, 1)}</span>'
            f'<span class="av-rank-track"><span class="av-rank-fill" style="width:{width:.2f}%"></span></span>'
            "</div>"
        )
    return "".join(rows)


def render_prediction(result: PredictionResult) -> None:
    predicted = result.predicted
    st.markdown(
        f"""
        <div class="av-result">
          <div class="av-result-kicker">
            <span>Espèce prédite</span>
            <span>Top-1</span>
          </div>
          <div class="av-result-species">{html.escape(predicted.display_name)}</div>
          <div class="av-result-code">CUB-200-2011 · code {html.escape(predicted.cub_code)}</div>
          <div class="av-result-score-row">
            <span class="av-result-score">{format_percent(predicted.score, 1)}</span>
            <span class="av-result-score-label">score softmax non calibré</span>
          </div>
          <div class="av-result-margin">
            Écart avec le 2<sup>e</sup> : {f"{100 * result.margin:.1f} pts".replace(".", ",")}
          </div>
          <div class="av-result-note">
            Le modèle choisit toujours parmi les 150 espèces vues à l'entraînement.
            Une espèce absente de ce jeu sera tout de même associée à l'une de ces classes.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.n_ignored_descriptions:
        st.warning(
            f"{result.n_ignored_descriptions} ligne(s) ne contenaient que des mots vides "
            "et ont été ignorées pour le calcul TF-IDF.",
            icon=":material/info:",
        )

    st.markdown(
        '<div class="av-section-head" style="margin:1.25rem 0 0.15rem;">'
        '<div class="av-kicker">Classement</div>'
        '<h2 class="av-section-title" style="font-size:1.45rem;">Top-5 des espèces</h2>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Scores softmax bruts, non calibrés. Ils servent à ordonner les hypothèses, "
        "pas à exprimer une probabilité certaine."
    )
    st.altair_chart(build_top5_chart(result), width="stretch", theme=None)

    st.markdown(
        f'<div class="av-rank-list">{_rank_rows(result)}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Détails de l'analyse", icon=":material/tune:"):
        st.markdown(
            f"""
            <div class="av-analysis-grid">
              <div class="av-analysis-item">
                <div class="av-analysis-value">{result.n_descriptions}</div>
                <div class="av-analysis-label">Descriptions utilisées</div>
              </div>
              <div class="av-analysis-item">
                <div class="av-analysis-value">{result.recognized_terms}</div>
                <div class="av-analysis-label">Termes TF-IDF reconnus</div>
              </div>
              <div class="av-analysis-item">
                <div class="av-analysis-value">{result.checkpoint_epoch}</div>
                <div class="av-analysis-label">Époque du checkpoint F2</div>
              </div>
            </div>
            <p class="av-small av-muted" style="margin-top:0.8rem;">
              Pipeline : MobileNetV3-Small → v512 ; TF-IDF → E2 → h256 ; F2 Early Fusion.
              Modèle F2 seed 44, 150 classes Seen.
            </p>
            """,
            unsafe_allow_html=True,
        )


def top5_preview_frame(result: PredictionResult):
    """Expose le tableau Top-5 pour les contrôles automatisés."""
    return top5_frame(result)
