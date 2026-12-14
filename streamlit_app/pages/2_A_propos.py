"""Page À propos du projet et du modèle F2."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
for _path in (APP_DIR, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.layout import (  # noqa: E402
    apply_theme,
    callout,
    configure_page,
    kpi_grid,
    page_header,
    render_footer,
    render_sidebar,
    section_header,
)
from components.visuals import pipeline_html  # noqa: E402
from services.project_data import (  # noqa: E402
    ModelMetrics,
    ProjectDataError,
    format_int,
    format_percent,
    load_dataset_summary,
    load_project_metrics,
)

configure_page("À propos — Avifaune")
apply_theme()
render_sidebar()

try:
    metrics = load_project_metrics()
    summary = load_dataset_summary()
    data_error = False
except ProjectDataError:
    metrics = None
    summary = None
    data_error = True

page_header(
    "À propos",
    "Comprendre le projet",
    "CUB-200-2011, deux modalités et un modèle de fusion compact. Cette page "
    "présente les données, le pipeline et les résultats internes qui cadrent "
    "la démonstration.",
)

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
section_header(
    "Le jeu de données",
    "CUB-200-2011, version préprocessée",
    "Un benchmark d'images d'oiseaux accompagné de dix descriptions par image. "
    "Les espèces sont réparties entre un pool supervisé et un pool zero-shot.",
)

dataset_left, dataset_right = st.columns([1.1, 0.9], gap="large")
with dataset_left:
    if summary:
        st.markdown(
            f"""
            <div class="av-card">
              <span class="av-badge">Dataset</span>
              <h3 class="av-card-title" style="margin-top:0.8rem;">Un corpus image + texte</h3>
              <p class="av-card-text">
                Le projet utilise {format_int(summary.n_images)} images et {format_int(summary.n_captions)}
                descriptions issues de CUB-200-2011. Le doublon exact 40339 a été retiré
                avant la construction des splits stratifiés 70 / 15 / 15.
              </p>
              <ul class="av-list">
                <li>{format_int(summary.n_supervised_images)} images pour les {summary.n_supervised_classes} classes Seen.</li>
                <li>{format_int(summary.n_zero_shot_images)} images pour les {summary.n_zero_shot_classes} classes Unseen, réservées à l'audit zero-shot.</li>
                <li>{format_int(summary.n_train)} images d'entraînement, {format_int(summary.n_val)} de validation, {format_int(summary.n_test)} de test interne.</li>
                <li>Images RGB {summary.image_size} × {summary.image_size}, dix descriptions par image.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Le résumé du dataset est indisponible.")

with dataset_right:
    if summary:
        st.markdown(
            f"""
            <div class="av-card">
              <span class="av-badge av-badge-gold">Répartition</span>
              <h3 class="av-card-title" style="margin-top:0.8rem;">Ce que voit le modèle</h3>
              <div class="av-analysis-grid" style="grid-template-columns:1fr 1fr;">
                <div class="av-analysis-item">
                  <div class="av-analysis-value">{summary.n_supervised_classes}</div>
                  <div class="av-analysis-label">Classes Seen</div>
                </div>
                <div class="av-analysis-item">
                  <div class="av-analysis-value">{summary.n_zero_shot_classes}</div>
                  <div class="av-analysis-label">Classes Unseen</div>
                </div>
                <div class="av-analysis-item">
                  <div class="av-analysis-value">{format_int(summary.n_train)}</div>
                  <div class="av-analysis-label">Images train</div>
                </div>
                <div class="av-analysis-item">
                  <div class="av-analysis-value">{format_int(summary.n_test)}</div>
                  <div class="av-analysis-label">Images test interne</div>
                </div>
              </div>
              <p class="av-small av-muted" style="margin-top:0.9rem;">
                L'interface ne classe que parmi les 150 classes Seen. Les 50 classes
                Unseen ne sont jamais proposées à l'utilisateur.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------
# Modalités
# --------------------------------------------------------------------------
section_header(
    "Les modalités",
    "Deux représentations complémentaires",
    "L'image capture la forme et le plumage ; le texte précise des indices fins "
    "que la résolution 128 × 128 peut rendre difficiles à voir.",
)
modality_cols = st.columns(2, gap="large")
with modality_cols[0]:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge">Image</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">MobileNetV3-Small</h3>
          <p class="av-card-text">
            Backbone préentraîné sur ImageNet, puis affiné sur CUB-200-2011.
            La tête produit un vecteur de 512 dimensions via GAP 576,
            Linear 576→512 et Hardswish.
          </p>
          <ul class="av-list">
            <li>Entrée RGB 128 × 128, normalisation ImageNet.</li>
            <li>1 299 382 paramètres pour la branche Image-only.</li>
            <li>Aucune augmentation au moment de l'inférence.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with modality_cols[1]:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge">Texte</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">TF-IDF + E2 MLP</h3>
          <p class="av-card-text">
            Les descriptions sont nettoyées, privées des stop words anglais puis
            vectorisées par un TF-IDF ajusté sur le train Seen. La branche E2
            projette ce vecteur en 256 dimensions.
          </p>
          <ul class="av-list">
            <li>Vocabulaire TF-IDF de 15 073 termes.</li>
            <li>Moyenne des vecteurs de l'image, puis normalisation L2.</li>
            <li>3 897 494 paramètres pour la branche Text-only E2.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Architecture F2
# --------------------------------------------------------------------------
section_header(
    "L'architecture",
    "F2 · Early Fusion",
    "F2 combine les deux branches gelées. Seules ses couches de fusion sont "
    "apprises, ce qui limite le nombre de paramètres.",
)
arch_left, arch_right = st.columns([1.05, 0.95], gap="large")
with arch_left:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge av-badge-forest">Modèle retenu</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">Une décision jointe</h3>
          <p class="av-card-text">
            Les vecteurs image et texte sont normalisés séparément, concaténés,
            puis passés dans un petit réseau de décision.
          </p>
          <div class="av-analysis-grid">
            <div class="av-analysis-item">
              <div class="av-analysis-value">768</div>
              <div class="av-analysis-label">Dimensions concaténées</div>
            </div>
            <div class="av-analysis-item">
              <div class="av-analysis-value">236 950</div>
              <div class="av-analysis-label">Paramètres F2</div>
            </div>
            <div class="av-analysis-item">
              <div class="av-analysis-value">150</div>
              <div class="av-analysis-label">Classes de sortie</div>
            </div>
          </div>
          <p class="av-small av-muted" style="margin-top:0.9rem;">
            LayerNorm(512) + LayerNorm(256) → concat 768 → Linear 768→256 →
            GELU → Dropout 0.30 → Linear 256→150.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with arch_right:
    st.markdown(pipeline_html(), unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Résultats internes
# --------------------------------------------------------------------------
section_header(
    "Les résultats",
    "F2 sur le Test interne",
    "1 329 images, 150 classes, un seul passage après sélection. Ces valeurs "
    "mesurent la performance sur le test interne du projet, pas sur un benchmark externe.",
)
if metrics:
    kpi_grid(
        [
            (format_percent(metrics.fusion.accuracy, 2), "Accuracy", "Test interne"),
            (format_percent(metrics.fusion.f1_macro, 2), "F1 macro", "150 classes"),
            (format_percent(metrics.fusion.f1_weighted, 2), "F1 pondéré", "Selon les effectifs"),
            (format_percent(metrics.fusion.top3, 2), "Top-3", "Bonne espèce dans le trio"),
            (format_percent(metrics.fusion.top5, 2), "Top-5", "Bonne espèce dans le top 5"),
        ]
    )

    def _row(name: str, item: ModelMetrics, highlight: bool = False) -> str:
        klass = ' class="av-highlight"' if highlight else ""
        badge = ' <span class="av-badge av-badge-forest">Retenu</span>' if highlight else ""
        return (
            f"<tr{klass}>"
            f'<td class="av-model-cell">{html.escape(name)}{badge}</td>'
            f"<td>{format_percent(item.accuracy, 2)}</td>"
            f"<td>{format_percent(item.f1_macro, 2)}</td>"
            f"<td>{format_percent(item.f1_weighted, 2)}</td>"
            f"<td>{format_percent(item.top3, 2)}</td>"
            f"<td>{format_percent(item.top5, 2)}</td>"
            "</tr>"
        )

    st.markdown(
        f"""
        <div class="av-table-wrap" style="margin-top:1.2rem;">
          <table class="av-table">
            <thead>
              <tr>
                <th>Modèle</th>
                <th>Accuracy</th>
                <th>F1 macro</th>
                <th>F1 pondéré</th>
                <th>Top-3</th>
                <th>Top-5</th>
              </tr>
            </thead>
            <tbody>
              {_row("Image-only · MobileNetV3", metrics.image_only)}
              {_row("Text-only · E2 TF-IDF", metrics.text_only)}
              {_row("F2 · Early Fusion", metrics.fusion, highlight=True)}
            </tbody>
          </table>
        </div>
        <p class="av-small av-muted" style="margin-top:0.55rem;">
          Résultats du Test interne pour les trois modèles, évalués sur les mêmes
          1 329 images. Le modèle F2 est celui utilisé par l'interface.
        </p>
        """,
        unsafe_allow_html=True,
    )
    callout(
        "Sélection et évaluation",
        "F2 a été sélectionné sur la validation uniquement. Le Test interne a été "
        "évalué une seule fois, après la sélection, avec le checkpoint seed 44. "
        "Le champ test_used_for_selection vaut false dans le manifeste.",
        tone="gold",
    )
else:
    st.info("Les rapports de métriques sont indisponibles.")

# --------------------------------------------------------------------------
# Protocole
# --------------------------------------------------------------------------
section_header(
    "La démarche",
    "Un protocole sans fuite du Test",
    "Les données de test n'ont jamais servi à choisir un modèle, un seuil ou un "
    "hyperparamètre.",
)
protocol_cols = st.columns(4, gap="small")
protocol = (
    ("01", "Splits", "Stratification 70 / 15 / 15 après retrait du doublon exact. Aucune fuite entre les splits."),
    ("02", "Branches", "Image-only et E2 sont entraînées sur le train, sélectionnées sur la validation."),
    ("03", "Fusion", "F2 apprend sur les représentations gelées. F1 et F2 sont comparées sur la validation."),
    ("04", "Test", "Le Test interne est ouvert une seule fois, après la sélection finale de F2."),
)
for column, (number, title, body) in zip(protocol_cols, protocol):
    with column:
        st.markdown(
            f"""
            <div class="av-card" style="padding:1.15rem;">
              <div class="av-kpi-value" style="font-size:1.25rem;">{number}</div>
              <div class="av-kpi-label" style="margin-top:0.5rem;">{html.escape(title)}</div>
              <p class="av-card-text" style="margin-top:0.45rem;">{html.escape(body)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------
# Limites
# --------------------------------------------------------------------------
section_header(
    "Les limites",
    "Ce que ces résultats ne disent pas",
    "Une démonstration académique doit exposer ses angles morts.",
)
limit_left, limit_right = st.columns([1.05, 0.95], gap="large")
with limit_left:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge av-badge-gold">À garder en tête</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">Limites du système</h3>
          <ul class="av-list">
            <li>Le modèle ne reconnaît que les 150 espèces Seen ; les 50 Unseen ne sont pas gérées.</li>
            <li>Le Test interne n'est pas une validation externe : il ne prouve pas la généralisation à d'autres datasets.</li>
            <li>Les scores softmax ne sont pas calibrés ; ils ordonnent les hypothèses, sans garantir une probabilité.</li>
            <li>La résolution 128 × 128 peut effacer des indices fins sur des oiseaux petits ou éloignés.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with limit_right:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge">Conditions d'usage</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">Un outil d'aide, pas un verdict</h3>
          <ul class="av-list">
            <li>Une image unique et 1 à 10 descriptions ; le modèle a été entraîné avec 10 descriptions par image.</li>
            <li>Aucune donnée de localisation, de date ou de comportement n'est utilisée.</li>
            <li>Le modèle ne remplace pas un ornithologue et ne doit pas guider une décision sensible.</li>
            <li>L'interface ne réentraîne rien et ne modifie aucun artefact du projet.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

callout(
    "Une lecture prudente",
    "Un Top-1 élevé sur le Test interne ne signifie pas que le modèle identifiera "
    "correctement une photographie hors distribution. Utilisez le classement comme "
    "une aide à l'observation, pas comme une identification certaine.",
)

# --------------------------------------------------------------------------
# CTA
# --------------------------------------------------------------------------
cta_left, cta_right = st.columns([1.45, 0.55], gap="large")
with cta_left:
    st.markdown(
        """
        <div class="av-card" style="background:linear-gradient(135deg,#234534,#1a3427);border-color:rgba(247,243,233,.08);">
          <div class="av-kicker" style="color:#c9d8c1;">Passer à la pratique</div>
          <h2 class="av-section-title" style="color:#fffdf7;margin-bottom:0.3rem;">Testez F2 sur une observation.</h2>
          <p style="margin:0;color:#c4d0c0;font-size:0.93rem;">
            Une image, quelques lignes en anglais, et le classement Top-5 s'affiche.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with cta_right:
    st.markdown('<div style="height:1.4rem;"></div>', unsafe_allow_html=True)
    if st.button(
        "Ouvrir la classification",
        type="primary",
        width="stretch",
        icon=":material/biotech:",
    ):
        st.switch_page("pages/1_Classification.py")

if data_error:
    st.caption("Certaines métriques n'ont pas pu être lues dans les rapports du projet.")

render_footer()
