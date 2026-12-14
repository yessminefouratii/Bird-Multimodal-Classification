"""Avifaune — accueil de l'interface de classification multimodale."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _path in (APP_DIR, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.layout import (  # noqa: E402
    apply_theme,
    callout,
    configure_page,
    feature_grid,
    kpi_grid,
    render_footer,
    render_sidebar,
    section_header,
)
from components.visuals import hero_collage_html, pipeline_html  # noqa: E402
from services.project_data import (  # noqa: E402
    ProjectDataError,
    format_percent,
    load_dataset_summary,
    load_project_metrics,
)


configure_page("Avifaune — Classification multimodale des oiseaux")
apply_theme()
render_sidebar()

try:
    metrics = load_project_metrics()
    summary = load_dataset_summary()
    metrics_error = False
except ProjectDataError:
    metrics = None
    summary = None
    metrics_error = True

n_species = str(summary.n_species) if summary else "200"
n_seen = str(summary.n_supervised_classes) if summary else "150"
n_images = f"{summary.n_images:,}".replace(",", " ") if summary else "11 787"
fusion_accuracy = format_percent(metrics.fusion.accuracy, 2) if metrics else "—"
n_test = f"{metrics.fusion.n:,}".replace(",", " ") if metrics else "1 329"

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
left, right = st.columns([1.04, 0.96], gap="large")

with left:
    st.markdown(
        """
        <div class="av-hero-copy">
          <div class="av-eyebrow">CUB-200-2011 · Projet Master</div>
          <h1 class="av-hero-title">Identifier un oiseau, en croisant <em>l'image</em> et <em>le texte</em>.</h1>
          <p class="av-hero-sub">
            Une interface de démonstration qui réunit une photographie et une
            description en anglais pour proposer les cinq espèces les plus
            plausibles parmi 150 classes vues à l'entraînement.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cta_left, cta_right = st.columns([1.35, 1.0])
    with cta_left:
        if st.button(
            "Analyser un oiseau",
            type="primary",
            width="stretch",
            icon=":material/biotech:",
            key="home_cta_classify",
        ):
            st.switch_page("pages/1_Classification.py")
    with cta_right:
        if st.button(
            "Découvrir le projet",
            type="secondary",
            width="stretch",
            key="home_cta_about",
        ):
            st.switch_page("pages/2_A_propos.py")
    st.markdown(
        '<div class="av-hero-note">Modèle F2 seed 44 · sélection sur validation · '
        "Test interne évalué une seule fois</div>",
        unsafe_allow_html=True,
    )

with right:
    st.markdown(hero_collage_html(), unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Chiffres clés
# --------------------------------------------------------------------------
kpi_grid(
    [
        (n_species, "Espèces au catalogue", f"{n_seen} classes Seen · 50 Unseen"),
        ("2", "Modalités exploitées", "Image RGB + description textuelle"),
        (n_images, "Images CUB-200-2011", "Après retrait du doublon exact"),
        (fusion_accuracy, "Précision du F2", f"Test interne · {n_test} images"),
    ]
)
if metrics_error:
    st.caption("Les rapports de métriques sont momentanément indisponibles.")

# --------------------------------------------------------------------------
# Deux modalités, une décision
# --------------------------------------------------------------------------
section_header(
    "Pourquoi deux modalités",
    "Un signal seul ne suffit pas",
    "La forme, la couleur et le plumage sont utiles ; la description apporte "
    "le bec, la queue, les pattes et le comportement. F2 apprend à les combiner.",
)
feature_grid(
    [
        (
            "01",
            "Vision",
            "MobileNetV3-Small préentraîné sur ImageNet, affiné sur CUB-200-2011. "
            "Le backbone produit une représentation visuelle de 512 dimensions.",
        ),
        (
            "02",
            "Langage",
            "Les descriptions sont nettoyées, vectorisées par TF-IDF puis projetées "
            "par la branche E2 en un vecteur de 256 dimensions.",
        ),
        (
            "03",
            "Fusion",
            "F2 normalise chaque modalité, concatène les deux représentations et "
            "apprend une décision jointe sur les 150 espèces Seen.",
        ),
    ],
)

# --------------------------------------------------------------------------
# Le modèle retenu
# --------------------------------------------------------------------------
section_header(
    "Le modèle retenu",
    "F2 · Early Fusion",
    "Un modèle compact de 236 950 paramètres, sélectionné sur la validation "
    "parmi les fusions comparées pendant la Phase 4.",
)
model_left, model_right = st.columns([1.02, 0.98], gap="large")
with model_left:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge av-badge-gold">Modèle de production</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">Une fusion réellement apprise</h3>
          <p class="av-card-text">
            F2 ne moyenne pas deux scores : il normalise les représentations
            image et texte, les concatène en 768 dimensions, puis les fait passer
            par un petit réseau de décision.
          </p>
          <ul class="av-list">
            <li>LayerNorm(512) sur le vecteur visuel, LayerNorm(256) sur le vecteur textuel.</li>
            <li>Concaténation 768 → Linear 768→256 → GELU → Dropout 0.30 → Linear 256→150.</li>
            <li>Branches Image-only et Text-only E2 gelées pendant l'apprentissage de F2.</li>
            <li>Sélection sur la validation ; Test interne évalué une seule fois après sélection.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with model_right:
    st.markdown(pipeline_html(), unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Résultats internes
# --------------------------------------------------------------------------
section_header(
    "Résultats",
    "Les chiffres du Test interne",
    "F2 seed 44, évalué sur 1 329 images et 150 classes. Ces résultats ne "
    "constituent pas une validation externe.",
)
if metrics:
    kpi_grid(
        [
            (format_percent(metrics.fusion.accuracy, 2), "Accuracy", "Test interne"),
            (format_percent(metrics.fusion.f1_macro, 2), "F1 macro", "Moyenne des 150 classes"),
            (format_percent(metrics.fusion.f1_weighted, 2), "F1 pondéré", "Sensible aux effectifs"),
            (format_percent(metrics.fusion.top3, 2), "Top-3", "Espèce correcte dans le trio"),
            (format_percent(metrics.fusion.top5, 2), "Top-5", "Espèce correcte dans le top 5"),
        ]
    )
    callout(
        "Lecture honnête des résultats",
        "Le modèle a été sélectionné uniquement sur la validation. Le Test interne "
        "a servi une seule fois, après la sélection, pour mesurer la performance "
        "finale. Il ne s'agit pas d'un benchmark externe.",
        tone="gold",
    )
else:
    st.info("Les rapports de métriques sont indisponibles pour le moment.")

# --------------------------------------------------------------------------
# Périmètre
# --------------------------------------------------------------------------
section_header(
    "Périmètre",
    "Ce que l'application fait — et ne fait pas",
    "Une démonstration académique doit rendre ses limites visibles.",
)
scope_left, scope_right = st.columns(2, gap="large")
with scope_left:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge">Couvert</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">Dans le périmètre</h3>
          <ul class="av-list">
            <li>Classer une image JPG, JPEG ou PNG parmi 150 espèces vues.</li>
            <li>Combiner l'image avec 1 à 10 descriptions en anglais.</li>
            <li>Afficher un Top-5 et des scores softmax bruts.</li>
            <li>Refuser les fichiers invalides et les textes sans terme exploitable.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with scope_right:
    st.markdown(
        """
        <div class="av-card">
          <span class="av-badge av-badge-gold">Hors périmètre</span>
          <h3 class="av-card-title" style="margin-top:0.8rem;">Ce que le modèle ne fait pas</h3>
          <ul class="av-list">
            <li>Reconnaître les 50 espèces Unseen du zero-shot.</li>
            <li>Garantir une identification scientifique ou vétérinaire.</li>
            <li>Fournir des probabilités calibrées.</li>
            <li>Remplacer l'avis d'un ornithologue.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Appel à l'action
# --------------------------------------------------------------------------
cta_col, button_col = st.columns([1.55, 0.45], gap="large")
with cta_col:
    st.markdown(
        """
        <div class="av-card" style="background:linear-gradient(135deg,#234534,#1a3427);border-color:rgba(247,243,233,.08);">
          <div class="av-kicker" style="color:#c9d8c1;">Démonstration</div>
          <h2 class="av-section-title" style="color:#fffdf7;margin-bottom:0.35rem;">Essayez le pipeline complet.</h2>
          <p style="margin:0;color:#c4d0c0;font-size:0.94rem;">
            Importez une photographie, décrivez l'oiseau en anglais et observez
            le classement produit par F2.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with button_col:
    st.markdown('<div style="height:1.4rem;"></div>', unsafe_allow_html=True)
    if st.button(
        "Lancer l'analyse",
        type="primary",
        width="stretch",
        icon=":material/arrow_forward:",
        key="home_cta_bottom",
    ):
        st.switch_page("pages/1_Classification.py")

render_footer()
