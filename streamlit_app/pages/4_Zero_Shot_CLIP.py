"""Zero-Shot Bird Classification — CLIP (nouvelle section individuelle)."""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import altair as alt
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
for _path in (APP_DIR, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from components.layout import (  # noqa: E402
    apply_theme,
    configure_page,
    page_header,
    render_footer,
    render_sidebar,
)
from services.clip_zero_shot import (  # noqa: E402
    CLIP_N_CLASSES,
    CLIP_VARIANT,
    ClipZeroShotError,
    clip_result_frame,
    get_clip_zero_shot_bundle,
    predict_clip_zero_shot,
    provenance,
)
from services.preprocessing import InputError, load_image_bytes  # noqa: E402

logger = logging.getLogger(__name__)

configure_page("Zero-Shot Bird Classification — CLIP")
apply_theme()
render_sidebar()

page_header(
    "Phase 5 · CLIP ViT-B/32",
    "Zero-Shot Bird Classification — CLIP",
    "Importez une image d'oiseau potentiellement Unseen. CLIP compare l'image "
    "aux représentations textuelles des 50 classes candidates sans entraînement.",
)
st.caption(
    f"Modèle gelé `openai/clip-vit-base-patch32` · protocole **{CLIP_VARIANT}** · "
    f"{CLIP_N_CLASSES} classes Unseen · Top-5 · similarité cosinus non calibrée."
)

uploaded = st.file_uploader(
    "Image d'oiseau",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    key="clip_zero_shot_upload",
    max_upload_size=15,
    help="Une seule image. JPG, JPEG ou PNG, 15 Mo maximum, 30 mégapixels maximum.",
)

image_payload = None
image_error = None
if uploaded is not None:
    try:
        image_payload = load_image_bytes(uploaded.getvalue(), uploaded.name)
    except InputError as exc:
        image_error = str(exc)
        st.error(image_error, icon=":material/broken_image:")
    except Exception:
        logger.exception("Erreur inattendue de décodage CLIP")
        image_error = "Cette image n'a pas pu être lue."
        st.error(image_error, icon=":material/broken_image:")

image_col, result_col = st.columns([1.02, 0.98], gap="large")

with image_col:
    with st.container(border=True):
        st.markdown('<div class="av-step-label"><span>01</span> Image</div>', unsafe_allow_html=True)
        st.markdown("### Image importée")
        if image_payload is not None:
            st.image(image_payload.image, width="stretch", alt=f"Image importée : {Path(image_payload.filename).name}")
            meta_left, meta_mid, meta_right = st.columns(3)
            meta_left.metric("Largeur", f"{image_payload.width} px")
            meta_mid.metric("Hauteur", f"{image_payload.height} px")
            meta_right.metric("Taille", image_payload.size_label)
            if image_payload.warning:
                st.caption(image_payload.warning)
        else:
            st.caption("Aucune image sélectionnée. Un seul oiseau, cadré et visible.")

    analyze = st.button(
        "Identifier en Zero-Shot",
        type="primary",
        width="stretch",
        icon=":material/search:",
        key="clip_zero_shot_analyze",
        disabled=not (image_payload is not None and not image_error),
    )

    with st.expander("Comment CLIP classe cette image", icon=":material/help:"):
        st.markdown(
            """
            CLIP compare la représentation visuelle de l'image avec les
            représentations textuelles des espèces candidates. La classe ayant
            le score de similarité le plus élevé est proposée comme prédiction.

            Les candidats sont les **50 classes Unseen** de la Phase 5. Les 150
            classes Seen du modèle F2 ne sont pas mélangées. Aucun label du
            dataset, aucune description de l'image et aucun exemple d'entraînement
            n'est utilisé pour influencer la prédiction.

            Le protocole ZS-2 calcule un prototype textuel par espèce à partir de
            sept formulations en anglais, puis moyenne les embeddings normalisés
            et re-normalise le prototype. Le score affiché est une **similarité
            cosinus**, **non une probabilité calibrée**.
            """
        )

if "clip_zero_shot_result" not in st.session_state:
    st.session_state.clip_zero_shot_result = None
    st.session_state.clip_zero_shot_signature = None

current_signature = None
if uploaded is not None and image_error is None:
    current_signature = hashlib.sha256(uploaded.getvalue() + b"\x00" + uploaded.name.encode("utf-8")).hexdigest()

current_result = None
if analyze:
    st.session_state.clip_zero_shot_result = None
    st.session_state.clip_zero_shot_signature = None
    if image_payload is not None:
        try:
            with st.spinner("Chargement de CLIP et comparaison avec les 50 espèces…"):
                bundle = get_clip_zero_shot_bundle(CLIP_VARIANT)
                current_result = predict_clip_zero_shot(bundle, image_payload)
            st.session_state.clip_zero_shot_result = current_result
            st.session_state.clip_zero_shot_signature = current_signature
        except ClipZeroShotError:
            logger.exception("Erreur pipeline CLIP zéro-shot")
            st.error(
                "La prédiction CLIP n'a pas pu aboutir. Vérifiez les artefacts "
                "CLIP de la Phase 5 et réessayez."
            )
        except Exception:
            logger.exception("Erreur inattendue pendant la prédiction CLIP")
            st.error("Une erreur inattendue est survenue. Réessayez ou redémarrez l'application.")

stored_result = st.session_state.clip_zero_shot_result
stored_signature = st.session_state.clip_zero_shot_signature

with result_col:
    st.markdown('<div class="av-step-label"><span>02</span> Top-5</div>', unsafe_allow_html=True)
    st.markdown("### Espèce proposée")

    result = current_result
    if result is None and stored_result is not None and current_signature == stored_signature:
        result = stored_result

    if result is None:
        st.markdown(
            """
            <div class="av-empty" style="min-height:390px;">
              <h3>La prédiction CLIP apparaîtra ici</h3>
              <p>Importez une image puis lancez l'identification Zero-Shot.</p>
              <div class="av-empty-steps">
                <span class="av-empty-step">50 classes Unseen</span>
                <span class="av-empty-step">CLIP ViT-B/32</span>
                <span class="av-empty-step">Top-5 cosinus</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        predicted = result.predicted
        st.markdown(
            f"""
            <div class="av-result">
              <div class="av-result-kicker"><span>Espèce prédite</span><span>{result.variant}</span></div>
              <div class="av-result-species">{predicted.display_name}</div>
              <div class="av-result-code">CUB-200-2011 · Unseen · species_id {predicted.species_id}</div>
              <div class="av-result-score-row">
                <span class="av-result-score">{predicted.score:.4f}</span>
                <span class="av-result-score-label">similarité cosinus brute</span>
              </div>
              <div class="av-result-margin">Écart avec le 2e score : {result.margin:.4f}</div>
              <div class="av-result-note">
                Score de similarité non calibré, non probabilité. CLIP choisit
                toujours une classe parmi les 50 espèces Unseen.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        frame = clip_result_frame(result)
        chart_frame = frame.copy()
        chart_frame["rank_label"] = chart_frame["Rang"].map(lambda rank: f"{int(rank):02d}") + " · " + chart_frame["Espèce"]
        chart_frame["score_label"] = chart_frame["Score cosinus"].map(lambda value: f"{value:.4f}")
        bars = (
            alt.Chart(chart_frame)
            .mark_bar(cornerRadiusEnd=6, height=23, color="#2e806a")
            .encode(
                x=alt.X("Score cosinus:Q", title="Similarité cosinus"),
                y=alt.Y("rank_label:N", sort=alt.SortField(field="Rang", order="ascending"), title=None),
                tooltip=[
                    alt.Tooltip("Rang:O", title="Rang"),
                    alt.Tooltip("Espèce:N", title="Espèce"),
                    alt.Tooltip("Score cosinus:Q", title="Score", format=".4f"),
                ],
            )
        )
        labels = (
            alt.Chart(chart_frame)
            .mark_text(align="left", dx=4, fontSize=10, color="#34413d")
            .encode(
                x=alt.X("Score cosinus:Q"),
                y=alt.Y("rank_label:N", sort=alt.SortField(field="Rang", order="ascending")),
                text=alt.Text("score_label:N"),
            )
        )
        # x max left to Altair; scores need not sum to one.
        st.altair_chart((bars + labels).properties(height=250), width="stretch", theme=None)
        st.dataframe(
            frame[["Rang", "Espèce", "Nom CUB", "Score cosinus"]],
            width="stretch",
            hide_index=True,
            column_config={"Score cosinus": st.column_config.NumberColumn(format="%.4f")},
        )

st.caption(
    "Provenance : " + provenance()["model_id"] + " · revision `" + provenance()["revision"] + "`. "
    "Aucun fine-tuning, aucun artefact expérimental n'est modifié."
)

render_footer()
