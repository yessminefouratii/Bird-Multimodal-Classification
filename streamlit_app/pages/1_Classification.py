"""Page de classification multimodale."""

from __future__ import annotations

import hashlib
import html
import logging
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
    configure_page,
    page_header,
    render_footer,
    render_sidebar,
)
from components.results import render_empty_result, render_prediction  # noqa: E402
from services.inference import InferenceError, predict_bird  # noqa: E402
from services.prediction import ArtifactError  # noqa: E402
from services.preprocessing import InputError, load_image_bytes, preprocess_text  # noqa: E402
from services.project_data import ProjectDataError  # noqa: E402
from services.runtime import get_model_bundle  # noqa: E402

logger = logging.getLogger(__name__)

configure_page("Classification — Avifaune")
apply_theme()
render_sidebar()

EXAMPLES = (
    (
        "Petit oiseau jaune",
        "This bird has a bright yellow body with black wings and a small dark cap.\n"
        "It has a short conical beak and a white patch on the wing.\n"
        "The tail is notched and the legs are pale pink.",
    ),
    (
        "Grand oiseau blanc",
        "A large white bird with a long orange bill and black wingtips.\n"
        "It has a rounded head, a heavy body and short dark legs.\n"
        "The bird is usually seen near water.",
    ),
    (
        "Colibri iridescent",
        "A small hummingbird with a green back and an iridescent red throat.\n"
        "The beak is long, thin and straight.\n"
        "The tail is dark and slightly forked.",
    ),
)


def _set_text(key: str, value: str) -> None:
    st.session_state[key] = value


def _reset_analysis() -> None:
    st.session_state.prediction_result = None
    st.session_state.prediction_signature = None
    st.session_state.analysis_nonce = int(st.session_state.get("analysis_nonce", 0)) + 1


if "analysis_nonce" not in st.session_state:
    st.session_state.analysis_nonce = 0
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "prediction_signature" not in st.session_state:
    st.session_state.prediction_signature = None

nonce = int(st.session_state.analysis_nonce)
upload_key = f"upload_{nonce}"
text_key = f"description_{nonce}"

page_header(
    "Classification multimodale",
    "Analyse d'une observation",
    "Importez une photographie, ajoutez jusqu'à dix descriptions en anglais, "
    "puis lancez l'analyse. F2 restitue un Top-5 parmi les 150 espèces Seen.",
)
st.caption(
    "150 espèces reconnues · scores softmax non calibrés · aucun entraînement "
    "n'est effectué dans l'interface."
)

left, right = st.columns([1.02, 0.98], gap="large")

current_result = None

with left:
    with st.container(border=True, key="av_image_card"):
        st.markdown(
            '<div class="av-step-label"><span>01</span> Image</div>'
            '<h3 class="av-input-title">Photographie de l\'oiseau</h3>'
            '<p class="av-input-help">Un seul sujet, cadré et visible. '
            "Formats JPG, JPEG ou PNG, 15 Mo maximum.</p>",
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Photographie de l'oiseau",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            key=upload_key,
            label_visibility="collapsed",
            max_upload_size=15,
            help="Le fichier est traité localement, sans envoi vers un service externe.",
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
                logger.exception("Erreur inattendue de décodage d'image")
                image_error = "Cette image n'a pas pu être lue."
                st.error(image_error, icon=":material/broken_image:")
            else:
                st.image(
                    image_payload.image,
                    width="stretch",
                    alt=f"Photographie importée : {Path(image_payload.filename).name}",
                )
                name = Path(image_payload.filename).name
                st.markdown(
                    f"""
                    <div class="av-meta-grid">
                      <div class="av-meta-item">
                        <span class="av-meta-label">Fichier</span>
                        <span class="av-meta-value" title="{html.escape(name)}">{html.escape(name)}</span>
                      </div>
                      <div class="av-meta-item">
                        <span class="av-meta-label">Dimensions</span>
                        <span class="av-meta-value">{image_payload.width} × {image_payload.height} px</span>
                      </div>
                      <div class="av-meta-item">
                        <span class="av-meta-label">Taille</span>
                        <span class="av-meta-value">{html.escape(image_payload.size_label)}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if image_payload.warning:
                    st.caption(image_payload.warning)
        else:
            st.caption("Aucun fichier sélectionné.")

    with st.container(border=True, key="av_text_card"):
        st.markdown(
            '<div class="av-step-label"><span>02</span> Description</div>'
            '<h3 class="av-input-title">Décrivez l\'oiseau en anglais</h3>'
            '<p class="av-input-help">Une description par ligne, de 1 à 10 lignes. '
            "Le modèle a été entraîné sur des annotations en anglais.</p>",
            unsafe_allow_html=True,
        )
        description = st.text_area(
            "Descriptions de l'oiseau",
            key=text_key,
            height=215,
            placeholder=(
                "Exemple :\n"
                "This bird has a bright yellow body with black wings.\n"
                "It has a short conical beak and a white patch on the wing."
            ),
            label_visibility="collapsed",
        )
        line_count = len([line for line in str(description).splitlines() if line.strip()])
        count_col, clear_col = st.columns([3.2, 1.0])
        with count_col:
            st.caption(f"{line_count} description(s) · {len(str(description))} caractères")
        with clear_col:
            st.button(
                "Effacer",
                type="tertiary",
                width="stretch",
                key=f"clear_text_{nonce}",
                on_click=_set_text,
                args=(text_key, ""),
                disabled=not bool(str(description).strip()),
            )

        with st.expander("Exemples et conseils de rédaction", icon=":material/edit_note:"):
            st.markdown(
                """
                <p class="av-small av-muted" style="margin:0 0 0.5rem;">
                  Décrivez la taille, les couleurs, le bec, les ailes, la queue et
                  les pattes. Évitez de nommer l'espèce : le modèle doit inférer.
                </p>
                <ul class="av-list" style="margin-top:0;">
                  <li>Langue anglaise, comme les annotations CUB-200-2011.</li>
                  <li>Une ligne = une description ; 10 lignes reproduisent les conditions d'entraînement.</li>
                  <li>Les lignes ne contenant que des mots vides sont ignorées.</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )
            example_cols = st.columns(3)
            for index, (label, example) in enumerate(EXAMPLES, start=1):
                with example_cols[index - 1]:
                    st.caption(f"Exemple {index} · {label}")
                    st.markdown(
                        f'<p class="av-small av-muted" style="min-height:4.5rem;">'
                        f"{html.escape(example.splitlines()[0])}…</p>",
                        unsafe_allow_html=True,
                    )
                    st.button(
                        f"Utiliser l'exemple {index}",
                        type="secondary",
                        width="stretch",
                        key=f"example_{index}_{nonce}",
                        on_click=_set_text,
                        args=(text_key, example),
                    )

    analyze = st.button(
        "Analyser l'oiseau",
        type="primary",
        width="stretch",
        icon=":material/search:",
        key=f"analyze_{nonce}",
    )

    if analyze:
        st.session_state.prediction_result = None
        st.session_state.prediction_signature = None
        issues: list[str] = []
        if uploaded is None:
            issues.append("Ajoutez une photographie de l'oiseau.")
        elif image_error:
            issues.append(image_error)
        if not str(description).strip():
            issues.append("Ajoutez au moins une description en anglais.")

        for issue in issues:
            st.error(issue, icon=":material/error:")

        if not issues and image_payload is not None:
            signature = hashlib.sha256(
                uploaded.getvalue() + b"\x00" + str(description).encode("utf-8")
            ).hexdigest()
            try:
                with st.spinner("Chargement du modèle et analyse multimodale…"):
                    bundle = get_model_bundle()
                    text_payload = preprocess_text(str(description), bundle.vectorizer)
                    current_result = predict_bird(bundle, image_payload, text_payload)
                st.session_state.prediction_result = current_result
                st.session_state.prediction_signature = signature
            except InputError as exc:
                st.error(str(exc), icon=":material/error:")
            except (ArtifactError, ProjectDataError):
                logger.exception("Artefact F2 indisponible ou invalide")
                st.error(
                    "Le modèle F2 n'a pas pu être chargé. Vérifiez que les artefacts "
                    "du projet sont présents, puis réessayez.",
                    icon=":material/error:",
                )
            except InferenceError:
                logger.exception("Erreur d'inférence")
                st.error(
                    "L'analyse n'a pas pu aboutir. Réessayez avec une autre image "
                    "ou une autre description.",
                    icon=":material/error:",
                )
            except Exception:
                logger.exception("Erreur inattendue pendant l'analyse")
                st.error(
                    "Une erreur inattendue est survenue. Réessayez ou redémarrez l'application.",
                    icon=":material/error:",
                )

with right:
    st.markdown('<div class="av-step-label"><span>03</span> Résultat</div>', unsafe_allow_html=True)

    stored_result = st.session_state.prediction_result
    stored_signature = st.session_state.prediction_signature
    current_signature = None
    if uploaded is not None and image_error is None:
        current_signature = hashlib.sha256(
            uploaded.getvalue() + b"\x00" + str(description).encode("utf-8")
        ).hexdigest()

    if current_result is not None:
        render_prediction(current_result)
    elif stored_result is not None and current_signature == stored_signature:
        render_prediction(stored_result)
    else:
        if stored_result is not None and uploaded is not None:
            st.info(
                "Les entrées ont changé depuis la dernière analyse. Lancez une "
                "nouvelle analyse pour obtenir un résultat à jour.",
                icon=":material/info:",
            )
        render_empty_result()

    if current_result is not None or stored_result is not None:
        fresh = current_result is not None or current_signature == stored_signature
        st.button(
            "Nouvelle analyse" if fresh else "Réinitialiser l'analyse",
            type="secondary",
            width="stretch",
            icon=":material/restart_alt:",
            key=f"restart_{nonce}",
            on_click=_reset_analysis,
        )

render_footer()
