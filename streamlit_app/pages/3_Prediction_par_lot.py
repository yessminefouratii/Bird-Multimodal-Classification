"""Prédiction par lot — Classification d'un dataset (nouvelle section F2)."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd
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
from services.batch_prediction import (  # noqa: E402
    BATCH_OUTPUT_COLUMNS,
    BatchImageLibrary,
    BatchObservation,
    REQUIRED_CSV_SEMANTICS,
    duplicate_identifiers,
    output_csv_bytes,
    read_csv_table,
    run_batch_prediction,
)
from services.inference import InferenceError  # noqa: E402
from services.prediction import ArtifactError  # noqa: E402
from services.project_data import ProjectDataError  # noqa: E402
from services.runtime import get_model_bundle  # noqa: E402

logger = logging.getLogger(__name__)

configure_page("Prédiction par lot — BirdVision AI")
apply_theme()
render_sidebar()

page_header(
    "Fusion multimodale F2 · dataset",
    "Prédiction par lot — Classification d'un dataset",
    "Importez un CSV, associez chaque observation à une image JPG/PNG et une "
    "description en anglais, puis classez tout le dataset en une seule opération.",
)
st.caption(
    "Modèle de production F2 seed 44 · 150 espèces Seen · prétraitement d'évaluation "
    "exact · scores softmax bruts non calibrés · aucune description n'est inventée."
)

with st.expander("Format attendu du CSV et des images", icon=":material/info:"):
    st.markdown(
        """
        **Une ligne = une observation.** Aucun nom de colonne n'est imposé :
        sélectionnez explicitement les colonnes réelles du fichier.

        Colonnes à sélectionner (obligatoires pour F2) :

        | Rôle | Contenu requis |
        |---|---|
        | **Identifiant** | `ID`, `image_id`, `observation_id`, etc. ; identifiant d'origine |
        | **Image** | Nom ou chemin relatif du fichier, par exemple `foo.jpg`, `images/foo.jpg`, `foo.png` |
        | **Description** | 1 à 10 lignes de description en anglais, non vide ; aucune reformulation automatique |

        **Sources d'images :** archive **ZIP** ou import **multiple** JPG, JPEG, PNG.
        Le CSV ne lit aucun chemin arbitraire sur le disque : les images sont
        recherchées uniquement dans les fichiers importés. Si plusieurs images
        portent le même nom, indiquez le chemin relatif complet dans le ZIP.

        **Sortie CSV :** `""" + "`, `".join(BATCH_OUTPUT_COLUMNS) + """`.
        Les observations en erreur restent dans le tableau ; les autres sont traitées.
        """
    )
    st.markdown(
        "\n".join(f"- `{key}` : {value}" for key, value in REQUIRED_CSV_SEMANTICS.items())
    )

uploaded_csv = st.file_uploader(
    "Fichier CSV des observations",
    type=["csv"],
    accept_multiple_files=False,
    key="batch_csv",
    max_upload_size=50,
    help="CSV avec une observation par ligne. Encodage UTF-8 conseillé ; virgule ou point-virgule.",
)

if uploaded_csv is None:
    st.info("Ajoutez un fichier CSV pour commencer.")
    render_footer()
    st.stop()

csv_error = None
frame = None
try:
    frame = read_csv_table(uploaded_csv.getvalue())
except (ValueError, UnicodeError) as exc:
    csv_error = str(exc)

if csv_error:
    st.error(csv_error, icon=":material/error:")
    render_footer()
    st.stop()

assert frame is not None

st.subheader("Aperçu du CSV")
preview_left, preview_right = st.columns([1.4, 0.6], gap="large")
with preview_left:
    st.dataframe(frame.head(20), width="stretch", hide_index=True)
    st.caption(f"Aperçu : {min(20, len(frame))} première(s) ligne(s) sur {len(frame)}.")
with preview_right:
    st.metric("Observations", len(frame))
    st.metric("Colonnes", len(frame.columns))
    st.caption("Colonnes détectées")
    st.dataframe(pd.DataFrame({"Colonne": frame.columns}), width="stretch", hide_index=True)

st.subheader("Association des colonnes")
columns = list(frame.columns)
column_labels = {column: column for column in columns}

# Suggestions pratiques, sans imposer ni renommer les colonnes.
def _guess(options: list[str], keywords: tuple[str, ...], fallback_index: int = 0) -> str:
    lowered = {option.casefold(): option for option in options}
    for keyword in keywords:
        if keyword in lowered:
            return lowered[keyword]
    for option in options:
        normalized = option.casefold().replace(" ", "_").replace("-", "_")
        if any(keyword in normalized for keyword in keywords):
            return option
    return options[min(fallback_index, len(options) - 1)]


observation_col = st.selectbox(
    "Colonne contenant l'identifiant de l'observation",
    options=columns,
    index=columns.index(_guess(columns, ("id", "image_id", "observation_id", "identifier"), 0)),
    key="batch_observation_col",
)
image_col = st.selectbox(
    "Colonne contenant le chemin ou le nom de l'image",
    options=columns,
    index=columns.index(_guess(columns, ("image", "image_path", "image_file", "filename", "file_name", "image_name"), 0)),
    key="batch_image_col",
)
description_col = st.selectbox(
    "Colonne contenant la description textuelle",
    options=columns,
    index=columns.index(
        _guess(columns, ("description", "description_original", "caption", "description_clean", "text"), 0)
    ),
    key="batch_description_col",
)

# Les noms de colonnes détectés peuvent être renommés par l'utilisateur dans
# un CSV externe ; ici la sélection explicite reste la source de vérité.
if observation_col not in columns or image_col not in columns or description_col not in columns:
    st.error("Une colonne obligatoire est absente ou invalide.")
    render_footer()
    st.stop()

identifier_values = frame[observation_col].astype(str).map(str.strip).tolist()
duplicated_ids = duplicate_identifiers(identifier_values)
if duplicated_ids:
    st.warning(
        f"Identifiant(s) dupliqué(s) : {', '.join(sorted(duplicated_ids)[:12])}. "
        "Ces observations seront signalées en erreur ; les autres pourront être traitées.",
        icon=":material/warning:",
    )

st.subheader("Images associées")
image_source_col, image_source_help = st.columns([1.2, 0.8], gap="large")
with image_source_col:
    zip_upload = st.file_uploader(
        "Archive ZIP contenant les images",
        type=["zip"],
        accept_multiple_files=False,
        key="batch_images_zip",
        max_upload_size=500,
        help="JPG, JPEG ou PNG dans le ZIP. Aucune extraction sur le disque.",
    )
    multiple_images = st.file_uploader(
        "Ou importer plusieurs images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_images_multiple",
        max_upload_size=15,
        help="Images JPG, JPEG ou PNG. L'association utilise le nom ou le chemin du CSV.",
    )
with image_source_help:
    st.caption("Source unique ou double")
    st.markdown(
        """
        - `foo.jpg` → `foo.jpg`
        - `images/foo.jpg` → `images/foo.jpg` ou `foo.jpg` si unique
        - Correspondance insensible à la casse
        - Images introuvables / illisibles : erreur par observation
        - Formats acceptés : JPG, JPEG, PNG
        - Taille maximale par image : 15 Mo
        """
    )

has_image_source = bool(zip_upload is not None or multiple_images)
missing_required = {
    "Identifiant": observation_col,
    "Image": image_col,
    "Description": description_col,
}
if not has_image_source:
    st.info("Ajoutez une archive ZIP ou plusieurs images.")

ready = bool(observation_col and image_col and description_col and has_image_source)

# Vérifications globales non destructives : les problèmes par observation sont
# ensuite signalés individuellement, sans interrompre les autres lignes.
empty_description_count = int((frame[description_col].astype(str).map(str.strip) == "").sum())
empty_image_count = int((frame[image_col].astype(str).map(str.strip) == "").sum())
if empty_description_count:
    st.warning(f"{empty_description_count} observation(s) sans description ; elles seront en erreur, pas remplies artificiellement.")
if empty_image_count:
    st.warning(f"{empty_image_count} observation(s) sans nom d'image ; elles seront en erreur.")

batch_size = st.number_input(
    "Taille des mini-batches internes",
    min_value=1,
    max_value=64,
    value=8,
    step=1,
    help="Traitement interne en mini-batches pour limiter la mémoire CPU. Une seule opération est lancée par l'utilisateur.",
)

launch = st.button(
    "Lancer la classification du dataset",
    type="primary",
    width="stretch",
    icon=":material/playlist_play:",
    key="batch_launch",
    disabled=not ready,
)

if launch:
    observations: list[BatchObservation] = []
    for row_index, row in enumerate(frame.to_dict(orient="records"), start=1):
        observations.append(
            BatchObservation(
                order=row_index,
                identifier=str(row.get(observation_col, "")),
                image_reference=str(row.get(image_col, "")).strip(),
                description=str(row.get(description_col, "")),
            )
        )

    library = BatchImageLibrary()
    started = time.perf_counter()
    try:
        if zip_upload is not None:
            try:
                library.add_zip_bytes(zip_upload.getvalue())
            except ValueError as exc:
                # Le ZIP est signalé ; les observations non associées resteront
                # en erreur individuelle, sans interrompre les images multiples.
                st.error(str(exc), icon=":material/error:")
                logger.info("Archive ZIP batch invalide : %s", exc)

        for uploaded in multiple_images or []:
            name = uploaded.name
            # Fermeture par valeur du fichier courant ; pas de lecture paresseuse
            # après la fin d'itération Streamlit. `getvalue()` est appelé seulement
            # si l'image est demandée pour une observation.
            library.add_uploaded_file(name=name, reader=lambda uploaded=uploaded: uploaded.getvalue())

        progress_bar = st.progress(0.0, text="Démarrage…")
        progress_text = st.empty()

        def update_progress(done: int, total: int, message: str) -> None:
            fraction = float(done) / float(total) if total else 1.0
            progress_bar.progress(min(1.0, max(0.0, fraction)), text=message)
            progress_text.caption(message)

        with st.spinner("Chargement de F2 et classification du dataset…"):
            bundle = get_model_bundle()
            results = run_batch_prediction(
                bundle,
                observations,
                library,
                batch_size=int(batch_size),
                duplicate_ids=duplicated_ids,
                progress_callback=update_progress,
            )
        elapsed = time.perf_counter() - started
        n_total = len(results)
        n_success = sum(1 for result in results if result["Statut"] == "succès")
        n_errors = n_total - n_success
        st.session_state.batch_prediction_results = results
        st.session_state.batch_prediction_summary = {
            "n_total": n_total,
            "n_success": n_success,
            "n_errors": n_errors,
            "n_images_not_processed": n_total - n_success,
            "n_duplicate_ids": len(duplicated_ids),
            "elapsed_seconds": elapsed,
        }
    except (ArtifactError, ProjectDataError):
        logger.exception("Artefact F2 indisponible ou invalide pour le batch")
        st.error("Le modèle F2 n'a pas pu être chargé. Vérifiez les artefacts du projet.")
    except InferenceError:
        logger.exception("Erreur d'inférence batch")
        st.error("Le traitement par lot n'a pas pu aboutir. Les erreurs par observation sont conservées lorsque disponibles.")
    except Exception:
        logger.exception("Erreur inattendue pendant la prédiction par lot")
        st.error("Une erreur inattendue est survenue. Aucun artefact original n'a été modifié.")
    finally:
        library.close()

results = st.session_state.get("batch_prediction_results")
summary = st.session_state.get("batch_prediction_summary")

if results:
    st.subheader("Résultats du traitement")
    n_total = int(summary.get("n_total", len(results))) if summary else len(results)
    n_success = int(summary.get("n_success", 0)) if summary else 0
    n_errors = int(summary.get("n_errors", n_total - n_success)) if summary else n_total - n_success
    n_images_not_processed = int(summary.get("n_images_not_processed", n_total - n_success)) if summary else n_total - n_success
    n_duplicate_ids = int(summary.get("n_duplicate_ids", len(duplicated_ids))) if summary else len(duplicated_ids)
    elapsed = float(summary.get("elapsed_seconds", 0.0)) if summary else 0.0

    metric_cols = st.columns(5)
    metric_cols[0].metric("Total", n_total)
    metric_cols[1].metric("Réussies", n_success)
    metric_cols[2].metric("Erreurs", n_errors)
    metric_cols[3].metric("Images non abouties", n_images_not_processed)
    metric_cols[4].metric("Temps", f"{elapsed:.1f} s")
    if n_duplicate_ids:
        st.caption(f"{n_duplicate_ids} identifiant(s) dupliqué(s) détecté(s).")

    output_frame = pd.DataFrame(results, columns=BATCH_OUTPUT_COLUMNS)
    st.dataframe(
        output_frame,
        width="stretch",
        hide_index=True,
        column_config={
            "Confiance": st.column_config.NumberColumn("Confiance", format="%.4f", help="Score softmax brut non calibré."),
            "Top-3": st.column_config.TextColumn("Top-3", help="Trois classes + scores."),
            "Top-5": st.column_config.TextColumn("Top-5", help="Cinq classes + scores."),
            "Statut": st.column_config.TextColumn("Statut"),
            "Erreur": st.column_config.TextColumn("Erreur"),
        },
    )

    st.download_button(
        "Télécharger les prédictions CSV",
        data=output_csv_bytes(results),
        file_name="birdvision_f2_batch_predictions.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
        key="batch_download",
    )

    successes = output_frame[output_frame["Statut"] == "succès"]
    if not successes.empty:
        st.subheader("Distribution des espèces prédites")
        distribution = successes["Espèce prédite"].value_counts().rename_axis("Espèce").reset_index(name="Nombre")
        st.bar_chart(distribution, x="Espèce", y="Nombre", width="stretch")

    failed = output_frame[output_frame["Statut"] != "succès"]
    if not failed.empty:
        with st.expander("Observations en erreur", icon=":material/error:"):
            st.dataframe(failed[["ID", "Image", "Erreur"]], width="stretch", hide_index=True)

render_footer()
