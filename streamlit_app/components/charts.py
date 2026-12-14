"""Graphiques Altair de l'interface."""

from __future__ import annotations

import altair as alt
import pandas as pd

from services.inference import PredictionResult


def top5_frame(result: PredictionResult) -> pd.DataFrame:
    """Prépare les cinq lignes affichées, dans l'ordre du classement."""
    return pd.DataFrame(
        [
            {
                "rank": item.rank,
                "rank_label": f"{item.rank:02d} · {item.display_name}",
                "species": item.display_name,
                "score": item.score,
                "score_label": f"{100 * item.score:.1f} %".replace(".", ","),
            }
            for item in result.top5
        ]
    )


def build_top5_chart(result: PredictionResult) -> alt.Chart:
    frame = top5_frame(result).copy()
    frame["label_x"] = frame["score"] + 0.012

    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=6, height=23)
        .encode(
            x=alt.X(
                "score:Q",
                scale=alt.Scale(domain=[0, 1.08]),
                axis=alt.Axis(
                    title=None,
                    format="%",
                    values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    grid=False,
                    domain=False,
                    ticks=False,
                    labelColor="#7b877d",
                    labelFontSize=10,
                ),
            ),
            y=alt.Y(
                "rank_label:N",
                sort=alt.SortField(field="rank", order="ascending"),
                axis=alt.Axis(
                    title=None,
                    domain=False,
                    ticks=False,
                    labelColor="#405448",
                    labelFont="Segoe UI",
                    labelFontSize=11,
                    labelPadding=8,
                ),
            ),
            color=alt.Color(
                "score:Q",
                scale=alt.Scale(range=["#d7e2d0", "#8fa98c", "#1f3d2e"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("rank:O", title="Rang"),
                alt.Tooltip("species:N", title="Espèce"),
                alt.Tooltip("score:Q", title="Score", format=".1%"),
            ],
        )
    )
    labels = (
        alt.Chart(frame)
        .mark_text(align="left", dx=2, fontSize=10, color="#405448")
        .encode(
            x=alt.X("label_x:Q", scale=alt.Scale(domain=[0, 1.08])),
            y=alt.Y(
                "rank_label:N",
                sort=alt.SortField(field="rank", order="ascending"),
            ),
            text=alt.Text("score_label:N"),
        )
    )
    return (
        (bars + labels)
        .properties(height=215)
        .configure_view(stroke=None)
        .configure(background="transparent")
    )
