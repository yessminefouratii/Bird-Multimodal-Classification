"""Illustrations et schémas HTML statiques de l'application."""

from __future__ import annotations

import base64
from functools import lru_cache

from services import config


@lru_cache(maxsize=8)
def _data_uri(path: str) -> str:
    data = (config.ASSETS_DIR / path).read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def feather_svg(size: int = 40) -> str:
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none"
         stroke="currentColor" stroke-width="1.7" stroke-linecap="round"
         stroke-linejoin="round" aria-hidden="true">
      <path d="M51 7C35 9 21 18 16 32c-3 8-2 15 1 21 8-2 15-6 21-13C45 32 49 19 51 7Z"/>
      <path d="M17 52c8-12 18-22 31-31"/>
      <path d="M29 34h10M24 41h8M33 27h7"/>
    </svg>
    """


@lru_cache(maxsize=1)
def hero_collage_html() -> str:
    goldfinch = _data_uri("hero_goldfinch.png")
    bluejay = _data_uri("hero_bluejay.png")
    tanager = _data_uri("hero_tanager.png")
    return f"""
    <div class="av-collage">
      <figure class="av-photo av-photo-main">
        <img src="{goldfinch}" alt="American Goldfinch, image de validation CUB-200-2011">
        <figcaption>American Goldfinch</figcaption>
      </figure>
      <figure class="av-photo av-photo-side">
        <img src="{bluejay}" alt="Blue Jay, image de validation CUB-200-2011">
        <figcaption>Blue Jay</figcaption>
      </figure>
      <figure class="av-photo av-photo-side">
        <img src="{tanager}" alt="Scarlet Tanager, image de validation CUB-200-2011">
        <figcaption>Scarlet Tanager</figcaption>
      </figure>
      <div class="av-collage-caption">Images du jeu de validation CUB-200-2011</div>
    </div>
    """


def pipeline_html() -> str:
    return """
    <div class="av-pipeline">
      <div class="av-pipe-row">
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Image</span>
          <strong>RGB 128 × 128</strong>
          <small>Resize + normalisation ImageNet</small>
        </div>
        <div class="av-pipe-arrow">→</div>
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Branche gelée</span>
          <strong>MobileNetV3-Small</strong>
          <small>GAP 576 → Linear 576→512 → Hardswish</small>
        </div>
        <div class="av-pipe-arrow">→</div>
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Représentation</span>
          <strong>v512</strong>
          <small>Vecteur visuel de dimension 512</small>
        </div>
      </div>

      <div class="av-pipe-row">
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Texte</span>
          <strong>Descriptions EN</strong>
          <small>Nettoyage + retrait des stop words</small>
        </div>
        <div class="av-pipe-arrow">→</div>
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Branche gelée</span>
          <strong>TF-IDF → E2 MLP</strong>
          <small>15 073 → Linear 15 073→256 → ReLU</small>
        </div>
        <div class="av-pipe-arrow">→</div>
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Représentation</span>
          <strong>h256</strong>
          <small>Vecteur textuel de dimension 256</small>
        </div>
      </div>

      <div class="av-pipe-merge">
        <span>Concaténation 512 + 256 = 768</span>
        <strong>F2 · Early Fusion</strong>
        <span>LayerNorm → Linear 768→256 → GELU → Dropout → Linear 256→150</span>
      </div>

      <div class="av-pipe-out">
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Sortie</span>
          <strong>150 logits</strong>
          <small>Scores bruts du modèle</small>
        </div>
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Post-traitement</span>
          <strong>Softmax</strong>
          <small>Scores non calibrés</small>
        </div>
        <div class="av-pipe-node">
          <span class="av-pipe-tag">Interface</span>
          <strong>Top-5</strong>
          <small>Classement des espèces candidates</small>
        </div>
      </div>
    </div>
    """
