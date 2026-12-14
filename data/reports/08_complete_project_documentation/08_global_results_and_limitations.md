# 08 — Résultats globaux, discussion et limites

**But :** prendre du recul sur l'ensemble du projet, comparer ce qui est
comparable, et expliciter les limites méthodologiques.
**Sources :** tous les rapports de `data/reports/` (phases 1–7).

---

## 1. Tableau global

### 1.1 Modèles supervisés (150 classes Seen)

| Modèle | Jeu | Images | Accuracy | F1 macro | F1 pondéré | Top-3 | Top-5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Image-only | Test interne | 1 329 | 44,70 % | 44,40 % | 44,34 % | 64,71 % | 72,69 % |
| Text-only E1 | Validation | 1 328 | 67,39 % | 66,83 % | 66,75 % | 83,43 % | 88,70 % |
| Text-only E2 | Test interne | 1 329 | 68,70 % | 67,98 % | 68,07 % | 86,00 % | 90,37 % |
| Text-only E4 | Validation | 1 328 | 66,87 % | 66,43 % | 66,32 % | 84,04 % | 90,44 % |
| Text-only E3 | Validation | 1 328 | 32,91 % | 29,45 % | 29,42 % | 53,39 % | 63,18 % |
| F1 tardive | Validation | 1 328 | 73,80 % | 73,69 % | 73,62 % | 89,31 % | 92,92 % |
| F3 (moy. 3 seeds) | Validation | 1 328 | 67,85 %* | 67,25 % | — | 84,29 %* | 89,11 %* |
| **F2 seed 44** | **Test interne** | **1 329** | **71,48 %** | **70,71 %** | **70,81 %** | **88,64 %** | **91,95 %** |

\* Moyenne approximative des trois seeds F3 ; les valeurs exactes sont dans
`seed_metrics.csv`.

> **Attention.** Les lignes Validation et Test ne sont pas directement
> comparables : la Validation a servi à sélectionner, elle est optimiste. Les
> seules comparaisons strictes sont celles faites **sur le même Test** (section 2).

### 1.2 Zéro-shot (50 classes Unseen)

| Variante | Images | Top-1 | Top-3 | Top-5 | F1 macro |
|---|---:|---:|---:|---:|---:|
| ZS-1 (1 prompt) | 2 933 | 68,91 % | 89,84 % | 95,09 % | 67,10 % |
| **ZS-2 (7 prompts)** | **2 933** | **69,11 %** | **90,56 %** | **95,33 %** | **67,41 %** |

Le zéro-shot n'est **pas** comparable aux modèles supervisés : 50 classes,
aucun entraînement sur les classes, autre jeu d'images.

---

## 2. Comparaisons strictement comparables (même Test interne)

| Modèle | Accuracy | F1 macro | Top-5 | Δ Accuracy vs texte |
|---|---:|---:|---:|---:|
| Image-only | 44,70 % | 44,40 % | 72,69 % | −24,00 pt |
| Text-only E2 | 68,70 % | 67,98 % | 90,37 % | référence |
| **F2 seed 44** | **71,48 %** | **70,71 %** | **91,95 %** | **+2,78 pt** |

### 2.1 Matrice des gains

| | Image | Texte | F2 |
|---|---:|---:|---:|
| **Image** | — | −24,00 pt | −26,78 pt |
| **Texte** | +24,00 pt | — | −2,78 pt |
| **F2** | **+26,78 pt** | **+2,78 pt** | — |

### 2.2 Sous-ensemble strict (373 images)

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| Texte E2 | 64,08 % | 57,08 % |
| **F2** | **66,22 %** | **63,43 %** |
| Gain F2 | **+2,14 pt** | **+6,35 pt** |

Le gain de la fusion **survit** au retrait des textes mémorisés. C'est un
argument fort en faveur de la complémentarité des modalités.

```mermaid
flowchart LR
    I[Image seule<br/>44,70%] --> F[F2<br/>71,48%]
    T[Texte seul<br/>68,70%] --> F
    F --> S[Strict<br/>66,22%]
    T --> TS[Strict<br/>64,08%]
    F --> C[Gain vs texte<br/>+2,78 pt]
    S --> CS[Gain strict<br/>+6,35 pt F1]
```

**Écart utilisé dans tout le document :**

$$
\Delta_{\text{points}} = 100 \times \left( M_{F2} - M_{\text{référence}} \right)
$$

**F1 macro :**

$$
F1_{\text{macro}} = \frac{1}{150}\sum_{c=1}^{150}
\frac{2 P_c R_c}{P_c + R_c}
$$

---

## 3. Significativité statistique

| Comparaison | Δ observé | IC 95 % | Test | Conclusion |
|---|---:|---|---:|---|
| F2 vs F1 (F1 macro, Validation) | +1,78 pt | [−0,01 ; +3,59] | McNemar p = 0,0826 | **Non significatif** |
| F2 vs Texte (F1 macro, Validation) | +6,07 pt | [+4,07 ; +8,08] | McNemar p = 4,78e−8 | Significatif |
| F1 vs Texte (F1 macro, Validation) | +4,28 pt | [+2,79 ; +5,90] | McNemar p = 4,04e−7 | Significatif |
| ZS-2 vs ZS-1 (accuracy, 2 933 images) | +0,20 pt | [−0,51 ; +0,92] | Bootstrap | **Non significatif** |
| ZS-2 vs ZS-1 (F1 macro) | +0,31 pt | [−0,43 ; +1,09] | Bootstrap | **Non significatif** |

### 3.1 Ce qu'on peut dire

- La fusion dépasse **clairement** le texte seul.
- La fusion précoce (F2) est **le meilleur choix selon la règle prédéfinie**.
- Le gain F2 vs F1 est **petit et non significatif** à cette taille d'échantillon.
- Les deux variantes de prompts CLIP sont **équivalentes statistiquement**.

### 3.2 Ce qu'on ne peut pas dire

- « F2 est significativement meilleur que F1 » : non.
- « ZS-2 est meilleur que ZS-1 » : non.
- « Le modèle atteint 71 % en général » : seulement sur ce Test interne.
- « Les scores sont des probabilités fiables » : non, ECE = 0,239.

---

## 4. Discussion : pourquoi la fusion fonctionne

### 4.1 Complémentarité des modalités

| Information | Image | Texte |
|---|---|---|
| Silhouette globale | ✅ | ❌ |
| Couleur du plumage | ✅ | ✅ |
| Forme du bec | Partielle (128×128) | ✅ |
| Comportement / habitat | ❌ | ✅ |
| Posture | ✅ | Partielle |
| Détail fin (œil, pattes) | ❌ | ✅ |

Le texte est **plus informatif** (68,70 % vs 44,70 %), mais l'image apporte des
indices que le texte ne contient pas. La fusion exploite cette complémentarité.

### 4.2 Pourquoi le gain reste modeste

1. **Branches gelées** : F2 ne peut pas réapprendre l'image pour la tâche de
   fusion.
2. **Texte déjà très fort** : 68,70 %, proche du plafond accessible avec des
   descriptions génériques.
3. **6 197 images** : F2 sur-ajuste vite (meilleure époque 2).
4. **Fusion simple** : une seule couche cachée de 256 unités.
5. **Redondance** : une partie de l'information image est déjà dans le texte.

### 4.3 Pourquoi F3 échoue

La porte s'effondre vers 0 (moyenne 0,0048). F3 utilise presque uniquement le
texte, et devient une copie dégradée de E2. Trois causes probables :

- **Déséquilibre initial** : le texte est déjà meilleur, donc la porte apprend
  vite à le préférer ;
- **Pas de régularisation de la porte** : rien ne pousse à explorer l'image ;
- **Trop peu de données** : 6 197 exemples pour apprendre un partage par image.

### 4.4 Pourquoi le texte domine

Les descriptions CUB nomment explicitement les caractères discriminants :
couleur, bec, queue, pattes, comportement. À 128×128, l'image perd les détails
fins. Le texte est donc un **raccourci supervisé** vers l'information utile.

---

## 5. Forces méthodologiques du projet

| Force | Preuve |
|---|---|
| Audit réel du dataset | Associations et ordre des tenseurs vérifiés |
| Splits étanches | Intersections d'IDs = 0, classes disjointes |
| Pas de fuite TF-IDF | Vectoriseur ajusté sur Train uniquement |
| Sélection sur Validation | Aucune décision sur le Test |
| Test évalué une seule fois | `test_evaluated_once = true`, 163 contrôles |
| Branches gelées | Hashes vérifiés avant extraction |
| Analyse stricte | 373 images sans correspondance textuelle |
| Analyse d'erreurs post hoc | Sans rechargement de modèle |
| Zéro-shot scellé | Prédictions gelées avant labels |
| Intégrité Phase 5 | 415 artefacts antérieurs inchangés |
| Documentation reproductible | Configs JSON, manifests, hashes |

---

## 6. Limites, classées par type

### 6.1 Validité interne

| Limite | Détail |
|---|---|
| Une seule graine de production | F2 seed 44 ; pas de variance de re-run |
| Sélection sur 1 328 images | Optimisme de sélection |
| Meilleure époque très précoce | Sur-ajustement rapide |
| Pas de calibration | ECE 0,239 |
| Test unique | Pas de validation croisée |

### 6.2 Validité externe

| Limite | Détail |
|---|---|
| Test interne uniquement | Pas de benchmark externe |
| CUB-200-2011 seulement | Pas d'autres datasets |
| 128×128 | Résolution basse |
| Texte anglais | Biais linguistique |
| Photos cadrées | Les images CUB sont déjà centrées sur l'oiseau |
| 200 espèces nord-américaines | Pas de couverture mondiale |

### 6.3 Validité de construit

| Limite | Détail |
|---|---|
| `Sayornis` est un genre | Label plus grossier qu'une espèce |
| Descriptions génériques | « brown wings, white belly » |
| Répétitions textuelles | 2 413 descriptions traversent les splits |
| F1 par espèce instable | Support 6–9 au Test |
| Confiance ≠ probabilité | Scores non calibrés |

### 6.4 Validité statistique

| Limite | Détail |
|---|---|
| 1 329 images | IC de ~5 points |
| Comparaisons multiples | Holm appliqué, mais puissance faible |
| Bootstrap descriptif | Ne remplace pas un test externe |
| Pas de correction pour la sélection | Le gagnant est optimiste |

### 6.5 Reproductibilité

| Limite | Détail |
|---|---|
| Versions non verrouillées | `requirements.txt` sans `pip freeze` |
| Dépendances Phase 5 absentes | `transformers` non déclaré |
| CPU uniquement | Temps d'exécution long |
| Chemins absolus | Propres à la machine |
| Pas de git | Pas d'historique de versions |
| README obsolète | Phases 3–7 annoncées « à venir » |

---

## 7. Contradictions et zones d'ombre

| # | Sujet | Constat | Résolution |
|---|---|---|---|
| 1 | README vs réalité | Phases 3–7 « à venir » alors qu'elles existent | Le code et les artefacts font foi |
| 2 | Phase 2 « en attente de validation » | Aucun document de validation formelle | Validation implicite par usage aval |
| 3 | `requirements.txt` | `transformers`, `huggingface_hub`, `psutil` absents | Dépendances réelles constatées dans l'environnement |
| 4 | Tenseur 8 855 vs 8 854 images | Doublon 40339 non réécrit | La table finale n'utilise que 8 854 lignes |
| 5 | ZS-2 gain +0,20 vs +0,23 | Observé vs moyenne bootstrap | Les deux sont reportés |
| 6 | ECE 0,239 vs confiance 0,516 | Validation, pas Test | L'ECE n'est pas recalculé sur Test |
| 7 | `Sayornis` à 0 % | Label de genre | Explication partielle, pas totale |
| 8 | Notebook 06 absent | Phase 5 numérotée 07 | Convention de nommage |

---

## 8. Ce qu'il faudrait pour un système réel

| Besoin | Pourquoi |
|---|---|
| Résolution 224–384 | Détails fins |
| Fine-tuning des branches | Meilleure adaptation |
| Calibration (température) | Scores fiables |
| Rejet d'inconnu | Ne pas classer n'importe quoi |
| Détection d'oiseau | Éviter les photos sans oiseau |
| Validation externe | Estimer la vraie généralisation |
| Ensemble de modèles | Réduire la variance |
| Données multilingues | Utilisation internationale |
| Audit taxonomique | Corriger les labels de genre |
| Tests automatisés | Garantir le comportement |

---

## 9. Travaux futurs

1. **Résolution supérieure** : réentraîner MobileNetV3 ou EfficientNet en 224×224.
2. **Fine-tuning conjoint** : dégeler les branches pendant la fusion, avec un LR
   très faible.
3. **Fusion par attention** : remplacer la porte scalaire par une attention
   multi-têtes, avec régularisation.
4. **Calibration** : température scaling apprise sur Validation.
5. **Zéro-shot supervisé** : few-shot CLIP avec 1, 5 ou 10 exemples par classe.
6. **Comparaison d'encodeurs** : SigLIP, OpenCLIP, DINOv2 + texte.
7. **Validation croisée** : 5 folds sur les 150 classes.
8. **Analyse d'incertitude** : conformal prediction.
9. **Application** : rejet d'images hors distribution, mode bilingue.
10. **Reproductibilité** : `pip freeze`, Docker, graines fixées partout.

---

## 10. Conclusion générale

Le projet démontre, avec des artefacts réels et un protocole contrôlé, que :

1. **la modalité textuelle est plus informative que l'image** sur CUB-200-2011
   (68,70 % vs 44,70 %) ;
2. **la fusion des deux modalités apporte un gain réel** (+2,78 pt d'accuracy,
   +2,73 pt de F1, +6,35 pt de F1 sur le sous-ensemble strict) ;
3. **une fusion apprise (F2) est préférable à une moyenne de scores (F1)** selon
   la règle de sélection, même si le gain n'est pas statistiquement significatif ;
4. **une fusion à portes (F3) échoue** par effondrement du gate ;
5. **CLIP zéro-shot reconnaît les 50 espèces Unseen** à 69,11 % de Top-1, très
   au-dessus du hasard, avec des erreurs structurées par similarité taxonomique.

La contribution principale n'est pas un score record : c'est un **protocole
expérimental honnête**, avec audit du dataset, splits étanches, sélection sur
Validation, Test scellé, analyse stricte, scellement des labels zéro-shot et
vérification d'intégrité. Les limites sont documentées, pas masquées.

---

## 11. Chiffres à retenir pour la soutenance

| Chiffre | Sens |
|---|---|
| **11 787** | Images après nettoyage |
| **117 870** | Descriptions |
| **150 / 50** | Classes Seen / Unseen |
| **6 197 / 1 328 / 1 329** | Train / Val / Test |
| **2 933** | Images zéro-shot |
| **44,70 %** | Accuracy image seule |
| **68,70 %** | Accuracy texte seul |
| **71,48 %** | Accuracy F2 |
| **70,71 %** | F1 macro F2 |
| **91,95 %** | Top-5 F2 |
| **69,11 %** | Top-1 CLIP zéro-shot |
| **95,33 %** | Top-5 CLIP zéro-shot |
| **236 950** | Paramètres F2 |
| **151 277 313** | Paramètres CLIP |
| **0,239** | ECE Validation |
| **p = 0,0826** | McNemar F2 vs F1 |

---

## 12. Vérifications restantes

| Point | Statut |
|---|---|
| ECE sur le Test | Non calculé |
| Variance de re-run de F2 | Non mesurée |
| Sensibilité aux prompts CLIP | Non mesurée |
| Audit taxonomique des labels de genre | Non réalisé |
| Test `AppTest` relancé | Non exécuté pendant la mission |
| Reproductibilité sur une autre machine | Non testée |
| `pip freeze` complet | Absent du dépôt |
| Documentation de l'origine GloVe | Absente |
| Validation formelle de la Phase 2 | Absente |
