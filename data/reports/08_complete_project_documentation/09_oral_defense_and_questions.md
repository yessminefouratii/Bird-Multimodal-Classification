# 09 — Soutenance orale : script, 76 questions et réponses

**Usage :** ce document se lit en trois temps.
1. Le **script** (section 1) donne une présentation complète de 12–14 minutes.
2. Les **76 questions** (section 2) sont classées par thème, avec une réponse
   courte et mémorisable, puis un détail optionnel.
3. Le **glossaire** (section 3) et les **explications en derja** (section 4)
   servent à reformuler simplement les concepts difficiles.

> **Conseil.** En soutenance, commencez toujours par la réponse courte, puis
> ajoutez un chiffre exact. Un jury retient mieux « 71,48 % sur 1 329 images »
> qu'une explication abstraite.

---

## 1. Script complet de présentation

### Diapositive 1 — Titre (30 s)

> Bonjour. Je présente BirdVision AI, un projet de classification multimodale
> d'espèces d'oiseaux sur le dataset CUB-200-2011. L'objectif est de combiner
> une photographie et une description textuelle pour identifier une espèce parmi
> 150 classes supervisées, et d'évaluer séparément la capacité d'un modèle
> zéro-shot à reconnaître 50 espèces jamais vues.

### Diapositive 2 — Problème et motivation (1 min)

> La classification fine d'oiseaux est difficile : beaucoup d'espèces se
> ressemblent, et une seule modalité est souvent insuffisante. L'image donne la
> silhouette et les couleurs, mais à basse résolution elle perd le bec, l'œil ou
> les pattes. La description textuelle nomme explicitement ces caractères.
> La question centrale est donc : **la fusion apporte-t-elle un gain réel ?**

### Diapositive 3 — Dataset et audit (1 min 30)

> CUB-200-2011 contient 11 788 images et 117 880 descriptions, soit 10
> descriptions par image, réparties en 200 espèces. J'ai d'abord audité le
> dataset : identifiants uniques, alignement image-texte, ordre des tenseurs,
> intégrité des images. Un doublon exact a été détecté entre les images 40195 et
> 40339, de l'espèce Pigeon_Guillemot ; j'ai retiré 40339. Le dataset final
> contient donc 11 787 images et 117 870 descriptions.
>
> Le split officiel sépare 150 classes Seen et 50 classes Unseen. Les 150 classes
> Seen sont découpées au niveau image en 6 197 Train, 1 328 Validation et 1 329
> Test, avec des intersections d'identifiants nulles.

### Diapositive 4 — Prétraitement (1 min 30)

> Les images sont ramenées à 128×128, normalisées avec les statistiques
> ImageNet, car MobileNetV3 a été pré-entraîné avec ces statistiques. En
> entraînement, j'ajoute un recadrage aléatoire modéré, un flip horizontal et un
> léger jitter de couleur. En validation et test, aucune augmentation.
>
> Pour le texte, deux représentations sont préparées. Un TF-IDF appris
> uniquement sur les 61 970 descriptions de Train, avec des bigrammes, un
> vocabulaire de 15 073 termes. Et des séquences GloVe de 50 dimensions,
> tronquées à 32 tokens, qui couvrent 98,07 % des descriptions.

### Diapositive 5 — Phase 3 image (1 min)

> Le modèle image est MobileNetV3-Small, pré-entraîné sur ImageNet, avec une
> tête Dropout-Linear-Hardswish-Dropout-Linear. Il totalise 1 299 382 paramètres.
> L'entraînement se fait en deux temps : 5 époques de warm-up avec le backbone
> gelé, puis 15 époques de fine-tuning en dégelant les deux derniers blocs.
> La sélection se fait sur le F1 macro de Validation. Le meilleur checkpoint est
> à l'époque 14 du fine-tuning, avec 44,41 % de F1 macro en Validation. Sur le
> Test interne, le modèle atteint 44,70 % d'accuracy et 44,40 % de F1 macro.
> C'est au-dessus du hasard, mais clairement insuffisant seul.

### Diapositive 6 — Phase 3 texte (1 min 30)

> Quatre modèles texte sont comparés. E1, TF-IDF avec LinearSVC, atteint 66,83 %
> de F1 macro. E2, TF-IDF avec un MLP 15 073 → 256 → 150, atteint 69,41 %.
> E3, GloVe moyen avec MLP, s'effondre à 29,45 %, car la moyenne perd l'ordre des
> mots. E4, un TextCNN avec attention sur les 10 descriptions, atteint 66,43 %.
> Le modèle retenu est E2, avec 3 897 494 paramètres. Sur le Test, il obtient
> 68,70 % d'accuracy et 67,98 % de F1 macro.
>
> Le texte dépasse donc l'image de 24 points. Mais sur le sous-ensemble strict,
> où aucune description de Test n'existe à l'identique dans Train, le F1 chute à
> 57,08 %. Une partie de la performance textuelle est de la mémorisation.

### Diapositive 7 — Phase 4 fusion (2 min)

> La Phase 4 compare trois fusions, avec les branches gelées. F1 est une fusion
> tardive : une moyenne pondérée des probabilités, sans apprentissage, avec un
> α image de 0,25. Elle atteint 73,69 % de F1 macro en Validation.
>
> F2 est une fusion précoce : LayerNorm sur les deux représentations,
> concaténation en 768 dimensions, puis Linear 768 → 256, GELU, Dropout,
> Linear 256 → 150. Elle totalise 236 950 paramètres. Sur trois seeds, elle
> atteint 74,90 % de F1 macro en moyenne, soit +1,21 point sur F1, avec 3 seeds
> sur 3 au-dessus.
>
> F3 est une fusion à portes : elle apprend un poids par image entre les deux
> modalités. Mais les portes s'effondrent vers 0,0048 en moyenne : le modèle
> utilise presque uniquement le texte et atteint seulement 67,25 %. F3 est rejeté.
>
> La règle de sélection, fixée avant les résultats, exige +1 point de gain moyen,
> au moins 2 seeds sur 3, et une baisse strict inférieure à 2 points. F2 est le
> seul candidat admissible. La seed 44 est retenue avec 75,48 % de F1 macro en
> Validation.

### Diapositive 8 — Test final (1 min 30)

> Le Test interne a été scellé pendant tout le développement. Il est évalué une
> seule fois, après la sélection, par un script dédié qui vérifie l'intégrité du
> checkpoint et l'absence d'artefacts de Test antérieurs.
>
> F2 seed 44 atteint **71,48 % d'accuracy**, **70,71 % de F1 macro**,
> **88,64 % de Top-3** et **91,95 % de Top-5**. L'intervalle de confiance à 95 %
> de l'accuracy est [68,92 ; 73,97].
>
> Par rapport au texte seul, le gain est de +2,78 points d'accuracy et +2,73
> points de F1. Sur le sous-ensemble strict de 373 images, F2 conserve +6,35
> points de F1. C'est la preuve que la fusion apporte une information
> complémentaire, pas seulement de la mémorisation.
>
> Il faut être honnête : le gain F2 contre F1 tardive n'est pas statistiquement
> significatif. McNemar donne p = 0,0826, et l'intervalle de confiance du gain
> contient zéro.

### Diapositive 9 — Erreurs (1 min)

> Les 379 erreurs sont structurées. Les plus fréquentes opposent des espèces
> visuellement et taxonomiquement proches : Common_Raven vers Fish_Crow, 7 fois
> sur 9 ; Whip_poor_Will vers Chuck_wills_Widow, 6 fois sur 7 ; Barn_Swallow et
> Cliff_Swallow ; Common_Tern et Artic_Tern. Le modèle a appris de vrais indices,
> mais 128×128 ne suffit pas à séparer des espèces jumelles.
>
> Trois erreurs dépassent 80 % de confiance. La confiance n'est donc pas
> calibrée : l'ECE en Validation est de 0,239, avec une confiance moyenne de
> 0,516 pour une accuracy de 0,755. Le modèle est globalement sous-confiant,
> mais peut être sûr et faux.

### Diapositive 10 — Zéro-shot CLIP (1 min 30)

> La Phase 5 évalue CLIP ViT-B/32, gelé, sur les 50 classes Unseen. Le protocole
> est strict : les prédictions sont gelées et hachées avant que les labels ne
> soient lus. Douze contrôles sur douze passent, et 415 artefacts antérieurs sont
> inchangés.
>
> Deux variantes de prompts sont comparées. ZS-1 utilise un prompt unique ;
> ZS-2 moyenne sept formulations. ZS-2 atteint **69,11 % de Top-1**, 90,56 % de
> Top-3 et **95,33 % de Top-5**. C'est 34,6 fois le hasard sur 50 classes.
> L'écart avec ZS-1 est de +0,20 point, non significatif.
>
> Les erreurs sont taxonomiques : orioles, moucherolles, carouges. Le cas
> Sayornis à 0 % s'explique en partie par un label de genre, pas d'espèce.

### Diapositive 11 — Application (45 s)

> L'application Streamlit sert le vrai modèle F2. Elle vérifie le SHA-256 des
> trois checkpoints, reconstruit les architectures depuis le code source,
> applique exactement le prétraitement d'évaluation, et affiche un Top-5 avec
> les scores softmax. Elle est limitée aux 150 classes Seen et au texte anglais,
> et affiche explicitement qu'il ne s'agit pas d'un système de production.

### Diapositive 12 — Conclusion et limites (1 min)

> En conclusion : le texte seul est plus fort que l'image seule ; la fusion
> apporte un gain réel et reproductible ; F2 est le meilleur compromis ; F3
> échoue ; CLIP zéro-shot est très au-dessus du hasard.
>
> Les limites sont claires : Test interne de 1 329 images, une seule seed de
> production, confiance non calibrée, résolution 128×128, dépendances non
> verrouillées. Les résultats ne sont pas des scores de production, mais un
> protocole expérimental honnête et vérifiable.
>
> Merci. Je suis prêt à répondre à vos questions.

---

## 2. Questions du jury et réponses

### Thème A — Dataset (Q1–Q6)

**Q1. Pourquoi avoir choisi CUB-200-2011 ?**
**Réponse.** Parce que c'est un dataset **réellement multimodal** : 11 788 images,
10 descriptions par image, 200 espèces, avec un split officiel 150/50. Il permet
de tester la fusion et le zéro-shot sur les mêmes données.
**Détail.** Les descriptions CUB sont anglaises, structurées et descriptives
(couleur, bec, queue), ce qui est adapté à une branche texte.

**Q2. Pourquoi 150 classes supervisées et 50 non supervisées ?**
**Réponse.** C'est le split officiel de CUB. Les 150 classes `train_val` servent
à apprendre et à évaluer les modèles supervisés ; les 50 classes `test` sont
réservées au zéro-shot. L'intersection des classes est nulle.
**Détail.** Mélanger les deux aurait rendu le zéro-shot invalide, puisque le
modèle aurait vu les classes.

**Q3. Comment avez-vous vérifié l'alignement image ↔ texte ?**
**Réponse.** Par un audit exhaustif : identifiants uniques, 10 descriptions par
image, ordre des tenseurs vérifié en 64×64 et 128×128, par échantillons en
256×256, et alignement du fichier `.txt` ligne à ligne.
**Détail.** Sans ce contrôle, une accuracy correcte pourrait cacher un décalage
systématique des labels.

**Q4. Pourquoi retirer le doublon 40339 ?**
**Réponse.** Parce qu'il est **exactement identique** à l'image 40195 aux
résolutions 64, 128 et 256, avec la même espèce. Le garder aurait créé une fuite
entre sous-ensembles.
**Détail.** L'image 40195 est conservée dans le Test. Le tenseur d'origine garde
8 855 lignes, mais la table finale n'en utilise que 8 854.

**Q5. Les descriptions répétées sont-elles une fuite de données ?**
**Réponse.** Non, pas une fuite image ↔ label : aucune image n'est dans deux
splits. Mais 2 413 descriptions génériques traversent les splits, ce qui aide la
mémorisation textuelle.
**Détail.** C'est pour mesurer cet effet que le sous-ensemble strict a été créé :
373 images de Test sans correspondance textuelle exacte de même espèce dans Train.

**Q6. Pourquoi le nombre d'images est-il 11 787 et non 11 788 ?**
**Réponse.** À cause du doublon exact retiré. 11 788 − 1 = 11 787. Les
descriptions passent de 117 880 à 117 870.

### Thème B — Prétraitement (Q7–Q12)

**Q7. Pourquoi 128×128 et pas 224×224 ?**
**Réponse.** Pour tenir sur un CPU avec 14,88 Go de RAM et sans GPU. Les tenseurs
128×128 sont déjà fournis, et MobileNetV3-Small est léger.
**Détail.** C'est un compromis assumé : on perd des détails fins, ce qui explique
une partie des confusions entre espèces jumelles.

**Q8. Pourquoi normaliser avec ImageNet et pas avec les statistiques CUB ?**
**Réponse.** Parce que MobileNetV3-Small a été pré-entraîné avec les statistiques
ImageNet. Utiliser d'autres statistiques décalerait les activations.
**Détail.** Les statistiques CUB (moyenne [0,484, 0,493, 0,423]) sont calculées
et archivées, mais ne sont pas utilisées par le modèle pré-entraîné.

**Q9. Pourquoi ces augmentations précisément ?**
**Réponse.** Parce que les oiseaux CUB sont déjà centrés et cadrés. Un recadrage
modéré (75–100 %), un flip et un léger jitter suffisent, sans risquer de
supprimer le bec ou la tête.
**Détail.** Pas de rotation : elle crée des coins noirs qui pourraient être
appris comme artefact.

**Q10. Pourquoi ne pas augmenter la Validation et le Test ?**
**Réponse.** Parce qu'on veut une évaluation **déterministe et reproductible**.
L'augmentation en évaluation introduirait de l'aléa et changerait les métriques
à chaque exécution.

**Q11. Pourquoi max_len = 32 pour GloVe ?**
**Réponse.** Parce que 98,07 % des descriptions font 32 tokens ou moins. La
longueur médiane est de 15, la moyenne de 16,97.
**Détail.** 2 273 descriptions (1,93 %) sont tronquées, ce qui reste acceptable.

**Q12. Pourquoi les images ne sont-elles pas copiées ?**
**Réponse.** Les tables stockent le nom du tenseur et l'indice de ligne. Cela
économise plusieurs gigaoctets et garantit que la même image est utilisée partout.

### Thème C — TF-IDF et NLP (Q13–Q20)

**Q13. Expliquez TF-IDF simplement.**
**Réponse.** TF mesure la fréquence d'un terme dans une description ; IDF mesure
sa rareté dans tout le corpus. Un terme fréquent dans une description mais rare
globalement est très informatif. Le produit donne son poids.
**Formule.**
\[
w(t,d) = (1+\log \text{tf}(t,d)) \cdot
\left(\log\frac{1+N}{1+\text{df}(t)}+1\right)
\]

**Q14. Pourquoi des bigrammes (1,2) ?**
**Réponse.** Pour capturer des expressions comme « white belly » ou « black
wings », plus discriminantes que les mots isolés.
**Détail.** Le vocabulaire reste raisonnable : 15 073 termes.

**Q15. Pourquoi min_df = 2 et max_df = 0,95 ?**
**Réponse.** `min_df=2` retire les termes vus une seule fois, trop bruités.
`max_df=0,95` retire les termes présents dans plus de 95 % des descriptions,
trop génériques.
**Détail.** Cela réduit le vocabulaire sans perdre de signal utile.

**Q16. Pourquoi sublinear_tf = True ?**
**Réponse.** Pour compresser l'effet des répétitions : un terme répété 10 fois
n'est pas 10 fois plus important qu'un terme répété une fois.
**Détail.** On utilise \(1+\log(\text{tf})\) au lieu de \(\text{tf}\).

**Q17. Pourquoi ajuster le TF-IDF sur Train seulement ?**
**Réponse.** Pour éviter une fuite : si on ajustait sur Validation ou Test, le
vocabulaire et les IDF contiendraient de l'information des splits d'évaluation.
**Détail.** Validation, Test et zero-shot sont seulement `transform`és.

**Q18. Pourquoi moyenner les 10 descriptions ?**
**Réponse.** Le modèle doit produire **une prédiction par image**, pas par
description. La moyenne des 10 vecteurs TF-IDF, suivie d'une normalisation L2,
résume l'image.
**Détail.** La normalisation L2 évite qu'une description longue domine.

**Q19. Pourquoi TF-IDF bat GloVe ?**
**Réponse.** Parce que TF-IDF préserve les termes exacts et leur rareté, tandis
que la moyenne GloVe perd l'ordre des mots et les négations. Le vocabulaire
GloVe fourni est aussi très petit : 1 750 entrées.
**Chiffres.** E2 : 69,41 % ; E3 : 29,45 %.

**Q20. Pourquoi E4 (TextCNN) ne gagne-t-il pas ?**
**Réponse.** Parce qu'il est plus complexe mais sous-entraîné : 25 époques,
embeddings gelés, 81 367 paramètres entraînables, et des descriptions répétitives
qui limitent l'apprentissage de motifs fins.
**Chiffres.** E4 : 66,43 % contre 69,41 % pour E2.

### Thème D — Machine Learning (Q21–Q27)

**Q21. Pourquoi le F1 macro comme métrique principale ?**
**Réponse.** Parce qu'il traite chaque espèce avec le même poids, quelle que soit
sa fréquence. Avec 150 classes, l'accuracy seule peut masquer les classes
difficiles.
**Détail.** Le F1 combine précision et rappel :
\(F1 = 2PR/(P+R)\).

**Q22. Pourquoi pas l'accuracy seule ?**
**Réponse.** L'accuracy est dominée par les classes faciles et fréquentes. Le F1
macro force le modèle à être bon sur **chaque** espèce.
**Détail.** On rapporte quand même l'accuracy, pour la lisibilité.

**Q23. Qu'est-ce que le label smoothing ?**
**Réponse.** Au lieu de viser une probabilité de 1 pour la bonne classe, on vise
\(1-\varepsilon\) et on répartit \(\varepsilon\) sur les autres. Cela évite la
sur-confiance.
**Détail.** \(\varepsilon = 0{,}1\) dans ce projet.

**Q24. Pourquoi AdamW ?**
**Réponse.** Parce qu'il combine l'adaptation par paramètre d'Adam et une
régularisation L2 découplée, plus saine que l'Adam classique. C'est un choix
standard et stable.
**Détail.** LR 1e-3 pour les têtes, 1e-4 pour le backbone.

**Q25. Pourquoi l'arrêt anticipé sur Validation ?**
**Réponse.** Pour arrêter avant le sur-ajustement. On sauvegarde le meilleur F1
macro de Validation et on ignore les époques suivantes.
**Détail.** Patience de 4 pour l'image, 5 pour le texte, 8 pour la fusion.

**Q26. Quel est le hasard sur 150 classes ?**
**Réponse.** 1/150 = **0,67 %**. Le modèle image à 44,70 % est donc 67 fois
au-dessus du hasard.
**Détail.** Sur 50 classes, le hasard est 2,00 %.

**Q27. Pourquoi une seule seed de production ?**
**Réponse.** Pour éviter la sélection sur le Test et limiter le coût CPU. Les
seeds 42 et 43 servent à mesurer la variabilité de F2, pas à choisir le modèle
final.
**Détail.** La seed 44 a le meilleur F1 de Validation : 75,48 %.

### Thème E — Deep Learning et MobileNet (Q28–Q35)

**Q28. Pourquoi MobileNetV3-Small ?**
**Réponse.** Parce qu'il est léger (1,3 M de paramètres), rapide sur CPU, et
pré-entraîné sur ImageNet. C'est adapté à un environnement sans GPU.
**Détail.** La tête personnalisée remplace le classifieur ImageNet.

**Q29. Expliquez le transfer learning.**
**Réponse.** On réutilise un réseau entraîné sur un grand dataset générique
(ImageNet) et on l'adapte à une nouvelle tâche. Les premières couches détectent
contours et textures ; les dernières sont spécialisées.
**Détail.** Ici, le backbone extrait 576 dimensions, la tête apprend les 150
espèces.

**Q30. Pourquoi warm-up puis fine-tuning ?**
**Réponse.** La tête est aléatoire au départ. Si on dégèle tout de suite le
backbone, de grands gradients détruisent les poids ImageNet. On entraîne donc la
tête seule pendant 5 époques, puis on dégèle les deux derniers blocs.
**Détail.** Gain du fine-tuning : +17,04 points de F1 macro.

**Q31. Pourquoi geler features[0..9] et features[12] ?**
**Réponse.** Les premières couches apprennent des motifs génériques utiles ; les
dégeler risque de les détruire. On ne dégèle que les deux derniers blocs
`InvertedResidual` (10 et 11), qui portent l'information de haut niveau.
**Détail.** `features[12]` reste gelée conformément au plan validé.

**Q32. Pourquoi un Global Average Pooling ?**
**Réponse.** Pour réduire la carte de features à un vecteur de 576 dimensions,
indépendamment de la position, et limiter le nombre de paramètres.
**Détail.** C'est ce vecteur qui est ensuite projeté en 512.

**Q33. Pourquoi deux dropouts 0,2 et 0,3 ?**
**Réponse.** Pour régulariser la tête, petite et exposée au sur-ajustement. Le
0,3 avant la couche finale est plus fort car la couche est plus proche de la
sortie.
**Détail.** Le dropout est inactif en évaluation.

**Q34. Pourquoi le texte bat-il l'image de 24 points ?**
**Réponse.** Parce que les descriptions CUB nomment explicitement les caractères
discriminants (couleur, bec, queue), tandis que l'image à 128×128 perd les
détails fins. Le texte est un raccourci supervisé vers l'information utile.
**Détail.** Le texte est aussi moins sensible à la résolution.

**Q35. Le modèle image est-il mauvais ?**
**Réponse.** Non : 44,70 % pour 150 classes est 67 fois le hasard. Mais il est
insuffisant seul. Son Top-5 de 72,69 % montre que la bonne espèce est souvent
dans les cinq premières.

### Thème F — Fusion (Q36–Q43)

**Q36. Différence entre fusion tardive, précoce et à portes ?**
**Réponse.**
- **Tardive (F1)** : moyenne des probabilités de sortie, aucun apprentissage.
- **Précoce (F2)** : concaténation des représentations internes, puis réseau
  appris.
- **Portes (F3)** : poids appris par image entre les deux modalités.
**Détail.** F1 est la référence ; F2 et F3 sont les challengers.

**Q37. Pourquoi LayerNorm avant la concaténation ?**
**Réponse.** Parce que `v512` et `h256` n'ont pas la même échelle ni la même
distribution. Sans normalisation, la concaténation donnerait un poids implicite
arbitraire à une modalité.
**Détail.** LayerNorm normalise chaque vecteur sur ses dimensions.

**Q38. Pourquoi F2 gagne-t-il ?**
**Réponse.** Parce qu'il apprend une combinaison non linéaire des deux
représentations, au lieu de moyenner des scores déjà saturés. Il peut ignorer une
dimension textuelle peu fiable quand l'image est nette.
**Chiffres.** +1,21 point de F1 macro moyen sur F1.

**Q39. Pourquoi F3 échoue-t-il ?**
**Réponse.** Parce que les portes s'effondrent vers 0 (moyenne 0,0048). Le modèle
préfère presque uniquement le texte et devient une copie dégradée de E2.
**Détail.** Il n'y a pas de régularisation qui pousse la porte à explorer l'image.

**Q40. Pourquoi les branches sont-elles gelées ?**
**Réponse.** Pour garantir que le gain vient de la fusion, pas d'un
réentraînement des branches. Cela réduit aussi le coût CPU et préserve les
artefacts Phase 3.
**Détail.** Les hashes des checkpoints sont vérifiés avant extraction.

**Q41. Pourquoi α = 0,25 pour F1 ?**
**Réponse.** Parce que la grille 0–0,5 montre un maximum de F1 macro à 0,25. Le
texte pèse 0,75, l'image 0,25 : cela reflète la supériorité du texte.
**Détail.** La règle de départage choisit le poids image le plus faible en cas
d'égalité.

**Q42. Le gain de F2 est-il significatif ?**
**Réponse.** Non, pas contre F1. McNemar donne p = 0,0826 et l'intervalle de
confiance du gain de F1 macro contient zéro. Mais F2 dépasse **significativement**
le texte seul.
**Détail.** C'est une nuance importante : F2 est le meilleur choix selon la règle
prédéfinie, pas une supériorité statistiquement prouvée.

**Q43. Pourquoi ne pas avoir appris les poids de F1 ?**
**Réponse.** Parce que F1 est volontairement une référence **sans apprentissage**.
Elle sert à mesurer ce qu'apporte une simple moyenne, avant de tester des fusions
apprises.

### Thème G — Métriques et statistiques (Q44–Q50)

**Q44. Définissez précision, rappel et F1.**
**Réponse.**
- Précision : parmi les images prédites \(c\), combien sont vraiment \(c\).
- Rappel : parmi les images vraiment \(c\), combien sont prédites \(c\).
- F1 : moyenne harmonique des deux.
**Formule.** \(F1 = 2PR/(P+R)\).

**Q45. Différence entre F1 macro et F1 pondéré ?**
**Réponse.** Le macro fait la moyenne **non pondérée** des 150 classes : chaque
espèce compte pareil. Le pondéré donne plus de poids aux classes fréquentes.
**Détail.** Le macro est plus sévère et plus honnête sur les classes rares.

**Q46. Qu'est-ce que le Top-k ?**
**Réponse.** La proportion d'images dont la vraie classe figure parmi les \(k\)
meilleures prédictions. Top-5 = 91,95 % pour F2.
**Détail.** Le Top-5 est utile quand le modèle hésite entre espèces proches.

**Q47. À quoi sert le bootstrap ?**
**Réponse.** À estimer l'incertitude d'une métrique en rééchantillonnant les
images avec remise. On obtient un intervalle de confiance à 95 %.
**Détail.** Test F2 : accuracy [68,92 ; 73,97] avec 1 000 tirages.

**Q48. Expliquez le test de McNemar.**
**Réponse.** Il compare deux modèles sur les **mêmes** images, en ne regardant que
les cas discordants : celles où A a raison et B tort, et inversement. Il teste si
le déséquilibre est significatif.
**Détail.** F2 vs F1 : 92 vs 69 discordants, p = 0,0826.

**Q49. Qu'est-ce que l'ECE ?**
**Réponse.** L'Expected Calibration Error mesure l'écart entre la confiance
annoncée et l'accuracy réelle, par tranches de confiance. 0 = parfaitement
calibré.
**Détail.** Ici ECE = 0,239 en Validation : les scores ne sont pas des
probabilités fiables.

**Q50. Pourquoi la confiance moyenne est-elle inférieure à l'accuracy ?**
**Réponse.** Parce que le label smoothing et le softmax produisent des scores
écrasés. Le modèle est **sous-confiant** en moyenne : 51,6 % de confiance pour
75,5 % d'accuracy. Mais certaines erreurs sont très confiantes.

### Thème H — Validation, Test et intégrité (Q51–Q57)

**Q51. Pourquoi séparer Validation et Test ?**
**Réponse.** La Validation sert à choisir le modèle, l'époque, la seed. Le Test
doit rester **vierge** pour estimer la généralisation. Si on choisit sur le Test,
on obtient une estimation optimiste.
**Détail.** Ici, le Test est évalué une seule fois, après sélection.

**Q52. Comment garantissez-vous que le Test n'a pas servi ?**
**Réponse.** Par le code et les manifestes : les scripts Phase 3–4 ne référencent
pas le Test, le dossier de sortie finale n'existe qu'après sélection, et le
script final vérifie l'absence d'artefacts antérieurs.
**Détail.** 163 contrôles `ok` dans `verification.json`.

**Q53. Qu'est-ce que le sous-ensemble strict ?**
**Réponse.** Les images de Test dont **aucune description** n'a de copie exacte,
avec le même label, dans Train. Il mesure la performance sur des textes
réellement nouveaux.
**Détail.** 373 images, 142 classes. F2 : 66,22 % d'accuracy, 63,43 % de F1.

**Q54. Pourquoi les scores baissent-ils sur le strict ?**
**Réponse.** Parce que 956 images de Test ont une description mémorisable dans
Train. Le strict retire cette aide : le F1 de F2 chute de 7,28 points, celui du
texte de 10,90 points.
**Détail.** La fusion résiste mieux que le texte seul (+6,35 pt de F1).

**Q55. Qu'est-ce qu'une fuite de données ?**
**Réponse.** Une information du Test qui contamine l'entraînement ou la
sélection. Exemples : ajuster le TF-IDF sur Test, choisir l'époque sur Test,
dupliquer une image entre splits.
**Détail.** Les intersections d'IDs sont nulles, le TF-IDF est ajusté sur Train,
et le doublon exact a été retiré.

**Q56. Pourquoi une seule évaluation du Test ?**
**Réponse.** Parce que chaque évaluation supplémentaire peut influencer des
décisions, même inconsciemment. Une seule évaluation préserve la validité de
l'estimation.
**Détail.** L'analyse d'erreurs post hoc ne recharge aucun modèle et ne change
rien au modèle.

**Q57. Comment vérifiez-vous l'intégrité des artefacts ?**
**Réponse.** Par des hashes SHA-256 : checkpoints, prédictions, labels, matrices.
En Phase 5, 415 artefacts antérieurs ont été hachés avant, puis revérifiés après :
zéro modification.
**Détail.** Les 12 contrôles Phase 5 passent tous.

### Thème I — CLIP et zéro-shot (Q58–Q65)

**Q58. Expliquez CLIP.**
**Réponse.** CLIP est un modèle vision-langage entraîné à rapprocher une image de
sa description. Il possède un encodeur image et un encodeur texte qui projettent
dans un espace commun de 512 dimensions. On classe en comparant l'image aux noms
des classes.
**Détail.** ViT-B/32 : 151 277 313 paramètres, patchs de 32×32.

**Q59. Pourquoi CLIP est-il gelé ?**
**Réponse.** Parce que le zéro-shot n'autorise aucun entraînement sur les classes
Unseen. Fine-tuner aurait transformé l'évaluation en few-shot et invalidé la
conclusion.
**Détail.** `requires_grad = False`, mode `eval()`.

**Q60. Différence entre ZS-1 et ZS-2 ?**
**Réponse.** ZS-1 utilise un seul prompt par espèce. ZS-2 moyenne les embeddings
de sept formulations, puis re-normalise. ZS-2 est légèrement meilleure.
**Chiffres.** 68,91 % vs 69,11 %, écart non significatif.

**Q61. Pourquoi aucun softmax en zéro-shot ?**
**Réponse.** Parce que la similarité cosinus n'est pas un logit calibré. Appliquer
un softmax donnerait une fausse impression de probabilité. On garde les scores
bruts et on classe par argmax.

**Q62. Qu'est-ce que la similarité cosinus ?**
**Réponse.** Le cosinus de l'angle entre deux vecteurs :
\(\cos(u,v) = u \cdot v / (\lVert u \rVert \lVert v \rVert)\).
1 = même direction, 0 = orthogonal.
**Détail.** Les embeddings étant normalisés, le cosinus est un simple produit
scalaire.

**Q63. Pourquoi Sayornis a-t-il 0 % ?**
**Réponse.** Parce que `Sayornis` est un **genre**, pas une espèce. Le prompt
désigne un groupe ambigu, et les images couvrent plusieurs phoebes proches. Cela
explique en partie le 0 %, sans l'excuser totalement.
**Détail.** C'est un problème de granularité du label, pas un bug du code.

**Q64. Pourquoi Acadian_Flycatcher est-il un « puits » ?**
**Réponse.** Parce qu'il a un rappel de 79,66 % mais une précision de 21,96 % : il
capture beaucoup d'images d'autres moucherolles. C'est un phénomène de *hubness*
classique en zéro-shot.
**Détail.** Ses prototypes sont proches de plusieurs espèces.

**Q65. Le zéro-shot est-il comparable à F2 ?**
**Réponse.** Non. F2 est supervisé sur 150 classes et évalué sur 1 329 images ;
CLIP est zéro-shot sur 50 classes et 2 933 images. Les jeux, les tâches et le
hasard (0,67 % vs 2 %) diffèrent.
**Détail.** On peut seulement dire que les deux dépassent largement leur hasard.

### Thème J — Application Streamlit (Q66–Q70)

**Q66. Comment l'application garantit-elle le bon modèle ?**
**Réponse.** Elle vérifie le SHA-256 des trois checkpoints au démarrage. Si un
hash diffère, elle refuse de servir le modèle. Elle reconstruit aussi les
architectures depuis le code source et vérifie le nombre de paramètres.
**Détail.** F2 : 236 950 paramètres attendus.

**Q67. Pourquoi seulement 150 classes dans l'application ?**
**Réponse.** Parce que F2 a une couche de sortie à 150 neurones. Il ne peut pas
produire les 50 classes Unseen. Le zéro-shot CLIP n'est pas intégré à
l'application.
**Détail.** C'est une limite explicite affichée dans l'interface.

**Q68. Pourquoi le texte doit-il être en anglais ?**
**Réponse.** Parce que le TF-IDF et E2 ont appris sur les descriptions CUB
anglaises. Un texte français produit des tokens hors vocabulaire et une
prédiction peu fiable.
**Détail.** L'application ne traduit pas automatiquement.

**Q69. Comment l'application gère-t-elle une image invalide ?**
**Réponse.** Elle vérifie l'extension, le MIME, la taille (15 Mo), les pixels
(30 Mpx), la taille minimale (32×32), les canaux RGB et l'intégrité du décodage.
Elle affiche un message clair, sans trace technique.
**Détail.** Les PNG transparents sont collés sur un fond crème, pas noir.

**Q70. Les scores affichés sont-ils des probabilités ?**
**Réponse.** Non. Ce sont des softmax bruts, non calibrés. L'ECE de 0,239 montre
qu'ils ne doivent pas être interprétés comme des probabilités fiables.
**Détail.** L'interface le dit explicitement.

### Thème K — Intégrité scientifique et limites (Q71–Q76)

**Q71. Quelles sont les principales limites du projet ?**
**Réponse.** Test interne de 1 329 images, une seule seed de production,
résolution 128×128, confiance non calibrée, texte anglais, dépendances non
verrouillées, et aucune validation externe.
**Détail.** Ces limites sont documentées dans les rapports, pas masquées.

**Q72. Qu'est-ce que vous feriez autrement ?**
**Réponse.** J'augmenterais la résolution à 224, je calibrerais les scores, je
ferais une validation croisée, et je comparerais plusieurs encodeurs
vision-langage. Je verrouillerais aussi les dépendances.
**Détail.** Le protocole de sélection et de scellement, lui, resterait identique.

**Q73. Pourquoi le README est-il obsolète ?**
**Réponse.** Il présente les phases 3 à 7 comme « à venir » alors qu'elles ont
été exécutées. C'est un document de mi-parcours qui n'a pas été mis à jour.
**Détail.** La présente documentation signale la contradiction sans modifier le
README, conformément à la mission en lecture seule.

**Q74. Avez-vous inventé des résultats ?**
**Réponse.** Non. Chaque chiffre provient d'un fichier JSON, CSV ou rapport
existant. Quand une valeur était déduite, elle est signalée comme telle. Les
contradictions sont documentées.
**Détail.** Aucun entraînement, aucune réévaluation et aucune nouvelle prédiction
n'ont été lancés pendant la documentation.

**Q75. Pourquoi ne pas avoir fusionné avec CLIP ?**
**Réponse.** Parce que CLIP travaille sur les 50 classes Unseen et F2 sur les 150
classes Seen. Les espaces de classes sont disjoints. Une fusion aurait exigé un
protocole différent, hors du périmètre de ce projet.
**Détail.** C'est une piste future intéressante.

**Q76. Quel est le message principal ?**
**Réponse.** La fusion image-texte apporte un gain réel et reproductible, mais
modeste, et le protocole expérimental compte autant que le score. Un résultat
honnête avec des limites documentées vaut mieux qu'un chiffre gonflé.

---

## 3. Glossaire technique

| Terme | Définition |
|---|---|
| **Accuracy** | Proportion de prédictions correctes. |
| **AdamW** | Optimiseur Adam avec régularisation L2 découplée. |
| **Bootstrap** | Rééchantillonnage avec remise pour estimer un intervalle de confiance. |
| **Calibration** | Concordance entre confiance annoncée et accuracy réelle. |
| **Checkpoint** | Fichier de poids d'un modèle entraîné. |
| **CLIP** | Modèle vision-langage alignant images et textes dans un espace commun. |
| **Cosinus** | Similarité angulaire entre deux vecteurs. |
| **Data leakage** | Information de Test contaminant l'entraînement ou la sélection. |
| **Dropout** | Désactivation aléatoire de neurones pendant l'entraînement. |
| **ECE** | Expected Calibration Error. |
| **Embedding** | Vecteur dense représentant un objet (image, mot, phrase). |
| **Early stopping** | Arrêt de l'entraînement quand la Validation ne progresse plus. |
| **F1 macro** | Moyenne non pondérée des F1 par classe. |
| **Fine-tuning** | Réentraînement partiel d'un modèle pré-entraîné. |
| **GloVe** | Embeddings de mots pré-entraînés. |
| **GAP** | Global Average Pooling : moyenne spatiale des features. |
| **Hubness** | Tendance de certains vecteurs à attirer trop de voisins. |
| **Label smoothing** | Régularisation qui adoucit les cibles. |
| **LayerNorm** | Normalisation par caractéristiques sur un vecteur. |
| **Logit** | Score brut avant softmax. |
| **McNemar** | Test apparié sur les cas discordants entre deux modèles. |
| **MobileNetV3** | Réseau convolutif léger pour mobile/CPU. |
| **Overfitting** | Apprentissage par cœur du Train, mauvaise généralisation. |
| **Prompt** | Phrase texte décrivant une classe pour CLIP. |
| **Seen / Unseen** | Classes vues / non vues à l'entraînement. |
| **Softmax** | Transformation des logits en scores sommant à 1. |
| **Strict subset** | Images de Test sans correspondance textuelle exacte dans Train. |
| **TF-IDF** | Pondération fréquence × rareté d'un terme. |
| **Top-k** | Taux de vraies classes dans les k meilleures prédictions. |
| **Transfer learning** | Réutilisation d'un modèle pré-entraîné. |
| **Warm-up** | Phase où le backbone est gelé et seule la tête apprend. |
| **Zero-shot** | Reconnaître une classe sans aucun exemple d'entraînement. |

---

## 4. Explications en derja (دارجة تونسية)

> هذه الشروحات مكتوبة بالدارجة التونسية، بالخط العربي، باش تنجم تفسّر المفاهيم
> الصعيبة ببساطة للجنة أو لصاحبك. المصطلحات التقنية خلّيناها بالفرنسية/الإنجليزية
> خاطر هكّا يتكلموا الطلبة.

### 4.1 الـ Dataset والتقسيم

**علاش نقسمو الـ dataset لـ Train و Validation و Test؟**
> باش الموديل ما يحفظش الصور. الـ Train نقرا منو، الـ Validation نختار بيه
> الموديل، والـ Test ما نلمسوهش حتى للنهاية. كي نختارو على الـ Test، النتيجة
> تطلع كذبة: الموديل يكون شاف الصور.

**علاش 150 classe و 50 classe؟**
> الـ 150 classe نتعلموهم ونختبروهم. الـ 50 classe اللي باقية نحبسوهم على جنب
> باش نجرّبو الـ zero-shot: الموديل يشوف صنف عمره ما شافوش.

### 4.2 الـ Overfitting

**شني الـ overfitting؟**
> الموديل يحفظ الـ Train ويعيّط على الصور اللي شافهم، وكي تجيه صورة جديدة يغلط.
> علاش نعرفو؟ كي الـ loss تاع الـ Train تنزل والـ loss تاع الـ Validation تطلع،
> معناها بدا يحفظ. الحل: early stopping و dropout و augmentation.

### 4.3 الـ TF-IDF

**شني الـ TF-IDF؟**
> نعطي وزن لكل كلمة قداش مهمة في الوصف. كلمة تتكرر برشة في وصف واحد تاخذ وزن
> كبير. وكلمة موجودة في كل الأوصاف (كي "the" و"a") تاخذ وزن صغير. الـ TF-IDF
> يجمع الزوز: قداش الكلمة موجودة في الوصف، وقداش هي نادرة في الكل.

**علاش الـ TF-IDF خير من GloVe؟**
> خاطر الـ TF-IDF يحافظ على الكلمات بالضبط. الـ GloVe يعطي moyenne ويضيّع
> ترتيب الكلمات والمعنى الدقيق. زيد الـ GloVe اللي عندنا صغير: 1750 كلمة.

### 4.4 الـ Embedding

**شني الـ embedding؟**
> هو تحويل الكلمة ولا الصورة لـ vecteur ديال أرقام. الكلمات اللي معناها قريب
> يوليوا قريبين في الـ espace. مثلا "yellow" و"gold" قريبين.

### 4.5 الـ Cosine Similarity

**شني الـ cosine similarity؟**
> نقيسوا الزاوية بين جوج vecteurs. كي يكونوا في نفس الاتجاه، الـ cosine قريب
> من 1، معناها متشابهين. كي يكونوا متعامدين، قريب من 0، معناها ما عندهمش
> علاقة. في CLIP نقارنو الـ embedding تاع الصورة بالـ embedding تاع اسم الصنف.

### 4.6 الـ Fusion

**شني الـ fusion؟**
> نجمعوا المعلومة تاع الصورة والمعلومة تاع النص باش نقرروا. الـ F1 ياخذ
> moyenne تاع les probabilités. الـ F2 يحط الزوز vecteurs مع بعضهم ويعلّم
> réseau صغير يقرر. الـ F3 يحط "باب" (gate) يقرر قداش ناخذو من الصورة وقداش
> من النص.

**علاش الـ F3 فشل؟**
> خاطر الـ gate تسكّر على الصورة: ولّى ياخذ 99% من النص. الموديل قال "النص
> خير" وما رضيش يجرّب الصورة. الـ F3 ولّى نسخة ضعيفة من الـ texte.

### 4.7 الـ Metrics

**شني الـ F1 macro؟**
> الـ F1 يجمع الـ précision والـ rappel. الـ macro يعطي نفس الوزن لكل classe،
> حتى اللي عندها صور قليلة. هكّا ما نخلّيوش classe سهلة تغطّي على classe
> صعيبة.

**شني الـ Top-5؟**
> كي الموديل يعطي 5 أقوى توقعات، قداش من مرة الصنف الصحيح موجود فيهم. عندنا
> 91.95% في F2: يعني في 92% من الحالات، الصنف الصحيح موجود في الخمسة الأوائل.

### 4.8 الـ Validation والـ Test

**علاش الـ Test مرة وحدة برك؟**
> خاطر كل مرة تجرّب على الـ Test، تنجم (حتى بغير ما تحس) تبدّل قراراتك. كي
> تجرّب مرة وحدة، النتيجة تبقى صادقة. عندنا script خاص يتحقق اللي الـ Test ما
> تحلّش قبل.

### 4.9 الـ Zero-shot و CLIP

**شني الـ zero-shot؟**
> الموديل يشوف صنف عمره ما شافوش في التدريب، ويعرفو من الاسم ولا من الوصف.
> مثلا CLIP يعرف "Indigo Bunting" من النص، حتى كان ما شافش صورتها في التدريب.

**شني CLIP؟**
> CLIP فيه جوج encodeurs: واحد للصورة وواحد للنص. يعلّموه باش الصورة والوصف
> تاعها يوليوا قريبين في نفس الـ espace. بعد، كي تجيه صورة، يقارنها مع أسماء
> الأصناف ويختار الأقرب.

**علاش Sayornis جاب 0%؟**
> خاطر Sayornis ماهيش espèce، هي genre: عائلة كاملة. الـ prompt يقول
> "a photo of a Sayornis" وهذا موش دقيق. زيد الصور تنجم تكون أنواع مختلفة
> قريبة. هذا يفسّر جزء من الـ 0%، أما ما يعفيهاش.

### 4.10 الـ Calibration

**شني الـ calibration؟**
> كي الموديل يقول "عندي 80% ثقة"، لازم يكون صحيح في 80% من الحالات. عندنا
> الموديل يقول 51% ثقة وهو صحيح في 75%: يعني ما عندوش ثقة في روحه
> (under-confident). أما في بعض الحالات يقول 91% ويغلط: يعني الثقة موش
> مضمونة.

### 4.11 الـ Data Leakage

**شني الـ data leakage؟**
> كي معلومة من الـ Test تدخل في الـ Train ولا في الاختيار. مثلا: نتعلم الـ
> TF-IDF على الـ Test، ولا نختار الـ modèle على الـ Test، ولا صورة موجودة في
> جوج splits. هكّا النتيجة تطلع أحسن من الحقيقة.

### 4.12 الـ Integrity

**كيفاش نتأكدو اللي ما تبدّلش شيء؟**
> نستعملوا الـ SHA-256: بصمة لكل fichier. قبل ما نبداو، نحسبوا البصمة. بعد
> ما نكمّلوا، نعاودوا نحسبوها. كان تبدّلت، البصمة تتبدّل. في Phase 5، 415
> fichier ما تبدّلوش، و12 contrôle كاملين نجحوا.

---

## 5. Phrases de secours en soutenance

| Situation | Phrase utile |
|---|---|
| Question piège sur un chiffre | « Le chiffre exact est dans `metrics.json` ; de mémoire, c'est environ … » |
| Question hors périmètre | « Ce n'est pas couvert par le protocole ; je le signale comme limite. » |
| Doute sur un résultat | « Le gain est réel mais non significatif à cette taille d'échantillon. » |
| Comparaison abusive | « Les jeux ne sont pas comparables : 150 classes supervisées vs 50 zéro-shot. » |
| Question sur le README | « Le README est un document de mi-parcours ; le code et les rapports font foi. » |
| Question sur l'absence de GPU | « C'est une contrainte matérielle assumée, compensée par un modèle léger. » |
| Question sur le faible score image | « 44,7 % pour 150 classes, c'est 67 fois le hasard, mais insuffisant seul. » |

---

## 6. Checklist avant la soutenance

- [ ] Savoir réciter : 11 787 images, 117 870 descriptions, 150/50 classes.
- [ ] Savoir réciter : 6 197 / 1 328 / 1 329 / 2 933.
- [ ] Savoir réciter : 44,70 / 68,70 / 71,48 / 69,11.
- [ ] Savoir expliquer TF-IDF en 30 secondes.
- [ ] Savoir expliquer F1 vs F2 vs F3 en 1 minute.
- [ ] Savoir expliquer pourquoi F2 vs F1 n'est pas significatif.
- [ ] Savoir expliquer `Sayornis` et le sous-ensemble strict.
- [ ] Savoir expliquer le gel des labels zéro-shot.
- [ ] Avoir relu les 8 contradictions (document 08, section 7).
- [ ] Avoir préparé une phrase honnête sur les limites.
