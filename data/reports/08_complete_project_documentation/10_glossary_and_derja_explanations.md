# 10 — Glossaire technique et explications en derja

**But :** fournir un vocabulaire commun pour la soutenance et des reformulations
simples, en français puis en **derja tunisienne** (écriture arabe), des concepts
les plus difficiles du projet.

**Mode d'emploi.**
1. Chercher le terme dans le glossaire (section 1) : définition courte + formule
   ou ordre de grandeur + où le terme apparaît dans le projet.
2. Pour l'oral, utiliser la fiche derja correspondante (section 2) : elle est
   écrite pour être **dite**, pas lue.
3. Les termes techniques restent en français/anglais : c'est ainsi que les
   étudiants et le jury les emploient.

> **Note de langue.** La derja est transcrite en caractères arabes, de droite à
> gauche. Les mots techniques (TF-IDF, embedding, overfitting…) sont laissés en
> alphabet latin à l'intérieur du texte arabe, comme dans le parler réel des
> étudiants tunisiens. Ce document n'est pas une traduction officielle : c'est
> une aide pédagogique.

---

## 1. Glossaire technique

### 1.1 Dataset et évaluation

| Terme | Définition | Dans ce projet |
|---|---|---|
| **CUB-200-2011** | Dataset académique de 200 espèces d'oiseaux nord-américains, avec 10 descriptions par image. | 11 788 images, 117 880 descriptions. |
| **Classe / espèce** | Catégorie à prédire. Ici, une des 200 espèces CUB. | 150 Seen + 50 Unseen. |
| **Seen / Unseen** | Classes vues / non vues pendant l'entraînement supervisé. | Seen = 150, Unseen = 50. |
| **Split** | Découpage Train / Validation / Test. | 6 197 / 1 328 / 1 329 images. |
| **Train** | Données utilisées pour apprendre les paramètres. | 6 197 images, 61 970 descriptions. |
| **Validation** | Données utilisées pour choisir modèle, époque, seed, hyperparamètres. | 1 328 images. |
| **Test** | Données réservées à l'estimation finale, ouvertes une seule fois. | 1 329 images. |
| **Zero-shot split** | Split des 50 classes Unseen, jamais utilisé en supervisé. | 2 933 images. |
| **Fuite de données** | Information d'évaluation qui contamine l'apprentissage ou la sélection. | TF-IDF ajusté sur Train seul ; doublon retiré. |
| **Sous-ensemble strict** | Images de Test sans aucune description identique (même label) dans Train. | 373 images, 142 classes. |
| **Doublon exact** | Deux images bit-à-bit identiques. | 40195 et 40339 ; 40339 retirée. |
| **Hasard (baseline)** | Performance d'une prédiction uniforme. | 1/150 = 0,67 % ; 1/50 = 2,00 %. |

### 1.2 Prétraitement

| Terme | Définition | Dans ce projet |
|---|---|---|
| **RGB** | Trois canaux couleur : rouge, vert, bleu. | Tenseurs `(3, 128, 128)`. |
| **Normalisation** | Mise à l'échelle des pixels : `(x − μ) / σ`. | Statistiques ImageNet pour les modèles pré-entraînés. |
| **Statistiques CUB** | Moyenne et écart-type calculés sur le Train CUB. | μ ≈ [0,484 ; 0,493 ; 0,423], σ ≈ [0,228 ; 0,224 ; 0,259]. |
| **Augmentation** | Transformations aléatoires pour améliorer la généralisation. | Recadrage 75–100 %, flip horizontal, jitter couleur. |
| **RandomResizedCrop** | Recadrage aléatoire puis redimensionnement. | `scale=(0.75,1.0)`, `ratio=(0.9,1.1)`. |
| **Center crop** | Recadrage central déterministe. | Utilisé par le préprocessing CLIP. |
| **Token** | Unité de texte (mot ou sous-mot). | Longueur moyenne 16,97 ; max 32 pour GloVe. |
| **Stop words** | Mots très fréquents et peu informatifs (`the`, `a`, `of`). | Retirés de la vue TF-IDF. |
| **Vocabulaire** | Ensemble des termes connus d'un modèle. | TF-IDF : 15 073 ; GloVe fourni : 1 750. |
| **OOV / UNKNOWN** | Terme absent du vocabulaire. | 5 961 tokens GloVe inconnus retirés. |
| **Padding / troncature** | Compléter ou couper une séquence à une longueur fixe. | 32 tokens ; 2 273 descriptions tronquées. |

### 1.3 Apprentissage automatique

| Terme | Définition | Dans ce projet |
|---|---|---|
| **Paramètre** | Valeur apprise par le modèle (poids, biais). | F2 : 236 950 ; CLIP : 151 277 313. |
| **Hyperparamètre** | Réglage choisi par l'humain (LR, dropout, patience). | Batch 64, LR 1e-3 pour F2. |
| **Fonction de perte** | Mesure de l'erreur à minimiser. | Entropie croisée avec label smoothing. |
| **Descente de gradient** | Mise à jour des poids dans le sens qui réduit la perte. | Via AdamW. |
| **Learning rate (LR)** | Taille du pas de mise à jour. | 1e-3 tête, 1e-4 backbone. |
| **Batch size** | Nombre d'exemples par mise à jour. | 16 image/texte, 64 fusion. |
| **Époque (epoch)** | Un passage complet sur le Train. | 20 image, 30 texte, 40 fusion max. |
| **Overfitting** | Le modèle mémorise le Train et généralise mal. | Meilleure époque F2 = 2. |
| **Underfitting** | Le modèle est trop simple ou sous-entraîné. | E3 GloVe : 29,45 %. |
| **Early stopping** | Arrêt quand la Validation ne progresse plus. | Patience 4 / 5 / 8. |
| **Dropout** | Désactivation aléatoire de neurones à l'entraînement. | 0,2 / 0,3 dans la tête image. |
| **Label smoothing** | Cibles adoucies pour éviter la sur-confiance. | ε = 0,1. |
| **Weight decay** | Régularisation L2 sur les poids. | 1e-4. |
| **Gradient clipping** | Plafonnement de la norme des gradients. | 5,0 pour texte et fusion. |
| **Seed** | Graine aléatoire pour la reproductibilité. | 42, 43, 44 ; 42 pour les splits. |
| **Transfer learning** | Réutiliser un modèle pré-entraîné sur une autre tâche. | MobileNetV3 et CLIP. |
| **Warm-up** | Phase où le backbone est gelé, seule la tête apprend. | 5 époques. |
| **Fine-tuning** | Dégeler une partie du réseau et l'adapter. | 15 époques, blocs 10–11. |
| **Gel (freeze)** | `requires_grad = False` : paramètres non mis à jour. | Branches Phase 3 en Phase 4 ; CLIP. |

### 1.4 Deep Learning et architectures

| Terme | Définition | Dans ce projet |
|---|---|---|
| **CNN** | Réseau convolutif, adapté aux images. | MobileNetV3, TextCNN. |
| **MobileNetV3-Small** | CNN léger pour mobile/CPU, pré-entraîné ImageNet. | 1 299 382 paramètres au total. |
| **Backbone** | Partie convolutionnelle qui extrait les features. | 927 008 paramètres. |
| **Tête (head)** | Couches finales de classification. | 372 374 paramètres. |
| **InvertedResidual** | Bloc de base de MobileNetV3. | Blocs 10 et 11 dégelés. |
| **GAP** | Global Average Pooling : moyenne spatiale. | Sortie 576 dimensions. |
| **Hardswish** | Activation utilisée dans MobileNetV3. | Dans la tête image. |
| **ReLU** | Activation `max(0, x)`. | Couche cachée de E2. |
| **GELU** | Activation lisse, utilisée dans F2. | Entre les deux couches de F2. |
| **LayerNorm** | Normalisation par caractéristiques d'un vecteur. | Avant concaténation F2/F3. |
| **Logit** | Score brut avant softmax. | 150 valeurs par image. |
| **Softmax** | Transforme les logits en scores sommant à 1. | F2 et branches supervisées. |
| **MLP** | Perceptron multicouche. | E2 : 15 073 → 256 → 150. |
| **TextCNN** | CNN sur des séquences de mots. | E4, noyaux 2/3/4. |
| **Attention** | Pondération apprise des éléments d'une séquence. | Agrégation des 10 descriptions (E4). |
| **Embedding** | Vecteur dense représentant un mot ou une image. | GloVe 50d ; CLIP 512d. |
| **GloVe** | Embeddings de mots pré-entraînés par co-occurrence. | 50 dimensions, 1 750 mots. |
| **TF-IDF** | Pondération fréquence × rareté d'un terme. | 15 073 termes, bigrammes. |
| **SVM / LinearSVC** | Classifieur linéaire à marge maximale. | E1, C = 1,0. |
| **C (SVM)** | Inverse de la régularisation. | Grille 0,001 → 10. |

### 1.5 Fusion

| Terme | Définition | Dans ce projet |
|---|---|---|
| **Fusion tardive** | Combiner les sorties/prédictions des branches. | F1 : moyenne de probabilités, α = 0,25. |
| **Fusion précoce** | Combiner les représentations internes. | F2 : concaténation 768 → 256 → 150. |
| **Fusion à portes** | Poids appris par exemple entre modalités. | F3, gate σ(·). |
| **Alpha (α)** | Poids de l'image dans F1. | 0,25 image / 0,75 texte. |
| **Gate** | Valeur dans [0,1] décidant du mélange image/texte. | Moyenne 0,00476 → effondrement. |
| **Concaténation** | Mise bout à bout de deux vecteurs. | 512 + 256 = 768. |
| **Complémentarité** | Les modalités apportent des informations différentes. | Gain F2 vs texte : +2,78 pt. |
| **Redondance** | Les modalités répètent la même information. | Limite le gain de fusion. |

### 1.6 Métriques et statistiques

| Terme | Définition | Formule / valeur |
|---|---|---|
| **Accuracy** | Proportion de bonnes prédictions. | 71,48 % (F2, Test). |
| **Précision** | Parmi les prédictions `c`, combien sont correctes. | `TP / (TP + FP)`. |
| **Rappel** | Parmi les vrais `c`, combien sont trouvés. | `TP / (TP + FN)`. |
| **F1** | Moyenne harmonique précision/rappel. | `2PR / (P + R)`. |
| **F1 macro** | Moyenne non pondérée des F1 par classe. | 70,71 % (F2, Test). |
| **F1 pondéré** | Moyenne pondérée par le support. | 70,81 % (F2, Test). |
| **Top-k** | Vraie classe dans les k meilleurs scores. | Top-5 = 91,95 % (F2). |
| **Matrice de confusion** | Table vraie classe × classe prédite. | 150 × 150 ; 50 × 50 en zéro-shot. |
| **Bootstrap** | Rééchantillonnage avec remise pour un IC. | 1 000 tirages, seed 20261207. |
| **IC 95 %** | Intervalle contenant la vraie valeur avec probabilité 95 %. | Accuracy [68,92 ; 73,97]. |
| **McNemar** | Test apparié sur les cas discordants. | F2 vs F1 : p = 0,0826. |
| **p-value** | Probabilité d'observer un tel écart sous H0. | Seuil 0,05. |
| **Holm** | Correction pour comparaisons multiples. | Appliquée en Phase 4. |
| **ECE** | Écart moyen entre confiance et accuracy par tranches. | 0,2393 (Validation). |
| **Calibration** | Confiance annoncée ≈ accuracy réelle. | Non satisfaite ici. |
| **Sous-confiance** | Confiance moyenne < accuracy. | 0,516 vs 0,755. |
| **Hubness** | Certains prototypes attirent trop d'images. | `Acadian_Flycatcher`. |

### 1.7 CLIP et zéro-shot

| Terme | Définition | Dans ce projet |
|---|---|---|
| **CLIP** | Modèle vision-langage alignant image et texte. | ViT-B/32, gelé. |
| **ViT-B/32** | Vision Transformer Base, patchs 32×32. | 151 277 313 paramètres. |
| **Encodeur image / texte** | Deux réseaux projetant dans un espace commun. | 512 dimensions. |
| **Prompt** | Phrase décrivant une classe. | 7 templates figés. |
| **Prompt ensembling** | Moyenne de plusieurs prompts. | ZS-2. |
| **Similarité cosinus** | Cosinus de l'angle entre deux vecteurs. | `u·v / (‖u‖‖v‖)`. |
| **Prototype textuel** | Vecteur moyen représentant une classe. | 50 prototypes. |
| **Argmax** | Classe de score maximal. | Prédiction zéro-shot. |
| **Top-1 / Top-3 / Top-5** | Vraie classe en rang 1 / ≤3 / ≤5. | 69,11 / 90,56 / 95,33 %. |
| **Marge** | Écart entre le score 1 et le score 2. | Moyenne 0,0225. |
| **Zéro-shot** | Reconnaître une classe sans exemple d'entraînement. | 50 classes Unseen. |
| **Few-shot** | Quelques exemples par classe. | Non réalisé (piste future). |
| **Label de genre** | Label au niveau du genre, pas de l'espèce. | `Sayornis`. |

### 1.8 Application et intégrité

| Terme | Définition | Dans ce projet |
|---|---|---|
| **Streamlit** | Framework Python pour applications web de données. | `streamlit_app/`. |
| **Cache_resource** | Cache Streamlit pour objets lourds. | Bundle de modèles. |
| **SHA-256** | Empreinte cryptographique d'un fichier. | Checkpoints, labels, manifestes. |
| **Manifeste** | Liste de fichiers avec tailles et hashes. | `*_manifest.json`. |
| **Scellement (seal)** | Gel d'un artefact avant une étape critique. | Prédictions zéro-shot avant labels. |
| **ArtifactError** | Exception levée si un hash ne correspond pas. | `prediction.py`. |
| **InputError** | Exception levée si l'entrée utilisateur est invalide. | `preprocessing.py`. |
| **Decompression bomb** | Image énorme décompressée en mémoire. | Limite 30 Mpx. |
| **EXIF** | Métadonnées de l'image, dont l'orientation. | Appliquée avant resize. |

---

## 2. Explications en derja (الدارجة التونسية)

> الهدف من هذا القسم: تفسير المفاهيم الصعيبة بالدارجة، باش تنجم تحكي مع
> اللجنة بثقة. المصطلحات التقنية خلّيناها بالفرنسية/الإنجليزية، خاطر هكّا
> يتكلّم الطالب في الجامعة.

### 2.1 الأساسيات: dataset و splits

**شنوة الـ dataset؟**
> الـ dataset هو مجموعة الصور والأوصاف اللي نتعلمو منها. عندنا 11 787 صورة
> و117 870 وصف، و200 نوع طير. كل صورة عندها 10 أوصاف بالإنجليزية.

**علاش نقسّمو لـ Train و Validation و Test؟**
> باش الموديل ما يحفظش. الـ Train نتعلم منو. الـ Validation نختار بيه: أي
> modèle، أي époque، أي seed. والـ Test نحبسو على جنب، ما نلمسوهش حتى
> النهاية. كي تختار على الـ Test، النتيجة تطلع كذبة: الموديل يكون شاف
> الصور، وانت تحسب روحك نجحت.

**علاش 150 classe و50 classe؟**
> الـ 150 classe نتعلموهم ونختبروهم (Seen). الـ 50 classe اللي باقية
> (Unseen) نحبسوهم للـ zero-shot: الموديل يشوف صنف عمره ما شافوش في
> التدريب، ويعرفو من الاسم.

**شنوة الـ data leakage؟**
> كي معلومة من الـ Test تدخل في الـ Train ولا في الاختيار. أمثلة: نتعلم
> الـ TF-IDF على الـ Test، ولا نختار الـ modèle على الـ Test، ولا صورة
> موجودة في جوج splits. هكّا النتيجة تطلع أحسن من الحقيقة.

**علاش حيّدنا صورة 40339؟**
> خاطرها نسخة مطابقة بالضبط لـ 40195: نفس البكسلات، نفس النوع. كان خلّيناها،
> تنجم تكون في جوج splits، وهذا leakage. حيّدنا وحدة، بقاو 11 787.

**شنوة الـ strict subset؟**
> هو الصور اللي في الـ Test وما عندهاش حتى وصف موجود بالضبط، بنفس النوع،
> في الـ Train. يعني الموديل ما ينجمش "يحفظ" النص. عندنا 373 صورة. النتيجة
> تنزل، وهذا يوري قداش من الأداء جاي من الحفظ.

### 2.2 الصور والـ preprocessing

**علاش 128×128؟**
> خاطر ما عندناش GPU، وعندنا 14.88 Go RAM. 128×128 خفيفة وسريعة. لكن
> نضيّعوا التفاصيل الصغيرة: العين، الريشة، شكل المنقار بدقة. هذا يفسّر
> جزء من الخلط بين الأنواع المتشابهة.

**علاش نستعملوا إحصائيات ImageNet موش إحصائيات CUB؟**
> خاطر MobileNetV3 تعلّم على ImageNet بالإحصائيات هاذي. كان نبدّلوها،
> الـ activations تتبدّل والمدل يخسر. إحصائيات CUB حسبناها وأرشّفناها، أما
> ما نستعملهاش مع modèle pré-entraîné.

**علاش الـ augmentation غير في الـ Train؟**
> باش الـ Validation والـ Test يكونوا ثابتين: نفس النتيجة كل مرة. كان
> نعملوا augmentation في الـ Test، النتيجة تتبدّل في كل run وما تبقاش
> قابلة للمقارنة.

**شنوة الـ augmentation اللي عملناها؟**
> recadrage عشوائي بين 75% و100%، flip أفقي، وjitter خفيف في اللون. ما
> عملناش rotation خاطر تخلّق زوايا كحلة تنجم تتعلم كـ artefact.

### 2.3 النص: TF-IDF وGloVe

**شنوة الـ TF-IDF؟**
> لكل كلمة نعطيها وزن: قداش موجودة في الوصف (TF)، وقداش نادرة في الكل
> (IDF). كلمة تتكرر برشة في وصف واحد تاخذ وزن كبير. وكلمة موجودة في كل
> الأوصاف (كي "the" و"a") تاخذ وزن صغير. الـ TF-IDF يضرب الزوز.

**علاش bigrammes؟**
> باش نمسكوا عبارات كي "white belly" ولا "black wings". الكلمة وحدها
> تنجم تكون عامة، أما الجوج كلمات مع بعضهم يعطي معنى أدق.

**علاش min_df=2 و max_df=0.95؟**
> `min_df=2`: نحيّدوا الكلمات اللي ظهروا مرة وحدة برك، خاطرهم برشة ضجيج.
> `max_df=0.95`: نحيّدوا الكلمات اللي موجودة في أكثر من 95% من الأوصاف،
> خاطرهم ما يفرّقوش شيء.

**علاش الـ TF-IDF يتعلم غير على الـ Train؟**
> باش ما يدخلش معلومات من الـ Validation ولا الـ Test. كان نتعلموه على
> الكل، الـ vocab والـ IDF يعرفوا كلمات من الـ Test، وهذا leakage. في
> الـ Test نعملوا غير `transform`.

**علاش نعملوا moyenne للـ 10 أوصاف؟**
> خاطرنا نحبّوا prediction وحدة لكل صورة، موش لكل وصف. نجمعوا 10 vecteurs
> ونقسموا على 10، بعد نعملوا normalisation L2 باش وصف طويل ما يسيطرش.

**علاش الـ TF-IDF خير من GloVe؟**
> الـ TF-IDF يحافظ على الكلمات بالضبط و onrarity. الـ GloVe يعطي moyenne
> ويضيّع ترتيب الكلمات والمعنى الدقيق. زيد الـ GloVe اللي عندنا صغير:
> 1750 كلمة برك. النتيجة: E2 69.41%، E3 29.45%.

**شنوة الـ embedding؟**
> تحويل كلمة ولا صورة لـ vecteur ديال أرقام. الكلمات اللي معناها قريب
> يوليوا قريبين في الـ espace. مثلا "yellow" و"gold" قريبين.

### 2.4 التعلم والـ overfitting

**شنوة الـ overfitting؟**
> الموديل يحفظ الـ Train ويعيّط على الصور اللي شافهم، وكي تجيه صورة جديدة
> يغلط. علامة واضحة: loss تاع الـ Train تنزل، و loss تاع الـ Validation
> تطلع. الحل: early stopping، dropout، augmentation، وتقليل التعقيد.

**شنوة الـ early stopping؟**
> نوقفوا التدريب كي الـ Validation ما تتحسّنش لعدة époques. نحتفظوا بأحسن
> checkpoint. هنا patience = 4 للصورة، 5 للنص، 8 للـ fusion.

**شنوة الـ label smoothing؟**
> عوض ما نقولوا للموديل "الاحتمال لازم 1 للكلاس الصحيح"، نقولوا 0.9
> والـ 0.1 نوزّعوها على الباقي. هكّا الموديل ما يولّيش متأكد برشة بغير
> سبب.

**علاش AdamW؟**
> خاطر يجمع تكيّف الـ learning rate مع كل paramètre (كي Adam) و régularisation
> L2 منفصلة (weight decay). stable وأحسن من Adam العادي في برشة حالات.

**شنوة الـ warm-up؟**
> الـ tête جديدة وعشوائية. كان نفتحوا الـ backbone من أول لحظة، الـ gradients
> الكبار يخرّبوا poids ImageNet. لهذا ندرّبوا الـ tête وحدها 5 époques، بعد
> نفتحوا آخر جوج blocs بـ learning rate صغير.

**علاش الـ warm-up يزيد 17 نقطة؟**
> خاطر بعد الـ warm-up، الـ backbone يتعلّم خصائص الطيور موش غير خصائص
> ImageNet العامة. الـ F1 طلع من حوالي 27% لـ 44%.

### 2.5 الـ CNN وMobileNet

**شنوة الـ CNN؟**
> réseau ديال convolutions: يمرّ على الصورة بفلاتر صغيرة، يلقى الحدود
> والtextures، بعد يجمّعهم لخصائص أعقد: شكل، ريشة، منقار.

**علاش MobileNetV3-Small؟**
> خاطر خفيف (1.3 مليون paramètre)، سريع على CPU، و pré-entraîné على
> ImageNet. مناسب لجهاز بلا GPU.

**شنوة الـ transfer learning؟**
> ناخذوا réseau تعلّم على ImageNet (مليون صورة، 1000 classe) ونستعملوه
> كبداية. الطبقات الأولى تعرف الحدود والtextures؛ نبدّلوا غير الـ tête
> ونفتحوا شوية من الطبقات الأخيرة.

**شنوة الـ GAP؟**
> Global Average Pooling: ناخذوا moyenne تاع كل خريطة features، فنحصلوا
> على vecteur 576. هذا يقلّل الـ paramètres ويخلّي الموديل ما يهمّوش
> بالضبط وين موجود الطير في الصورة.

**علاش جوج dropout (0.2 و0.3)؟**
> باش نمنعوا الـ overfitting في الـ tête الصغيرة. 0.3 أقوى خاطر قريب من
> الـ sortie.

### 2.6 الـ fusion

**شنوة الـ fusion؟**
> نجمعوا معلومة الصورة ومعلومة النص باش نقرّروا. عندنا 3 طرق:
> - F1: moyenne تاع les probabilités (fusion tardive).
> - F2: نحطّوا الـ vecteurs مع بعضهم ونعلّموا réseau صغير (fusion précoce).
> - F3: "باب" (gate) يتعلّم قداش ناخذوا من الصورة وقداش من النص.

**علاش LayerNorm قبل الconcaténation؟**
> خاطر `v512` و`h256` ما عندهمش نفس الéchelle. كان نحطّوهم مع بعضهم بلا
> normalisation، وحدة تنجم تسيطر على الأخرى بغير ما نحبّوا. LayerNorm
> يرجّع كل vecteur لéchelle مقارنة.

**علاش F2 ربح؟**
> خاطر يتعلّم combinaison non linéaire، موش غير moyenne. ينجم يتعلّم
> "كي الصورة واضحة، سيب شوية من النص". الفرق متوسط +1.21 نقطة على F1.

**علاش F3 فشل؟**
> خاطر الـ gate تسكّر على الصورة: ولّى ياخذ 99% من النص. الموديل قال
> "النص خير" وما رضيش يجرّب الصورة. الـ F3 ولّى نسخة ضعيفة من الـ texte
> (67.25% مقابل 69.41%).

**علاش الـ branches gelées؟**
> باش نضمنوا اللي الربح جاي من الـ fusion، موش من إعادة تدريب الـ branches.
> زيد يقلّل الوقت على CPU ويحافظ على artefacts تاع Phase 3.

### 2.7 الـ metrics

**شنوة الـ précision والـ rappel؟**
> الـ précision: من بين الصور اللي قلنا عليهم "نوع X"، قداش صحاح؟
> الـ rappel: من بين الصور اللي فعلا "نوع X"، قداش لقيناهم؟
> الـ F1 يجمع الزوز: `2PR/(P+R)`.

**علاش F1 macro موش accuracy؟**
> الـ accuracy تنجم تكون مغشوشة: classe ساهلة بكثرة صور تغطّي على classe
> صعيبة. الـ F1 macro يعطي نفس الوزن لكل classe، حتى اللي عندها صور
> قليلة. هكّا ما نخلّيوش classe سهلة تغطّي على classe صعيبة.

**شنوة الـ Top-5؟**
> كي الموديل يعطي 5 أقوى توقعات، قداش من مرة الصنف الصحيح موجود فيهم.
> عندنا 91.95% في F2: في 92% من الحالات، الصنف الصحيح في الخمسة الأوائل.

**شنوة الـ bootstrap؟**
> نعاودوا ناخذوا عيّنات عشوائية من الـ Test بالremise، ونحسبوا الـ metric
> كل مرة. بعد ناخذوا 2.5% و97.5% باش نحصلوا على interval de confiance.
> هكّا نعرفوا قداش النتيجة مستقرة.

**شنوة الـ McNemar؟**
> نقارنوا جوج modèles على نفس الصور. نشوفوا غير الحالات اللي يختلفوا
> فيها: وين A صح وB غلط، ووين العكس. كان الفرق كبير، نقولوا الفرق
> significatif. هنا p=0.0826: الفرق موش significatif.

**شنوة الـ calibration؟**
> كي الموديل يقول "عندي 80% ثقة"، لازم يكون صحيح في 80% من الحالات.
> عندنا الموديل يقول 51% ثقة وهو صحيح في 75%: يعني under-confident في
> المعدّل. أما في بعض الحالات يقول 91% ويغلط، значит الثقة موش مضمونة.
> الـ ECE = 0.239 يوري هذا الإشكال.

### 2.8 الـ zero-shot وCLIP

**شنوة الـ zero-shot؟**
> الموديل يشوف صنف عمره ما شافوش في التدريب، ويعرفو من الاسم ولا من
> الوصف. مثلا CLIP يعرف "Indigo Bunting" من النص، حتى كان ما شافش
> صورتها في التدريب.

**شنوة CLIP؟**
> CLIP فيه جوج encodeurs: واحد للصورة وواحد للنص. تعلّموه باش الصورة
> والوصف تاعها يوليوا قريبين في نفس الـ espace (512 dimension). بعد، كي
> تجيه صورة، يقارنها مع أسماء الأصناف ويختار الأقرب.

**شنوة الـ cosine similarity؟**
> نقيسوا الزاوية بين جوج vecteurs. كي يكونوا في نفس الاتجاه، الـ cosine
> قريب من 1، معناها متشابهين. كي يكونوا متعامدين، قريب من 0، معناها ما
> عندهمش علاقة. في CLIP نقارنوا embedding تاع الصورة بـ embedding تاع
> اسم الصنف. للمتجهات normalized، الـ cosine هو produit scalaire.

**علاش ما نستعملوش softmax في الـ zero-shot؟**
> خاطر الـ cosine موش logit calibré. كان نعملوا softmax، نعطيوا impression
> كاذبة اللي عندنا probabilités. نخلّيوا الـ scores خام ونختاروا argmax.

**علاش ZS-1 وZS-2؟**
> ZS-1 يستعمل prompt واحد. ZS-2 يعمل moyenne تاع 7 صياغات وينجّم يعطي
> prototype أكثر ثبات. ZS-2 جابت 69.11% مقابل 68.91%، أما الفرق موش
> significatif.

**علاش Sayornis جاب 0%؟**
> خاطر Sayornis ماهيش espèce، هي genre: عائلة كاملة تاع phoebes. الـ prompt
> "a photo of a Sayornis" موش دقيق. زيد الصور تنجم تكون أنواع مختلفة
> قريبة. هذا يفسّر جزء من الـ 0%، أما ما يعفيهاش.

**شنوة الـ hubness؟**
> ظاهرة في الـ zero-shot: بعض الـ prototypes يجذبوا برشة صور، حتى اللي
> ماهمش تاعهم. `Acadian_Flycatcher` عندو rappel 79.66% أما précision
> 21.96%: ياخذ صور moucherolles أخرى.

### 2.9 الـ application وStreamlit

**شنوة Streamlit؟**
> framework Python يخلّيك تعمل application web بسرعة، بلا HTML/CSS/JS.
> عندنا صفحة upload، صفحة classification، وصفحة "à propos".

**كيفاش الـ application تتأكد اللي الموديل صحيح؟**
> تحسب SHA-256 تاع كل checkpoint وتقارنوا بالمكتوب في الـ config. كان
> يختلف، ترفض تخدم وتطلع `ArtifactError`. زيد تعاود تبني الـ architecture
> من الكود المصدري وتتأكد من عدد الـ paramètres.

**علاش غير 150 classe في الـ application؟**
> خاطر F2 عندو sortie بـ150 neurone. ما ينجمش يطلع الـ 50 Unseen. الـ
> zero-shot تاع CLIP موش مدمج في الـ application.

**علاش النص لازم بالإنجليزية؟**
> خاطر الـ TF-IDF وE2 تعلّموا على أوصاف CUB بالإنجليزية. نص فرنسي يعطي
> tokens خارج الـ vocab و prediction ضعيفة.

### 2.10 الـ integrity

**كيفاش نتأكدوا اللي ما تبدّلش شيء؟**
> نستعملوا SHA-256: بصمة لكل fichier. قبل ما نبداو، نحسبوا البصمة. بعد
> ما نكمّلوا، نعاودوا نحسبوها. كان تبدّلت، البصمة تتبدّل. في Phase 5،
> 415 fichier ما تبدّلوش، و12 contrôle كاملين نجحوا.

**علاش الـ Test مرة وحدة برك؟**
> خاطر كل مرة تجرّب على الـ Test، تنجم (حتى بغير ما تحس) تبدّل قراراتك:
> تختار modèle، تختار seuil، تصلّح حاجة. كي تجرّب مرة وحدة، النتيجة تبقى
> صادقة.

**علاش نحبسوا الـ prédictions قبل الـ labels في الـ zero-shot؟**
> باش نثبتوا اللي ما شفناش الـ labels قبل ما نتنبّأ. نكتبوا الـ scores
> ونحسبوا hash، بعد نحلّوا الـ labels. هكّا ما ننجّمش نغشّوا في النتيجة.

---

## 3. Analogies rapides pour l'oral

| Concept | Analogie simple |
|---|---|
| **Train / Validation / Test** | Entraînement / choix du modèle / examen final. |
| **Overfitting** | Élève qui apprend les réponses par cœur sans comprendre. |
| **TF-IDF** | Un mot rare mais présent ici est un indice fort ; un mot partout n'indique rien. |
| **F1 macro** | Chaque espèce compte pareil, même la plus rare. |
| **Fusion tardive** | Deux experts votent, on pondère leurs votes. |
| **Fusion précoce** | Les deux experts discutent avant de répondre. |
| **Fusion à portes** | Un chef décide, image par image, à qui donner la parole. |
| **Calibration** | Quand je dis « sûr à 80 % », je dois avoir raison 8 fois sur 10. |
| **Bootstrap** | Rejouer l'examen sur des tirages différents pour voir la marge d'erreur. |
| **McNemar** | Comparer deux élèves uniquement sur les questions où ils divergent. |
| **Zero-shot** | Reconnaître un animal qu'on n'a jamais vu, juste à partir de son nom. |
| **Similarité cosinus** | Deux flèches pointent dans la même direction → elles se ressemblent. |
| **Hubness** | Un aimant trop fort attire aussi des objets qui ne lui appartiennent pas. |
| **SHA-256** | Une empreinte digitale de fichier : si le fichier change, l'empreinte change. |
| **Scellement** | Mettre une enveloppe dans un coffre avant de connaître la réponse. |

---

## 4. Erreurs de vocabulaire à éviter en soutenance

| À éviter | À dire | Pourquoi |
|---|---|---|
| « probabilité » pour un score softmax | « score softmax non calibré » | ECE = 0,239. |
| « précision » pour accuracy | « accuracy » ou « exactitude » | Précision = TP/(TP+FP). |
| « le modèle reconnaît 200 espèces » | « 150 classes Seen ; 50 en zéro-shot » | Deux protocoles distincts. |
| « F2 est significativement meilleur » | « meilleur selon la règle, gain non significatif vs F1 » | p = 0,0826. |
| « 71 % en général » | « 71,48 % sur ce Test interne de 1 329 images » | Validité externe non testée. |
| « CLIP est meilleur que F2 » | « les jeux ne sont pas comparables » | 50 vs 150 classes, autre split. |
| « le texte suffit » | « le texte domine, l'image apporte un gain réel » | +2,78 pt sur le même Test. |
| « Sayornis est une espèce » | « Sayornis est un genre » | Granularité du label CUB. |

---

## 5. Mini-lexique derja ↔ français

| Derja (arabe) | Français | English |
|---|---|---|
| صورة | image | image |
| وصف | description | caption |
| نوع / صنف | espèce / classe | species / class |
| تعلّم | apprentissage | training |
| يختبر | évaluer | evaluate |
| غلط | erreur | error |
| صح | correct | correct |
| يحفظ | mémoriser | memorize |
| يخلّط | confondre | confuse |
| ثقة | confiance | confidence |
| وزن | poids | weight |
| باب | porte | gate |
| قريب | proche | close |
| بعيد | éloigné | far |
| بصمة | empreinte | fingerprint |
| سريع | rapide | fast |
| خفيف | léger | light |
| صعيب | difficile | hard |
| ساهل | facile | easy |

---

## 6. Trois fiches de 30 secondes pour l'oral

**Fiche 1 — « Expliquez votre projet en 30 secondes. »**
> C'est un projet de classification d'oiseaux sur CUB-200-2011. On combine une
> image et un texte pour prédire une espèce parmi 150. L'image seule atteint
> 44,70 %, le texte seul 68,70 %, et la fusion 71,48 % sur le Test interne. On
> teste aussi CLIP en zéro-shot sur 50 espèces jamais vues : 69,11 % de Top-1.

**Fiche 2 — « Pourquoi la fusion ne gagne-t-elle que 2,8 points ? »**
> Parce que le texte est déjà très fort et que les branches sont gelées. La
> fusion ajoute surtout de la silhouette et de la posture. Le gain est réel,
> +6,35 points de F1 sur le sous-ensemble strict, mais il reste modeste.

**Fiche 3 — « Quelle est votre contribution principale ? »**
> Un protocole expérimental honnête : audit du dataset, splits étanches,
> sélection sur Validation, Test scellé évalué une fois, analyse stricte,
> zéro-shot gelé avant labels, et vérification SHA-256 de 415 artefacts. Le
> score n'est pas un record ; la démarche est reproductible et documentée.

