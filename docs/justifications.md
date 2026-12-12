# Notes de justification (à reprendre dans le rapport)

Ce fichier consigne les décisions de conception **au moment où elles sont prises**,
comme demandé dans les conventions de travail.

## 1. Représentation d'entrée

- Chaque case `(i, j)` est un token `[a_ij, b_ij]` (gains bruts, puis normalisation
  interne). Un batch contient une seule taille : les tenseurs restent denses, sans
  padding ni masque.
- **Normalisation affine** : `A' = (A - mean(A)) / std(A)` par matrice. Justification :
  `aA + b` avec `a > 0` ne modifie pas les meilleures réponses (la somme des
  probabilités vaut 1), donc pas l'équilibre. Les statistiques sont calculées sur
  toute la matrice, donc invariantes aux permutations de lignes/colonnes.
- Pas d'encodage de position absolu : il casserait l'équivariance et empêcherait la
  généralisation aux tailles non vues.

## 2. Architecture : transformer à attention axiale

- Chaque bloc : attention lignes → attention colonnes → MLP, résidus + LayerNorm
  (pré-norm). Pas de BatchNorm (dépendante de la taille de batch, interdite ici).
- **Pourquoi l'attention axiale plutôt qu'une convolution 3×3 (BiCNN)** : une
  meilleure réponse est `argmax` sur **toutes** les stratégies d'un joueur. Une
  convolution locale ne compare que des voisins ; l'attention compare tous les tokens
  d'une même ligne/colonne. C'est l'argument central à développer dans le rapport.
- **Pourquoi axiale plutôt que full attention sur m·n tokens** : le coût passe de
  `O((mn)²)` à `O(mn(m+n))`, ce qui tient sur 8 Go pour des tailles ≤ ~25.
- Sortie (v2, lecture hybride) : pour chaque ligne, agrégation de ses tokens par
  moyenne, **MAX** et attention pooling, + contexte global (moyenne de tous les
  tokens), puis petit MLP → un logit par ligne → softmax. Idem par colonne.
  Justification : une meilleure réponse est un `argmax` sur les stratégies ; le MAX
  apporte ce biais inductif, l'attention pooling apprend quels éléments compter,
  le contexte global permet des comparaisons à l'échelle du jeu. Toutes ces
  agrégations restent invariantes aux permutations de l'axe agrégé et préservent
  l'équivariance sur l'autre axe.
- Canaux d'entrée `[a, b, (a-b)/2]` (après normalisation) : l'avantage relatif
  entre les deux joueurs est une information utile et peu coûteuse.
- `output_mode='shared'` partage la tête de lecture entre joueurs ; la symétrie
  complète `(A,B) → (Bᵀ,Aᵀ)` n'est pas garantie par construction (modules lignes et
  colonnes distincts). On l'obtient en pratique par **augmentation** : à chaque
  batch, avec probabilité 0.5, on échange les joueurs (`src/training/augment.py`),
  ce qui est une symétrie mathématique exacte et non redondante.
- EMA des poids (decay 0.998) : validation et sélection du checkpoint sur la moyenne
  exponentielle, plus stable que les poids bruts.

## 3. Perte

- **Regret comme terme principal** :
  `r1 = max_i(Ay)_i − x^T A y`, `r2 = max_j(x^T B)_j − x^T B y`, `r = r1 + r2`.
  Propriétés : `r ≥ 0`, `r = 0` ssi équilibre, indépendant de l'équilibre de
  référence — indispensable quand plusieurs équilibres existent.
- **Normalisation de la perte** : le modèle normalise chaque matrice en entrée ;
  la perte est calculée sur les **mêmes matrices normalisées** (et les gains de
  référence subissent la transformation affine correspondante). Sans cela, les jeux
  à gains entiers domineraient les jeux uniformes dans le gradient.
- **MSE sur les gains** `(u1, u2)` vs gains de référence (comme la thèse) : stabilise
  l'échelle des gains prédits, mais ne doit pas dominer le regret (poids 0.05 par
  défaut). Poids à ablater dans le rapport (`w_gain ∈ {0, 0.05, 0.1, 1}`).
- **Entropie** : bonus désactivé par défaut. Si activé, justifier qu'il évite
  l'effondrement vers des stratégies pures, sans dégrader le regret.
- Calcul du regret et des gains en **float32**, même sous autocast bf16.

## 4. Données

- Palettes variées (uniforme, normale, entiers, creux, somme nulle) + familles
  structurées + jeux difficiles : évite un biais de distribution.
- `weighted_matching_pennies` : `A = diag(a)`, `B = J − diag(b)`, unique équilibre
  `x_i ∝ 1/b_i`, `y_i ∝ 1/a_i`. En tirant les poids log-uniformes sur `[1, ratio]`,
  on obtient des probabilités d'équilibre petites (analogue des jeux « small
  probability » de Fearnley–Igwe–Savani) avec une étiquette exacte.
- Les jeux classiques ne servent qu'en train/val (corpus minuscule : les mettre en
  test créerait une fuite). Les splits sont générés avec des graines distinctes et
  des jeux distincts ; un test vérifie l'absence de doublons exacts entre splits.
- Test « tailles vues » et « tailles jamais vues » séparés (17–22, rectangulaires).

## 5. Étiquettes

- Notre Lemke-Howson (pivots complémentaires, test de ratio lexicographique) :
  aucune bibliothèque de résolution. Plusieurs étiquettes relâchées pour récolter
  plusieurs équilibres et classer les jeux purs/mixtes.
- **Vérification systématique** : l'équilibre analytique ou calculé n'est accepté que
  si `regret < 1e-7` ; sinon on retente d'autres étiquettes, puis on rejette le jeu.
- nashpy n'intervient **jamais** dans la fabrication des étiquettes.

## 6. Entraînement local (8 Go)

- `SizeBatchSampler` : budget `m·n·(m+n)` par batch ; le batch rétrécit pour les
  grands jeux (ex. budget 200 000 : ~57 jeux en 12×12, ~6 en 25×25).
- Attention PyTorch optimisée (`F.scaled_dot_product_attention`), bf16 autocast,
  accumulation de gradient, clipping, AdamW + warmup/cosinus.
- Modèle modeste (d_model 96, 4 blocs, 4 têtes ≈ 0,3 M paramètres) : surdimensionner
  n'aide pas sur des jeux ≤ 17×17 et coûte de la VRAM.
- Checkpoints fréquents (`last.pt`, `best.pt`) avec optimiseur, epoch, graine et
  config ; reprise via `--resume`. Courbes en CSV (TensorBoard optionnel).

## 7. Évaluation

- Comparer **par regret et gains**, pas vecteur contre vecteur (multiplicité des
  équilibres). Distance TV à l'équilibre nashpy le plus proche = indicateur secondaire.
- Métriques : regret moyen/max/p95, taux de jeux avec regret ≤ 0,01 et ≤ 0,05, MAPE
  des gains, temps d'inférence vs LH vs nashpy.
- Résultats séparés : tailles vues / non vues, familles, jeux purs vs mixtes.
- **Limites de nashpy constatées** : au-delà de m+n ≈ 12, `lemke_howson_enumeration`
  devient très lent et numériquement instable (débordement du tableau, blocages sur
  certains 12×12, rupture franche sur 17×17) ; certaines sorties sur jeux
  rectangulaires (ex. 7×3) ne sont pas des équilibres, voire ont une mauvaise
  longueur. La référence nashpy est donc bornée à m+n ≤ 12 (jusqu'à 6×6 ; plus la
  LP pour les jeux à somme nulle de toute taille), et chaque équilibre nashpy est
  vérifié par le regret avant d'être retenu. Les jeux hors limite sont signalés
  « non comparés ».
- Baselines : uniforme, aléatoire, meilleure réponse pure (un pas), Deep Sets, CNN
  locale (inspirée BiCNN), et oracle LH (regret 0).

## 8. Version v3 : ce qui a été ajouté après la v2

Analyse de la v2 (regret 0,052, 35 % succès@0,01) : les erreurs se concentrent sur
**matching pennies** (0,138, 0 % à 0,01) et **random_normal** (0,059). La v3 cible
ces familles :

- plus de données difficiles (matching pennies à 3 ratios 10/20/50 : 1 890 jeux) ;
- **pondération de la perte par famille** (matching ×2,5, normal ×1,3) ;
- modèle plus large (d_model 160, 8 blocs, ~2,9 M paramètres) et 80 epochs ;
- tailles d'entraînement étendues à 2–18, test 19–24 ;
- validation/sélection sur EMA, toujours.

Résultat (mêmes jeux de test) : regret 0,0455 vs 0,0703 (v2), succès@0,05 77,9 %
vs 61,4 %. Les tailles jamais vues restent au niveau des tailles vues (0,034).

**Résultats négatifs mesurés** (à garder dans le rapport) :
- symétrisation à l'inférence (moyenne des deux orientations) : 0,100 > 0,054 ;
- ensemble de la v2 et de la v3 (moyenne des probabilités) : 0,115 > 0,046.
Moyenner des politiques n'est pas préserver un équilibre ; à ne pas refaire.

**nashpy** : `support_enumeration` (≤ 6×6) et LP (somme nulle, toute taille) sont
fiables et exhaustifs pour la référence ; `lemke_howson_enumeration` peut boucler
sur des jeux dégénérés, il n'est utilisé qu'en secours (3 étiquettes max).

## 9. Limites assumées

- Le test en taille non vue reste une extrapolation ; mesurer la dégradation plutôt
  que la supposer nulle.
- La MSE des gains peut pénaliser un équilibre valide différent de la référence ;
  le regret pondéré compense ce biais.
- Les très grands jeux (> ~30×30) ne tiennent pas en mémoire d'attention sur 8 Go
  sans masking/checkpointing d'activations (hors périmètre).
- GAMUT dépend d'une installation externe (pygambit + gamut.jar) : famille optionnelle.
