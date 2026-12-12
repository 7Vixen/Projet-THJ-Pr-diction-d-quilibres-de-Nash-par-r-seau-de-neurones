# Projet THJ — Prédiction d'équilibres de Nash par réseau de neurones

Projet de **Théorie des jeux** (M2 Informatique Visuelle, 2026/2027).
On entraîne un réseau qui prend les matrices de gains `(A, B)` d'un jeu bimatriciel
(2 joueurs, somme quelconque) et prédit **directement** un équilibre de Nash en
stratégies mixtes `(x̂, ŷ)` — sans résoudre de système d'équations à l'inférence.

> Inspiration imposée : chapitre 3 de la thèse de Dawen Wu (BiCNN, Paris-Saclay 2023).
> **Architecture différente** : transformer à **attention axiale**, sans encodage de
> position, indépendant de la taille du jeu.

---

## 1. Ce qui est implémenté (correspondance avec le sujet)

| Exigence | Où |
|---|---|
| Dataset : jeux + équilibres, étiquettes par **notre** Lemke-Howson | `src/lemke_howson/`, `src/datasets/` |
| Jeux connus à équilibre analytique (matching pennies pondéré, jeux classiques) | `src/datasets/generators.py` |
| Jeux difficiles à équilibre réellement mixte | `weighted_matching_pennies` (probabilités arbitrairement petites) |
| Représentation d'entrée gérant `(m, n)` variables | `src/models/axial_transformer.py` |
| Généralisation à des tailles jamais vues | splits `test_unseen` (13×13 à 17×17, rectangulaires) |
| Perte adaptée (regret principal + gains, entropie optionnelle) | `src/losses/combined.py` |
| Entraînement local 8 Go (bf16, budget d'attention, checkpoints) | `src/training/trainer.py` |
| Évaluation vs nashpy (référence indépendante) | `src/eval/compare_nashpy.py`, `scripts/evaluate.py` |
| Baselines (uniforme, aléatoire, réponse pure, Deep Sets, CNN/BiCNN) | `src/eval/strategy_baselines.py`, `src/models/baselines.py` |
| Tests unitaires | `tests/` |
| Justifications écrites | `docs/justifications.md` |

Création du modèle, choix de perte, protocole d'évaluation et limites sont détaillés
dans `docs/justifications.md` ; la trame du rapport est dans `docs/rapport_outline.md`.

---

## 2. Installation

Python **3.11 ou 3.12** recommandé (PyTorch ne publie pas encore de roue stable pour
toutes les versions très récentes — sous Python 3.14, `import torch` échoue).
Toutes les commandes `python` ci-dessous supposent donc l'interpréteur du venv.
Depuis la racine du projet :

```bash
# Windows (Git Bash / PowerShell) — créer un venv
py -3.12 -m venv .venv
source .venv/Scripts/activate        # PowerShell : .venv\Scripts\Activate.ps1

# PyTorch (choisir la roue CUDA adaptée ; ici CUDA 12.4)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Vérification rapide du device :

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`nashpy` est **optionnel** (uniquement pour la comparaison finale). `pygambit`
(et `gamut.jar`) est optionnel pour la famille GAMUT.

---

## 3. Démarrage rapide

### 3.1 Pipeline complet en miniature (~2–5 min, CPU)

```bash
python scripts/generate_data.py --config configs/debug.yaml --workers 1
python scripts/train.py --config configs/debug.yaml
python scripts/evaluate.py --config configs/debug.yaml \
    --checkpoint checkpoints/debug_*/best.pt --splits test_seen test_unseen --baselines
```

(`checkpoints/debug_<timestamp>/best.pt` : adapter le chemin au dossier créé.)

### 3.2 Entraînement réel (RTX 4070 Laptop)

```bash
# 1) Générer et étiqueter les jeux (CPU, parallélisable ; goulot d'étranglement)
python scripts/generate_data.py --config configs/default.yaml --workers 4

# 2) Entraîner (GPU, bf16 ; ~27 min sur RTX 4070 pour 80 epochs, v3)
python scripts/train.py --config configs/default.yaml

# 3) Évaluer : regret/gains par taille et famille + comparaison nashpy + baselines
python scripts/evaluate.py --config configs/default.yaml \
    --checkpoint checkpoints/axial_<timestamp>/best.pt \
    --splits val test_seen test_unseen --nashpy --benchmark --baselines
```

Les résultats (CSV + Markdown + figures) sont écrits dans `reports/`.

> **Limite assumée de nashpy** : au-delà de ~12 stratégies au total, son
> `lemke_howson_enumeration` devient très lent et numériquement instable
> (débordement du tableau, rupture franche constatée sur 17×17 ; certains 12×12
> n'aboutissent pas). La comparaison est donc bornée à `m+n <= 12`
> (`--nashpy-max-size`), plus la programmation linéaire pour les jeux à somme
> nulle de toute taille. Les jeux hors limite sont signalés « non comparés » ;
> nos étiquettes, elles, viennent de notre Lemke-Howson, robuste sur toutes les tailles.
> Les sorties nashpy invalides (NaN, regret > 1e-6 — observé sur certains jeux
> rectangulaires) sont automatiquement filtrées : la comparaison ne retient que des
> références vérifiées par le regret.

### 3.3 Démo sans entraînement

```bash
python scripts/demo.py                                  # Lemke-Howson sur jeux classiques
python scripts/demo.py --checkpoint path/to/best.pt     # prédictions du modèle + regret
```

---

## 4. Structure du dépôt

```
configs/                 YAML d'expériences (default, debug)
data/                    cache de jeux (généré, non commité), GAMUT optionnel
src/
  lemke_howson/          notre solveur (NumPy pur, vérification du regret)
  datasets/              générateurs, GAMUT, cache, batching par taille, normalisation
  models/                transformer axial + baselines (Deep Sets, CNN)
  losses/                regret + MSE gains (+ entropie)
  training/              boucle AMP bf16, checkpoints, reprise, CSV
  eval/                  métriques, comparaison nashpy, baseline naïves, rapport
scripts/                 CLI : generate_data, train, evaluate, demo
tests/                   pytest (LH, équivariance, tailles, splits, perte, smoke)
docs/                    justifications et trame de rapport
reports/                 figures et tableaux (généré)
```

---

## 5. Données et étiquettes

**Toutes les étiquettes d'entraînement viennent de notre Lemke-Howson**
(`src/lemke_howson/core.py`, implémentation par pivots complémentaires à test de
ratio lexicographique). Chaque équilibre est **vérifié** (regret ≈ 0) avant d'être
accepté.

Familles disponibles :

- `random_uniform`, `random_normal`, `random_integers`, `random_sparse` ;
- `zero_sum_uniform` (somme nulle, souvent mixte) ;
- `matching_pennies` / `weighted_matching_pennies` : unique équilibre complètement
  mixte, probabilités ∝ 1/poids — contrôle direct de la difficulté (`ratio`) ;
- `classic` : dilemme du prisonnier, matching pennies, bataille des sexes, chicken,
  chasse au cerf, RPS ;
- `gamut` (optionnel) : import de `.nfg` via pygambit, équilibres recalculés par LH.

Règles respectées : un batch = une seule taille ; entraînement sur 2–16 (et
rectangulaires 3×9, 5×16, 8×14…) ; test sur 17–22 et tailles rectangulaires jamais
vues ; splits stricts par jeu (aucun jeu partagé entre train/val/test).

---

## 6. Choix techniques (résumé)

- **Attention axiale** (lignes puis colonnes) : la meilleure réponse est un `argmax`
  global sur une ligne/colonne, que l'attention capture mieux qu'une convolution 3×3.
- **Aucun encodage de position absolu** : équivariance aux permutations et
  généralisation en taille par construction (testé jusqu'à 64×64 en forward).
- **Lecture hybride** (v2) : pour chaque ligne, agrégation moyenne + **MAX** +
  attention pooling + contexte global, puis petit MLP → un logit par stratégie.
  Le MAX est le biais inductif « meilleure réponse » ; l'attention pooling apprend
  quels adversaires compter.
- **Canaux d'entrée enrichis** : `[a, b, (a-b)/2]` après normalisation, pour exposer
  l'avantage relatif de chaque case.
- **Normalisation affine interne** (moyenne/écart-type par matrice) : `aA + b`
  (a > 0) ne change pas l'équilibre.
- **Perte calculée sur les jeux normalisés** : sans cela, les jeux à gains entiers
  (~10) domineraient les jeux uniformes (~0.2) ; les gains de référence subissent la
  même transformation.
- **Augmentation par échange des joueurs** `(A,B) → (Bᵀ,Aᵀ)` pendant l'entraînement :
  symétrie exacte du problème (non redondante, contrairement aux permutations
  auxquelles le modèle est déjà équivariant).
- **EMA des poids** : validation et sélection du meilleur checkpoint sur la moyenne
  exponentielle (`decay=0.998`), plus stable.
- **Pondération de perte par famille** (v3) : matching pennies ×2,5 et random_normal
  ×1,3, après analyse des faiblesses de la v2. Données difficiles renforcées
  (3 ratios 10/20/50 pour matching pennies).
- **Budget d'attention** `m·n·(m+n)` par batch : réduit automatiquement le batch
  pour les grands jeux (8 Go de VRAM).
- **bf16 sous autocast**, regret/gains recalculés en float32.
- **nashpy = référence uniquement**, jamais utilisé pour étiqueter.

---

## 7. Tests

```bash
pytest -q
```

Les tests couvrent notamment :

- LH : jeux classiques, jeux aléatoires, jeux dégénérés, regret ≈ 0, simplex ;
- invariance affine, générateurs et équilibre analytique ;
- modèle : tailles 2×2 → 25×25, **équivariance** permutations lignes/colonnes,
  invariance affine, distributions valides ;
- perte : regret nul à l'équilibre, dérivabilité, signe de l'entropie ;
- données : splits sans fuite, reproductibilité, batching une seule taille ;
- métriques et comparaison nashpy (si installé) ;
- smoke test complet génération → entraînement → checkpoint → reprise.

---

## 8. Conseils d'exploitation (8 Go, laptop)

- Le calcul des étiquettes est le goulot : le cache `.npz` évite de régénérer.
- Surveiller `nvidia-smi` ; réduire `train.batch.attention_budget` si OOM.
- Checkpoints `last.pt`/`best.pt` réguliers + reprise : `--resume`.
- `num_workers` : tester 0 ou 2 sous Windows (spawn).
- Graines fixées et journalisées ; la config complète est copiée dans chaque run.
- Ne jamais ajuster les jeux de test pour améliorer les scores.

## 8bis. Résultats mesurés (v3)

| Méthode | Regret moyen | Succès@0,01 | Succès@0,05 |
|---|---|---|---|
| Uniforme | 1,244 | 0,0 % | 0,05 % |
| Meilleure réponse pure | 3,308 | 5,7 % | 6,9 % |
| **Transformer axial v3 (EMA)** | **0,0455** | **32,7 %** | **77,9 %** |

- Tailles jamais vues (19–24) : regret **0,0338**, succès@0,05 **86,8 %** →
  la généralisation en taille est confirmée.
- Faiblesse : matching pennies (regret 0,114, succès@0,01 nul) — équilibre mixte
  unique à très petites probabilités.
- Détails, ablations et résultats négatifs : **`reports/RESULTS.md`**.

## 9. Montée en taille (« n'importe quelle taille »)

Le modèle n'a **aucun paramètre dépendant de `(m, n)`** : pas d'encodage de position,
attention axiale, agrégations par ligne/colonne. Une même instance traite 2×2,
3×17, 64×64 ou 100×3. La limite pratique est la mémoire/compute, pas l'architecture :

- coût d'attention : `O(m·n·(m+n))` ; mémoire d'activation : `O(batch·m·n·d)` ;
- le sampler réduit automatiquement le batch quand la taille augmente.

Banc d'essai (temps et VRAM par taille, avec vérification des distributions) :

```bash
python scripts/benchmark_sizes.py --config configs/default.yaml \
    --checkpoint checkpoints/axial_v2_<timestamp>/best.pt \
    --sizes 2x2 8x8 16x16 32x32 64x64 100x100 3x50 50x3
```

Le forward est couvert par les tests jusqu'à **64×64** ; l'entraînement couvre
2–18 (et rectangulaires), le test des tailles **jamais vues** 19–24.

Mesures sur la RTX 4070 (batch 1, bf16, checkpoint v3) :

| Taille | ms/forward | VRAM max |
|---|---|---|
| 16×16 | 6,8 | 71 Mo |
| 100×100 | 10,5 | 100 Mo |
| 256×256 | 75,2 | 270 Mo |
| **512×512** | 353,4 | **874 Mo** |
| 8×2000 | 36,7 | 154 Mo |

Aucun paramètre ne dépend de la taille : la limite est mémoire/compute, pas
l'architecture.

## 10. Reproductibilité

Chaque run sauvegarde `config.yaml`, les courbes `train_log.csv`/`val_log.csv`,
les checkpoints (modèle + EMA + optimiseur + epoch + graine) et les seuils de perte.
`log_environment()` journalise versions Python/NumPy/PyTorch/CUDA au démarrage.
