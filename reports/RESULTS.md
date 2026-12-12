# Résultats mesurés — Projet THJ (v3)

Protocole : regrets et gains calculés sur les **gains bruts** (pas normalisés),
2 140 jeux de validation/test, tous les splits confondus.
Métriques principales : regret total `r1 + r2` (nul ssi équilibre), taux de jeux
avec regret ≤ ε, MAPE/MAE des gains. Un batch d'évaluation ne contient qu'une taille.

## 1. Comparaison principale

| Méthode | Regret moyen | Regret max | Succès@0,01 | Succès@0,05 |
|---|---|---|---|---|
| Uniforme | 1,244 | 11,89 | 0,0 % | 0,05 % |
| Aléatoire | 1,570 | 22,48 | 0,0 % | 0,23 % |
| Meilleure réponse pure | 3,308 | 46,31 | 5,7 % | 6,9 % |
| **v2 (50 ep., 1,4 M param.)** | **0,0703** | 1,13 | 29,8 % | 61,4 % |
| **v3 (80 ep., 2,9 M param.)** | **0,0455** | 0,83 | **32,7 %** | **77,9 %** |

v3 vs v2 sur **les mêmes jeux** : regret moyen **−35 %**, succès@0,05 **+16,5 pts**.
Inférence v3 : **0,44 ms/jeu** sur RTX 4070 (bf16).

## 2. Par split (v3)

| Split | n | Regret moyen | P95 | Max | Succès@0,01 | Succès@0,05 |
|---|---|---|---|---|---|---|
| val (tailles vues) | 659 | 0,0475 | 0,243 | 0,694 | 31,7 % | 76,0 % |
| test_seen (tailles vues) | 1 081 | 0,0485 | 0,223 | 0,834 | 33,3 % | 75,9 % |
| **test_unseen (19–24, jamais vues)** | 400 | **0,0338** | 0,124 | 0,642 | 32,5 % | **86,8 %** |

→ La généralisation aux tailles inédites est **aussi bonne (voire meilleure)** que
sur les tailles vues : l'architecture est bien indépendante de `(m, n)`.

## 3. Par famille (test_seen, v3)

| Famille | n | Regret moyen | Succès@0,01 | Succès@0,05 |
|---|---|---|---|---|
| random_uniform | 345 | 0,0110 | 67,3 % | 95,4 % |
| zero_sum_uniform | 228 | 0,0282 | 8,8 % | **97,8 %** |
| random_normal | 228 | 0,0449 | 47,4 % | 70,2 % |
| **matching_pennies** (mixte difficile) | 280 | **0,1143** | 0,0 % | 38,6 % |

matching pennies reste la faiblesse principale : l'équilibre est unique, complètement
mixte, avec des probabilités très petites (ratio 10/20/50). Le succès@0,01 y est nul,
mais le succès@0,05 est passé de 20 % (v2) à 38,6 % (v3) et le regret de 0,194 à 0,114.

## 4. Montée en taille (forward, batch 1, bf16, RTX 4070)

| Taille | Tokens | ms/forward | VRAM max |
|---|---|---|---|
| 2×2 | 4 | 6,7 | 70 Mo |
| 16×16 | 256 | 6,8 | 71 Mo |
| 64×64 | 4 096 | 7,0 | 82 Mo |
| 100×100 | 10 000 | 10,5 | 100 Mo |
| 256×256 | 65 536 | 75,2 | 270 Mo |
| **512×512** | 262 144 | 353,4 | **874 Mo** |
| 8×2000 | 16 000 | 36,7 | 154 Mo |

Aucun paramètre ne dépend de `(m, n)` ; la limite est la mémoire/compute, pas
l'architecture. Une même instance traite 2×2 comme 512×512.

## 5. Résultats négatifs (à rapporter)

- **TTA par échange des joueurs** (moyenne des deux orientations) : regret 0,100 vs
  0,054 sans → **dégrade**. La moyenne de deux distributions n'est pas un équilibre.
- **Ensemble v2 + v3** (moyenne des probabilités) : 0,115 → **dégrade**. Un ensemble
  de modèles différents ne préserve pas les équilibres ; à éviter.
- **nashpy** : 83 références comparées, **toutes valides** (regret ≤ 1e-4) ;
  `support_enumeration` (≤ 6×6) et LP (somme nulle, toute taille) sont fiables ;
  `lemke_howson_enumeration` peut boucler sur des jeux dégénérés (n'utilisé qu'en
  secours, avec 3 étiquettes max).

## 6. Coût d'entraînement

- Dataset : 9 272 jeux, 0 échec, 16 s (4 workers CPU).
- v3 : 80 epochs, 130 batches/epoch, ~27 min sur RTX 4070 (bf16), pic VRAM < 1 Go.
- Modèle : 2 893 764 paramètres (`d_model=160`, 8 blocs, 4 têtes), lecture hybride.
