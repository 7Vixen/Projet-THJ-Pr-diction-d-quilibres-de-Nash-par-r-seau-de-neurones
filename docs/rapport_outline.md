# Trame du rapport (français)

## 1. Introduction
- Problème : prédire un équilibre de Nash mixte d'un jeu bimatriciel sans résolution
  d'équations à l'inférence.
- Inspiration : thèse de D. Wu (BiCNN), chapitre 3 — ce qui est repris (protocole,
  perte sur les valeurs) et ce qui est écarté (architecture).
- Contributions : transformer axial, jeu de données multi-tailles étiqueté par notre
  Lemke-Howson, protocole d'évaluation par regret vs nashpy.

## 2. État de l'art (bref)
- Équilibres de Nash et complexité ; Lemke-Howson ; support enumeration.
- Apprentissage pour les jeux : BiCNN, Deep Sets, GNN bipartis, méthodes de
  « equilibrium learning » (regret/exploitability).
- Positionnement : pourquoi un transformer sans positions.

## 3. Méthode
### 3.1 Représentation et symétries
- Tokens par case, pas d'encodage absolu, normalisation affine, équivariance.
### 3.2 Architecture
- Schéma d'un bloc axial (attention lignes/colonnes/MLP), complexité, tailles.
- Choix des hyperparamètres (d_model, blocs, têtes) justifiés par la VRAM.
### 3.3 Perte
- Regret (formules), MSE des gains, entropie optionnelle, pondérations.
### 3.4 Données
- Sources (aléatoires, classiques, matching pennies pondéré, GAMUT optionnel).
- Difficulté et équilibres mixtes (Fearnley et al. ; familles small-probability).
- Génération des étiquettes, vérification du regret, splits et anti-fuite.
### 3.5 Entraînement
- Budget d'attention, batching une taille, bf16, accumulation, warmup/cosinus,
  checkpoints/reprise, graines et reproductibilité.

## 4. Expériences et résultats
- Tableau 1 : regret moyen/max, succès@0.01/0.05, MAPE des gains, par split.
- Tableau 2 : résultats par famille (aléatoire vs structuré vs difficile).
- Tableau 3 : résultats par taille, tailles vues vs jamais vues (13–17, rectangulaires).
- Figures : distribution des regrets, regret vs taille, succès par famille.
- Baselines : uniforme, aléatoire, réponse pure, Deep Sets, CNN, oracle LH.
- Comparaison nashpy : validité croisée, distance aux équilibres, temps d'inférence.
- Ablations : `w_gain ∈ {0, 0.1, 1}`, `output_mode`, profondeur, sans normalisation,
  avec/sans familles difficiles ; éventuellement prédiction + raffinement (bonus).

## 5. Discussion
- Équivariance et généralisation en taille : ce qui marche, ce qui casse.
- Multiplication des équilibres : pourquoi regret > MSE vecteurs.
- Erreurs typiques (jeux dégénérés, supports quasi nuls, grandes tailles).
- Coût énergétique / temps sur laptop.

## 6. Limites et perspectives
- Extrapolation au-delà de 17×17, jeux à nombreux équilibres, GAMUT complet,
  raffinement par la méthode de la Partie I, variantes (GNN, attention complète).

## 7. Conclusion

## Annexes
- Preuves/rappel de Lemke-Howson, formules, hyperparamètres complets, extraits de
  journaux, instructions de reproduction (`README.md`).
