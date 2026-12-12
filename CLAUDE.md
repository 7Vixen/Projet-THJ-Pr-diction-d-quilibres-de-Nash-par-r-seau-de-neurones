# CLAUDE.md — Projet TP, Partie II : prédiction d'équilibres de Nash par réseau de neurones

## Contexte
Projet de Théorie des jeux (Master 2 Informatique Visuelle 2026/2027), remise le 17 décembre 2026.
Objectif : entraîner un réseau de neurones qui prend les matrices de gains (A, B) d'un jeu bimatrix
(2 joueurs, somme quelconque) et prédit **directement** un équilibre de Nash en stratégies mixtes (x̂, ŷ),
sans résoudre de système d'équations au moment de l'inférence.

Source d'inspiration imposée : thèse de Dawen Wu (Paris-Saclay, 2023), chapitre 3 (BiCNN).
**On s'en inspire, on ne reprend pas leur architecture.** Notre choix : transformer à attention axiale.

## Exigences du sujet (à respecter et à justifier dans le rapport)
1. Dataset : matrices de gains (inputs) + équilibres (outputs), en combinant
   - des jeux dont les équilibres sont calculés par nous (notre Lemke-Howson du devoir maison, ou notre Partie I),
   - des jeux existants à équilibres connus.
2. Fonction de perte adaptée au problème (voir section Loss).
3. Représentation d'entrée gérant des tailles (m, n) variables.
4. Généralisation à des tailles jamais vues à l'entraînement.
Aucune restriction sur l'architecture, mais tout choix doit être justifié.

## Principe de conception : exploiter les symétries du problème
- **Équivariance aux permutations** : permuter les lignes (ou colonnes) de A et B permute x̂ (ou ŷ) de la même façon.
- **Symétrie entre joueurs** : (A, B) -> (Bᵀ, Aᵀ) échange les rôles de x̂ et ŷ.
- **Invariance affine** : aA + b (a > 0) ne change pas l'équilibre. Toujours normaliser les gains.
Le modèle ne doit PAS utiliser d'encodage de position absolu (sinon il perd l'équivariance et la généralisation en taille).

## Architecture (transformer à attention axiale)
- Entrée : tenseur (m, n, 2) avec les gains [a_ij, b_ij], normalisés. Chaque case (i, j) est un token.
- Projection linéaire de chaque token vers une dimension d_model.
- L blocs, chacun composé de :
  1. attention multi-têtes **le long des lignes** (les n tokens d'une même ligne s'attendent entre eux),
  2. attention multi-têtes **le long des colonnes**,
  3. MLP + connexions résiduelles + normalisation (LayerNorm, PAS de BatchNorm dépendant de la taille du batch/jeu).
- Sortie : agrégation (moyenne) des tokens par ligne -> un logit par ligne -> softmax = x̂ (taille m).
  Idem par colonne -> ŷ (taille n). Une tête de sortie par joueur (ou tête partagée + symétrie d'échange).
- Pas de couche dépendant de (m, n) : même modèle pour toute taille.
- Justification à écrire : l'équilibre implique des comparaisons globales (meilleure réponse = argmax sur toutes
  les stratégies), ce que l'attention capture mieux qu'une convolution locale 3x3.
- Écarté : LLM (tokenisation des nombres, casse les symétries, coût), classification préalable de la taille
  (inutile si l'architecture est indépendante de la taille).
- Alternatives à tester comme baselines : GNN biparti, Deep Sets (agrégation ligne/colonne), BiCNN de la thèse.

## Fonction de perte
Un jeu peut avoir plusieurs équilibres : comparer (x̂, ŷ) à UN équilibre de référence est injuste.
Combiner :
- **Regret (terme principal)** : pour le joueur 1, max_i (Aŷ)_i − x̂ᵀAŷ ; pour le joueur 2, max_j (xᵀB)_j − x̂ᵀBŷ.
  Nul si et seulement si (x̂, ŷ) est un équilibre, indépendant de l'équilibre de référence.
- **Erreur sur les gains** (comme la thèse) : MSE entre x̂ᵀAŷ, x̂ᵀBŷ et les gains d'équilibre de référence.
- Terme optionnel de régularisation (entropie) à justifier si utilisé.
Pondération des termes = hyperparamètre, à documenter dans le rapport.

## Données
Trois sources, à mélanger et à étiqueter par leur origine :
1. **Jeux aléatoires** : distributions variées (uniforme, normale, entiers, ...), tailles variées.
2. **Jeux de familles connues** : bibliothèque GAMUT (35 classes de jeux, générateur Java de Nudelman et al. 2004,
   utilisable via `pygambit` avec `generate_gamut` et le fichier `gamut.jar`), et jeux classiques 2x2
   (dilemme du prisonnier, chicken, matching pennies, bataille des sexes, ...).
3. **Jeux difficiles sans équilibre pur** : générateurs de Fearnley, Igwe, Savani (« An empirical study of finding
   approximate equilibria in bimatrix games », code sur bimatrix-games.github.io), car beaucoup de jeux GAMUT ont
   des équilibres purs et sont trop faciles. Il faut aussi des jeux à équilibres réellement mixtes.
Règles :
- Un batch = une seule taille (m, n) ; on varie les tailles d'un batch à l'autre.
- Entraînement sur un ensemble de tailles (ex. 2 à 15), **test sur des tailles plus grandes jamais vues**.
- Split train/val/test strict, par jeu. Jamais de fuite entre les trois.
- Augmentation gratuite : permutations lignes/colonnes, transposition (échange des joueurs), transformation affine.
- Étiquettes : équilibre calculé par NOTRE Lemke-Howson (sans bibliothèque, conformément au devoir maison).
  Vérifier l'équilibre étiqueté (regret ≈ 0) avant de l'accepter dans le dataset.

## Évaluation et comparaison avec nashpy
nashpy sert UNIQUEMENT de référence indépendante pour comparer, pas pour fabriquer les données d'entraînement
(les équilibres d'entraînement viennent de notre implémentation).
- Pour chaque jeu de test : lancer nashpy (`lemke_howson`, `support_enumeration` si la taille le permet)
  et comparer avec la prédiction du réseau.
- **Comparer par regret et par gains, pas vecteur contre vecteur** (multiplicité des équilibres).
  Si on veut une comparaison de stratégies : distance au plus proche équilibre de la liste de nashpy.
- Métriques : regret moyen et max (ε-équilibre), MAPE sur les gains, taux de jeux avec regret < ε (ex. 0.01),
  temps d'inférence vs nashpy vs notre LH, le tout par taille (m, n).
- Baselines : stratégies aléatoires/uniformes (naïve), meilleur réponse pure, BiCNN de la thèse, notre Partie I.
- Rapporter les résultats séparément pour : tailles vues, tailles non vues, familles de jeux (GAMUT vs aléatoire).
- Bonus à explorer : utiliser la prédiction du réseau comme point de départ de la méthode d'optimisation de la Partie I.

## Stack technique et entraînement local
- **Framework : PyTorch** (version avec CUDA). Le modèle, les losses et la boucle d'entraînement sont en PyTorch.
- **Matériel : entraînement en local** sur un laptop avec GPU NVIDIA RTX 4070 Laptop (environ 8 Go de VRAM).
  Pas de cloud, pas de Colab : tout doit tenir et tourner sur cette machine.
- Toujours choisir le device automatiquement (`cuda` si disponible, sinon `cpu`) et le journaliser au démarrage.
- Contraintes VRAM (8 Go) :
  - garder un modèle de taille modeste (d_model 64 à 128, 4 à 6 blocs, 4 à 8 têtes) et ajuster selon la mémoire ;
  - le coût de l'attention axiale croît comme m·n·(m+n) : adapter la taille de batch à la taille du jeu
    (batch plus petit pour les grands jeux) plutôt que d'avoir un batch fixe ;
  - utiliser l'attention PyTorch optimisée (`scaled_dot_product_attention`) ;
  - précision mixte (`bfloat16` via autocast, supportée par la 4070) pour gagner en vitesse et en mémoire ;
    calculer le regret et les gains finaux en float32 pour la précision ;
  - accumulation de gradient si on veut un grand batch effectif sans dépasser la VRAM.
- Pipeline de données :
  - le calcul des étiquettes (notre Lemke-Howson, sur CPU) est le goulot d'étranglement : **pré-calculer et mettre en cache**
    les jeux et leurs équilibres sur disque (fichiers `.npz` ou `.pt`), plutôt que de les regénérer à chaque epoch ;
  - générer les jeux et étiquettes en parallèle sur plusieurs processus CPU (multiprocessing) ;
  - DataLoader avec `pin_memory=True` ; attention aux `num_workers` sous Windows (tester avec peu de workers).
- Laptop : surveiller la température et la mémoire GPU (`nvidia-smi`), **sauvegarder des checkpoints régulièrement**
  (modèle, optimiseur, graine, itération) pour pouvoir reprendre après un arrêt, et journaliser les courbes
  (TensorBoard ou simple CSV).
- Optimiseur de départ : AdamW avec warmup puis décroissance du learning rate ; clipping du gradient.
- `torch.compile` est optionnel : ne l'activer que s'il est stable sur la machine, sinon s'en passer.
- Reproductibilité : fixer les graines (Python, NumPy, PyTorch), noter les versions des bibliothèques
  (`requirements.txt`) et la config GPU dans chaque rapport d'expérience.
- Comparaison des temps d'inférence (réseau contre nashpy contre notre LH) : mesurer sur la même machine,
  avec synchronisation CUDA (`torch.cuda.synchronize()`) et quelques itérations de chauffe avant de chronométrer.

## Structure de dépôt conseillée
- `data/` : jeux générés, jeux GAMUT importés, fichiers d'étiquettes (ne pas commiter les gros fichiers)
- `src/lemke_howson/` : notre implémentation (devoir maison), sans bibliothèque de résolution
- `src/datasets/` : génération, chargement GAMUT, augmentation, split
- `src/models/` : transformer axial, baselines
- `src/losses/` : regret, gains
- `src/eval/` : comparaison nashpy, métriques, figures
- `configs/` : hyperparamètres des expériences
- `reports/` : figures et tableaux pour le rapport
- `tests/` : tests unitaires

## Tests à toujours avoir
- Notre LH renvoie un équilibre avec regret ≈ 0 sur des jeux connus (2x2 classiques) et sur des jeux aléatoires.
- Notre LH et nashpy trouvent des équilibres valides sur les mêmes jeux (pas forcément le même équilibre).
- Le modèle est **équivariant** : permuter lignes/colonnes d'entrée permute la sortie de la même façon.
- Le modèle accepte n'importe quelle taille (m, n) sans modification, y compris très différentes (3x7, 25x25).
- Les sorties sont bien des distributions de probabilité (positives, somme 1).
- Aucune fuite de données entre train, val et test.

## Conventions de travail
- Langue du code et des commentaires : au choix de l'équipe, mais cohérente ; rapport en français.
- Fixer et journaliser les graines aléatoires ; sauvegarder la config de chaque expérience.
- Ne jamais modifier les jeux de test après coup pour améliorer les scores.
- Toute décision de conception (architecture, loss, données) doit pouvoir être justifiée par écrit :
  garder une courte note de justification au moment où on la prend.
- Ne pas copier l'architecture BiCNN de la thèse : s'en inspirer pour le protocole (loss sur les valeurs,
  génération à la volée, entraînement multi-tailles, évaluation vs naïf et vs solveur exact).

## À éviter
- Entraîner sur une seule taille puis tester sur la même.
- Utiliser une MSE sur les vecteurs de probabilités comme seule loss.
- BatchNorm ou toute couche dépendant de la taille du jeu.
- Encodage de position absolu.
- Évaluer sur des jeux triviaux (équilibre pur évident) sans le dire : séparer ces cas dans les résultats.