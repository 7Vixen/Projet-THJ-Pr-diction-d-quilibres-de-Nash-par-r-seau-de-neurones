"""Projet TP Partie II : prédiction d'équilibres de Nash par réseau de neurones.

Package racine. Modules :
    lemke_howson : notre solveur (devoir maison), sans bibliothèque de résolution.
    datasets     : génération / chargement / cache / batching par taille.
    models       : transformer à attention axiale + baselines.
    losses       : perte regret + gains (+ entropie optionnelle).
    training     : boucle d'entraînement, AMP, checkpoints.
    eval         : métriques, comparaison nashpy, rapport.
"""

__version__ = "0.1.0"
