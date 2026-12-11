import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # sauvegarde sans ouvrir de fenetre
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

DOSSIER = "resultats"


def _sauver(nom_fichier):
    os.makedirs(DOSSIER, exist_ok=True)
    chemin = os.path.join(DOSSIER, nom_fichier)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()
    print("Graphique sauvegarde :", chemin)


def courbes_pr(scores_test, y_test):
    plt.figure(figsize=(7, 5))
    for nom, s in scores_test.items():
        precision, rappel, _ = precision_recall_curve(y_test, s)
        plt.plot(rappel, precision, label=nom)
    plt.axhline(y_test.mean(), linestyle="--", color="gray", label="hasard")
    plt.xlabel("Rappel")
    plt.ylabel("Précision")
    plt.title("Courbes précision-rappel")
    plt.legend()
    _sauver("pr_curves.png")


def rappel_par_attaque(rappels):
    tableau = pd.DataFrame(rappels)
    tableau.plot(kind="barh", figsize=(8, 7))
    plt.xlabel("Rappel (part des attaques détectées)")
    plt.title("Rappel par type d'attaque")
    plt.xlim(0, 1)
    plt.gca().invert_yaxis()
    _sauver("rappel_par_attaque.png")


def effet_seuil(lignes):
    tableau = pd.DataFrame(lignes)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for nom, groupe in tableau.groupby("modele"):
        axes[0].plot(groupe["FPR_obtenu"], groupe["rappel"], marker="o", label=nom)
        axes[1].plot(groupe["FPR_obtenu"], groupe["precision"], marker="o", label=nom)
    axes[0].set_title("Rappel selon le taux de fausses alertes")
    axes[1].set_title("Précision selon le taux de fausses alertes")
    axes[0].set_ylabel("Rappel")
    axes[1].set_ylabel("Précision")
    for ax in axes:
        ax.set_xlabel("Taux de faux positifs (FPR)")
        ax.set_ylim(0, 1.02)
        ax.legend()
    _sauver("effet_seuil.png")


def distribution_scores(nom, s_test, y_test, seuil):
    plt.figure(figsize=(7, 4))
    bornes = np.quantile(s_test, [0.001, 0.999])
    bins = np.linspace(bornes[0], bornes[1], 60)
    plt.hist(s_test[y_test == 0], bins=bins, alpha=0.6, density=True, label="Normal")
    plt.hist(s_test[y_test == 1], bins=bins, alpha=0.6, density=True, label="Attaque")
    plt.axvline(
        seuil, color="red", linestyle="--",
        label="Seuil (FPR cible de 5 % sur la validation)",
    )
    plt.xlabel("Score d'anomalie")
    plt.ylabel("Densité")
    plt.title(f"Distribution des scores : {nom}")
    plt.legend()
    _sauver(f"distribution_{nom}.png")


