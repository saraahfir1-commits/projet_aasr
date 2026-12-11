"""Experiences complementaires.
Partie 1 : pollution des donnees d'entrainement (et si le 'normal' contient des attaques ?)
Partie 2 : validation croisee (stabilite des resultats) + sensibilite aux hyperparametres
Utilisation : python experiments.py [pollution|cv|hyper]   (sans argument : tout)
"""
import os
import sys
import numpy as np
import pandas as pd
from data import charger_echantillon, preparer, decouper, choisir_variables
from sklearn.preprocessing import StandardScaler
from models_a import entrainer_isolation_forest, entrainer_ocsvm
from models_b import entrainer_lof, entrainer_kmeans, entrainer_autoencodeur
from sklearn.model_selection import KFold
from evaluate import evaluer

DOSSIER = "resultats"

ENTRAINEURS = {
    "IsolationForest": entrainer_isolation_forest,
    "OneClassSVM": entrainer_ocsvm,
    "LOF": entrainer_lof,
    "KMeans": entrainer_kmeans,
    "Autoencodeur": entrainer_autoencodeur,
}


def polluer(X_train, X_test, y_test, etiquettes_test, taux, graine=42):
    """Injecte des attaques dans l'entrainement : elles representent `taux` du nouvel entrainement.
    Les lignes injectees sont RETIREES du test, sinon on testerait sur ce qu'on a appris."""
    if taux == 0:
        return X_train, X_test, y_test, etiquettes_test

    rng = np.random.RandomState(graine)
    indices_attaques = np.where(y_test == 1)[0]
    nb_a_injecter = int(round(taux * len(X_train) / (1 - taux)))
    choisis = rng.choice(indices_attaques, nb_a_injecter, replace=False)

    X_train_pol = np.vstack([X_train, X_test[choisis]])
    reste = np.ones(len(X_test), dtype=bool)
    reste[choisis] = False
    return X_train_pol, X_test[reste], y_test[reste], etiquettes_test[reste]


def experience_pollution(taux_liste=(0.0, 0.01, 0.05, 0.10)):
    data = charger_echantillon()
    X_train, X_val, X_test, y_test, etiquettes_test, _ = preparer(data)

    # Calculer combien d'attaques injecter pour chaque taux.
    tailles = [
        round(taux * len(X_train) / (1 - taux))
        for taux in taux_liste
    ]

    # Réserver les attaques qui pourront servir à polluer l'entraînement.
    indices_attaques = np.flatnonzero(y_test == 1)
    taille_reserve = max(tailles)

    if taille_reserve >= len(indices_attaques):
        raise ValueError(
            "Attaques insuffisantes pour constituer la réserve et le test. "
            "Réduis le taux maximal de pollution."
        )

    rng = np.random.RandomState(42)
    reserve = rng.choice(indices_attaques, taille_reserve, replace=False)

    # Retirer toute la réserve du test, une seule fois.
    garde = np.ones(len(X_test), dtype=bool)
    garde[reserve] = False
    Xte = X_test[garde]
    yte = y_test[garde]
    ete = etiquettes_test[garde]

    lignes = []
    for taux, taille in zip(taux_liste, tailles):
        Xtr = np.vstack([X_train, X_test[reserve[:taille]]])
        print(
            f"\n--- Pollution {taux:.0%} : {len(Xtr)} lignes d'entraînement, "
            f"{len(Xte)} de test"
        )

        for nom, entrainer in ENTRAINEURS.items():
            score, _ = entrainer(Xtr)
            r, _ = evaluer(nom, score, X_val, Xte, yte, ete)

            lignes.append({
                "pollution": taux,
                "modele": nom,
                "rappel": r["rappel"],
                "precision": r["precision"],
                "F1": r["F1"],
                "PR_AUC": r["PR_AUC"],
                "FPR": r["FPR"],
            })
            print(
                f"  {nom:16s} rappel={r['rappel']:.3f}  "
                f"F1={r['F1']:.3f}  PR_AUC={r['PR_AUC']:.3f}"
            )

    resultat = pd.DataFrame(lignes).round(3)
    os.makedirs(DOSSIER, exist_ok=True)
    resultat.to_csv(os.path.join(DOSSIER, "pollution.csv"), index=False)

    pd.set_option("display.width", 200)
    for metrique in ("rappel", "PR_AUC"):
        print(f"\n=== {metrique} selon le taux de pollution")
        print(resultat.pivot(index="modele", columns="pollution", values=metrique))

    return resultat
# ---------------------------------------------------------------- partie 2

def experience_validation_croisee(n_plis=5):
    """Validation croisee sur le trafic NORMAL (train + val regroupes).
    A chaque pli : on entraine sur 4/5 du normal, le seuil est choisi sur le 1/5 restant
    (normal jamais vu), et on teste sur le meme jeu de test (normal + attaques).
    On obtient une moyenne ET un ecart-type : les ecarts entre modeles sont-ils reels ?"""
    data = charger_echantillon()
    train, val, test = decouper(data)
    normal = pd.concat([train, val], ignore_index=True)
    y_test = (test["Label"] != "BENIGN").astype(int).to_numpy()
    etiquettes_test = test["Label"].to_numpy()

    decoupage = KFold(n_splits=n_plis, shuffle=True, random_state=42)
    lignes = []
    for pli, (idx_app, idx_seuil) in enumerate(decoupage.split(normal), start=1):
        print(f"\n--- Pli {pli}/{n_plis}")

        apprentissage = normal.iloc[idx_app]
        calibration = normal.iloc[idx_seuil]

        variables = choisir_variables(apprentissage)
        scaler = StandardScaler().fit(apprentissage[variables])

        X_app = scaler.transform(apprentissage[variables])
        X_seuil = scaler.transform(calibration[variables])
        X_test_pli = scaler.transform(test[variables])

        for nom, entrainer in ENTRAINEURS.items():
            score, _ = entrainer(X_app)
            r, _ = evaluer(
                nom, score, X_seuil, X_test_pli, y_test, etiquettes_test
            )
            lignes.append({"pli": pli, "modele": nom, "rappel": r["rappel"],
                           "precision": r["precision"], "F1": r["F1"],
                           "PR_AUC": r["PR_AUC"], "FPR": r["FPR"]})
            print(f"  {nom:16s} rappel={r['rappel']:.3f}  F1={r['F1']:.3f}  PR_AUC={r['PR_AUC']:.3f}")

    brut = pd.DataFrame(lignes)
    resume = brut.groupby("modele")[["rappel", "precision", "F1", "PR_AUC", "FPR"]].agg(["mean", "std"]).round(3)

    os.makedirs(DOSSIER, exist_ok=True)
    brut.round(3).to_csv(os.path.join(DOSSIER, "validation_croisee_detail.csv"), index=False)
    resume.to_csv(os.path.join(DOSSIER, "validation_croisee.csv"))
    pd.set_option("display.width", 200)
    print(f"\n=== Validation croisee ({n_plis} plis) : moyenne et ecart-type")
    print(resume)
    return resume


def experience_hyperparametres():
    """Sensibilite aux hyperparametres : on en fait varier UN a la fois, les autres restent par defaut.
    ATTENTION : les resultats sont mesures sur le test. C'est une etude de sensibilite pour
    comprendre le modele, PAS une selection : choisir le meilleur reglage sur le test serait de la triche."""
    data = charger_echantillon()
    X_train, X_val, X_test, y_test, etiquettes_test, _ = preparer(data)

    grilles = [
        ("IsolationForest", "n_arbres", entrainer_isolation_forest, "n_arbres", [50, 100, 200, 400]),
        ("OneClassSVM", "nu", entrainer_ocsvm, "nu", [0.01, 0.05, 0.10, 0.20]),
        ("OneClassSVM", "gamma", entrainer_ocsvm, "gamma", ["scale", 0.001, 0.01, 0.1]),
        ("LOF", "n_voisins", entrainer_lof, "n_voisins", [5, 20, 35, 50]),
        ("KMeans", "n_groupes", entrainer_kmeans, "n_groupes", [2, 4, 8, 16, 32]),
        ("Autoencodeur", "couches", entrainer_autoencodeur, "couches",
         [(16, 4, 16), (32, 8, 32), (64, 16, 64), (64, 32, 8, 32, 64)]),
    ]
    lignes = []
    for modele, nom_param, entrainer, argument, valeurs in grilles:
        print(f"\n--- {modele} : {nom_param}")
        for v in valeurs:
            score, duree = entrainer(X_train, **{argument: v})
            r, _ = evaluer(modele, score, X_val, X_test, y_test, etiquettes_test)
            lignes.append({"modele": modele, "parametre": nom_param, "valeur": str(v),
                           "rappel": r["rappel"], "F1": r["F1"], "PR_AUC": r["PR_AUC"],
                           "entrainement_s": duree, "ms_par_ligne": r["ms_par_ligne"]})
            print(f"  {nom_param}={str(v):18s} rappel={r['rappel']:.3f}  F1={r['F1']:.3f}  "
                  f"PR_AUC={r['PR_AUC']:.3f}  ({duree:.1f}s)")

    resultat = pd.DataFrame(lignes).round(3)
    os.makedirs(DOSSIER, exist_ok=True)
    resultat.to_csv(os.path.join(DOSSIER, "hyperparametres.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n=== Sensibilite aux hyperparametres")
    print(resultat.to_string(index=False))
    return resultat


if __name__ == "__main__":
    choix = sys.argv[1] if len(sys.argv) > 1 else "tout"
    if choix in ("pollution", "tout"):
        experience_pollution()
    if choix in ("cv", "tout"):
        experience_validation_croisee()
    if choix in ("hyper", "tout"):
        experience_hyperparametres()