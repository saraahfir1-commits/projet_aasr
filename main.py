import os
import pandas as pd

from data import charger_echantillon, preparer
from models_a import entrainer_isolation_forest, entrainer_ocsvm
from models_b import entrainer_lof, entrainer_kmeans, entrainer_autoencodeur
from evaluate import evaluer, etude_seuil, choisir_seuil
import visualisation as viz

DOSSIER = "resultats"

ENTRAINEURS = {
    "IsolationForest": entrainer_isolation_forest,
    "OneClassSVM": entrainer_ocsvm,
    "LOF": entrainer_lof,
    "KMeans": entrainer_kmeans,
    "Autoencodeur": entrainer_autoencodeur,
}


def avec_cache(score):
    # Evite de recalculer les scores quand on les redemande sur les memes donnees
    memoire = {}

    def score_cache(X):
        cle = id(X)
        if cle not in memoire:
            memoire[cle] = score(X)
        return memoire[cle]

    return score_cache


def main():
    data = charger_echantillon()
    X_train, X_val, X_test, y_test, etiquettes_test, variables = preparer(data)

    tableau, rappels, lignes, scores_test = [], {}, [], {}
    for nom, entrainer in ENTRAINEURS.items():
        print(f"\n=== {nom}")
        score, duree = entrainer(X_train)
        score = avec_cache(score)

        # evaluer() est le premier a calculer les scores : son temps d'inference est reel
        resultats, rappel = evaluer(nom, score, X_val, X_test, y_test, etiquettes_test)
        resultats["entrainement_s"] = duree
        tableau.append(resultats)
        rappels[nom] = rappel

        scores_test[nom] = score(X_test)
        lignes += etude_seuil(nom, score, X_val, X_test, y_test, etiquettes_test)
        viz.distribution_scores(nom, scores_test[nom], y_test, choisir_seuil(score(X_val)))

    pd.set_option("display.width", 220)
    comparaison = pd.DataFrame(tableau).drop(columns=["TP", "FP", "FN", "TN"]).round(3)
    print("\n=== Comparaison des 5 modeles (seuil : 5 % de faux positifs vises)")
    print(comparaison.to_string(index=False))
    print("\n=== Rappel par type d'attaque")
    print(pd.DataFrame(rappels).round(2))
    print("\n=== Etude du seuil")
    print(pd.DataFrame(lignes).round(3).to_string(index=False))

    viz.courbes_pr(scores_test, y_test)
    viz.rappel_par_attaque(rappels)
    viz.effet_seuil(lignes)

    os.makedirs(DOSSIER, exist_ok=True)
    comparaison.to_csv(os.path.join(DOSSIER, "comparaison_modeles.csv"), index=False)
    pd.DataFrame(rappels).round(3).to_csv(os.path.join(DOSSIER, "rappel_par_attaque.csv"))
    pd.DataFrame(lignes).round(3).to_csv(os.path.join(DOSSIER, "etude_seuil.csv"), index=False)
    print("\nResultats sauvegardes dans le dossier", DOSSIER)


if __name__ == "__main__":
    main()