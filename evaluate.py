import time
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)


def choisir_seuil(score_val, fpr_cible=0.05):
    # 95 % du normal de validation est en dessous du seuil
    return np.quantile(score_val, 1 - fpr_cible)


def evaluer(nom, score, X_val, X_test, y_test, etiquettes_test, fpr_cible=0.05):
    seuil = choisir_seuil(score(X_val), fpr_cible)

    debut = time.time()
    s_test = score(X_test)
    ms_par_ligne = (time.time() - debut) / len(X_test) * 1000

    prediction = (s_test > seuil).astype(int)          # 1 = alerte
    tn, fp, fn, tp = confusion_matrix(y_test, prediction).ravel()

    resultats = {
        "modele": nom,
        "seuil": seuil,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision_score(y_test, prediction, zero_division=0),
        "rappel": recall_score(y_test, prediction),
        "F1": f1_score(y_test, prediction),
        "FPR": fp / (fp + tn),
        "ROC_AUC": roc_auc_score(y_test, s_test),
        "PR_AUC": average_precision_score(y_test, s_test),
        "ms_par_ligne": ms_par_ligne,
    }

    rappel_par_attaque = {
        e: float(prediction[etiquettes_test == e].mean())
        for e in sorted(set(etiquettes_test)) if e != "BENIGN"
    }
    return resultats, rappel_par_attaque


def etude_seuil(nom, score, X_val, X_test, y_test, etiquettes_test,
                fprs=(0.01, 0.05, 0.10, 0.20)):
    lignes = []
    for fpr in fprs:
        r, _ = evaluer(nom, score, X_val, X_test, y_test, etiquettes_test, fpr_cible=fpr)
        lignes.append({"modele": nom, "FPR_vise": fpr, "FPR_obtenu": r["FPR"],
                       "rappel": r["rappel"], "precision": r["precision"], "F1": r["F1"]})
    return lignes

if __name__ == "__main__":
    import pandas as pd
    from data import charger_echantillon, preparer
    from models_a import entrainer_isolation_forest, entrainer_ocsvm

    data = charger_echantillon()
    X_train, X_val, X_test, y_test, etiquettes_test, variables = preparer(data)

    entraineurs = {
        "IsolationForest": entrainer_isolation_forest,
        "OneClassSVM": entrainer_ocsvm,
    }
    tableau, rappels, scores = [], {}, {}
    for nom, entrainer in entraineurs.items():
        print("Entrainement :", nom)
        score, duree = entrainer(X_train)
        scores[nom] = score
        resultats, rappel = evaluer(nom, score, X_val, X_test, y_test, etiquettes_test)
        resultats["entrainement_s"] = duree
        tableau.append(resultats)
        rappels[nom] = rappel

    pd.set_option("display.width", 200)
    print("\n=== Comparaison")
    print(pd.DataFrame(tableau).drop(columns=["TP", "FP", "FN", "TN"]).round(3).to_string(index=False))
    print("\n=== Rappel par type d'attaque")
    print(pd.DataFrame(rappels).round(2))

    lignes = []
    for nom, score in scores.items():
        lignes += etude_seuil(nom, score, X_val, X_test, y_test, etiquettes_test)
    print("\n=== Etude du seuil")
    print(pd.DataFrame(lignes).round(3).to_string(index=False))