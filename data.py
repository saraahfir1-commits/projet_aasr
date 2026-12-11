import glob
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def lire_un_fichier(chemin):
    df = pd.read_csv(chemin, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def nettoyer(df):
    avant = len(df)

    # 1. Colonne en double
    if "Fwd Header Length.1" in df.columns:
        identiques = df["Fwd Header Length"].equals(df["Fwd Header Length.1"])
        print("Fwd Header Length.1 identique a Fwd Header Length :", identiques)
        if identiques:
            df = df.drop(columns="Fwd Header Length.1")

    # 2. Valeurs infinies -> manquantes, puis suppression des lignes concernees
    df = df.replace([np.inf, -np.inf], np.nan)
    lignes_nan = int(df.isna().any(axis=1).sum())
    df = df.dropna()

    # 3. Doublons
    doublons = int(df.duplicated().sum())
    df = df.drop_duplicates()

    print(f"Lignes avant : {avant}")
    print(f"Lignes retirees (manquantes ou infinies) : {lignes_nan}")
    print(f"Doublons retires : {doublons}")
    print(f"Lignes apres : {len(df)}")
    return df


def corriger_etiquettes(df):
    # Remplace chaque suite de caracteres non ASCII par un tiret
    df["Label"] = df["Label"].str.replace(r"[^\x20-\x7E]+", "-", regex=True).str.strip()
    return df


def echantillonner(df, max_benign, max_attaque, graine=42):
    morceaux = []
    for etiquette, groupe in df.groupby("Label"):
        limite = max_benign if etiquette == "BENIGN" else max_attaque
        morceaux.append(groupe.sample(min(len(groupe), limite), random_state=graine))
    return pd.concat(morceaux)


def charger_tout(max_benign_par_fichier=15_000, max_par_attaque=5_000):
    morceaux = []
    for chemin in sorted(glob.glob("data/**/*.csv", recursive=True)):
        nom = chemin.split("\\")[-1]
        print("\n=== Lecture de", nom)
        df = lire_un_fichier(chemin)
        df = corriger_etiquettes(df)
        df = nettoyer(df)
        df = echantillonner(df, max_benign_par_fichier, max_par_attaque)
        print(f"-> {len(df)} lignes gardees")
        morceaux.append(df)

    if not morceaux:
        raise FileNotFoundError(
            "Aucun CSV source trouvé dans data/. "
            "Ajoute les CSV de CIC-IDS2017 ou fournis echantillon.csv."
        )

    data = pd.concat(morceaux, ignore_index=True)
    data = data.drop_duplicates()  # doublons entre fichiers
    return data


def charger_echantillon(fichier="echantillon.csv"):
    # Si l'echantillon existe deja, on le relit (rapide). Sinon on le fabrique.
    if os.path.exists(fichier):
        print("Echantillon relu depuis", fichier)
        return pd.read_csv(fichier)
    data = charger_tout()
    data.to_csv(fichier, index=False)
    return data


def decouper(data, graine=42):
    normal = data[data["Label"] == "BENIGN"]
    attaques = data[data["Label"] != "BENIGN"]

    train, reste = train_test_split(normal, test_size=0.4, random_state=graine)
    val, test_normal = train_test_split(reste, test_size=0.5, random_state=graine)

    test = pd.concat([test_normal, attaques], ignore_index=True)
    return train, val, test


def choisir_variables(train, seuil_corr=0.95):
    X = train.drop(columns="Label")

    # 1. Variables constantes
    constantes = [c for c in X.columns if X[c].std() == 0]
    X = X.drop(columns=constantes)

    # 2. Variables tres correlees (on regarde chaque paire une seule fois)
    corr = X.corr().abs()
    haut = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    redondantes = [c for c in haut.columns if (haut[c] > seuil_corr).any()]
    X = X.drop(columns=redondantes)

    print(f"Variables constantes retirees : {len(constantes)}")
    print(constantes)
    print(f"Variables tres correlees retirees : {len(redondantes)}")
    print(redondantes)
    return list(X.columns)


def preparer(data, seuil_corr=0.95):
    train, val, test = decouper(data)
    variables = choisir_variables(train, seuil_corr)

    scaler = StandardScaler().fit(train[variables])      # appris sur le TRAIN seulement
    X_train = scaler.transform(train[variables])
    X_val = scaler.transform(val[variables])
    X_test = scaler.transform(test[variables])

    y_test = (test["Label"] != "BENIGN").astype(int).to_numpy()   # 0 = normal, 1 = attaque
    etiquettes_test = test["Label"].to_numpy()
    return X_train, X_val, X_test, y_test, etiquettes_test, variables


if __name__ == "__main__":
    data = charger_echantillon()
    X_train, X_val, X_test, y_test, etiquettes_test, variables = preparer(data)

    print("\n=== Matrices finales")
    print("X_train :", X_train.shape, "| X_val :", X_val.shape, "| X_test :", X_test.shape)
    print("Part d'attaques dans le test :", round(float(y_test.mean()), 3))
    print("Valeurs manquantes :",
          int(np.isnan(X_train).sum() + np.isnan(X_val).sum() + np.isnan(X_test).sum()))
    print("Train : |moyenne| max =", round(float(np.abs(X_train.mean(axis=0)).max()), 3),
          "| ecart-type min =", round(float(X_train.std(axis=0).min()), 3),
          "| max =", round(float(X_train.std(axis=0).max()), 3))
    print("Validation : |moyenne| max =", round(float(np.abs(X_val.mean(axis=0)).max()), 3))
    print("Test : valeur maximale =", round(float(X_test.max()), 1))