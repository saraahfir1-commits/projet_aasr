"""Exploration des donnees (section 3 du rapport).
Produit des graphiques dans resultats/ et explore le lien entre
la distance au trafic normal et le rappel par famille d'attaque.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # pas de fenetre : on sauve seulement des images
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from data import charger_echantillon, preparer

DOSSIER = "resultats"
VARIABLES_HISTO = ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s",
                   "Fwd Packet Length Mean", "Flow IAT Mean", "Packet Length Mean"]
# attaques comparees au normal : 2 bien detectees, 3 quasi invisibles
ATTAQUES_COMPAREES = ["DoS Hulk", "DoS Slowhttptest", "PortScan", "FTP-Patator", "Bot"]


def sauver(nom):
    os.makedirs(DOSSIER, exist_ok=True)
    chemin = os.path.join(DOSSIER, nom)
    plt.tight_layout()
    plt.savefig(chemin, dpi=130)
    plt.close()
    print("Graphique sauvegarde :", chemin)


def repartition_classes(data):
    """Combien de lignes par type ? (jeu tres desequilibre -> d'ou l'approche non supervisee)"""
    comptes = data["Label"].value_counts()
    print("\n=== Repartition des classes dans l'echantillon")
    print(comptes.to_string())
    plt.figure(figsize=(9, 5))
    comptes.sort_values().plot.barh(color="#4c78a8")
    plt.xscale("log")
    plt.xlabel("Nombre de lignes (echelle logarithmique)")
    plt.title("Repartition des classes dans l'echantillon")
    sauver("classes.png")


def histogrammes(data):
    """Compare le trafic normal et quelques familles d'attaques."""
    variables = [v for v in VARIABLES_HISTO if v in data.columns]
    etiquettes = set(data["Label"])
    groupes = ["BENIGN"] + [a for a in ATTAQUES_COMPAREES if a in etiquettes]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for ax, var in zip(axes.ravel(), variables):
        valeurs_comparees = data.loc[data["Label"].isin(groupes), var].clip(lower=0)
        bins = np.histogram_bin_edges(np.log1p(valeurs_comparees), bins=40)

        for groupe in groupes:
            valeurs = data.loc[data["Label"] == groupe, var].clip(lower=0)
            ax.hist(
                np.log1p(valeurs),
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2 if groupe == "BENIGN" else 1.2,
                label=groupe,
            )

        ax.set_title(var)
        ax.set_xlabel("log(1 + valeur)")

    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Normal contre quelques attaques (histogrammes normalisés)")
    sauver("histogrammes.png")


def correlations(data):
    """Variables tres correlees = redondantes (justifie la selection a 0,95)."""
    colonnes = data.drop(columns="Label").select_dtypes("number")
    corr = colonnes.corr().abs()
    plt.figure(figsize=(9, 8))
    plt.imshow(corr, cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(label="|correlation|")
    plt.title(f"Correlations entre les {colonnes.shape[1]} variables")
    plt.xticks([]); plt.yticks([])
    sauver("correlations.png")
    haut = np.triu(corr.values, k=1)
    print(f"\nPaires de variables avec |correlation| > 0,95 : {(haut > 0.95).sum()}")


def distance_au_normal(data):
    """Pour chaque attaque : a quel point ses variables s'ecartent-elles du normal ?
    Pour chaque variable : |mediane attaque - mediane normal| / ecart interquartile du normal,
    puis moyenne sur les variables. Petit = l'attaque ressemble au normal."""
    colonnes = data.drop(columns="Label").select_dtypes("number").columns
    normal = data.loc[data["Label"] == "BENIGN", colonnes]
    mediane = normal.median()
    iqr = normal.quantile(0.75) - normal.quantile(0.25)
    utile = iqr > 0                                   # on ignore les variables sans dispersion

    lignes = []
    for attaque in sorted(set(data["Label"]) - {"BENIGN"}):
        med_a = data.loc[data["Label"] == attaque, colonnes].median()
        ecart = ((med_a - mediane).abs() / iqr)[utile]
        lignes.append({"attaque": attaque, "distance_au_normal": ecart.mean(),
                       "nb_lignes": int((data["Label"] == attaque).sum())})
    resultat = pd.DataFrame(lignes).set_index("attaque")

    chemin = os.path.join(DOSSIER, "rappel_par_attaque.csv")
    if os.path.exists(chemin):
        rappels = pd.read_csv(chemin, index_col=0)
        resultat["rappel_moyen_5_modeles"] = rappels.mean(axis=1)
        resultat = resultat.sort_values("distance_au_normal")
        rho = resultat["distance_au_normal"].corr(resultat["rappel_moyen_5_modeles"], method="spearman")
        print("\n=== Distance au normal et rappel moyen (tri : du plus proche au plus eloigne du normal)")
        print(resultat.round(2).to_string())
        print(f"\nCorrelation de Spearman distance <-> rappel : {rho:.2f}")
    else:
        print("\n(resultats/rappel_par_attaque.csv absent : lance d'abord main.py)")
        print(resultat.round(2).sort_values("distance_au_normal").to_string())

    os.makedirs(DOSSIER, exist_ok=True)
    resultat.round(3).to_csv(os.path.join(DOSSIER, "distance_au_normal.csv"))
    return resultat


def projection_pca(data):
    """Projection 2D (ACP) : fit sur le normal d'entrainement, on projette test normal + attaques."""
    X_train, X_val, X_test, y_test, etiquettes_test, _ = preparer(data)
    pca = PCA(n_components=2).fit(X_train)
    print(f"\nACP : variance expliquee par les 2 premieres composantes = "
          f"{pca.explained_variance_ratio_.sum():.1%}")
    rng = np.random.RandomState(42)
    groupes = ["BENIGN"] + [a for a in ATTAQUES_COMPAREES if a in set(etiquettes_test)]
    plt.figure(figsize=(9, 7))
    for groupe in groupes:
        idx = np.where(etiquettes_test == groupe)[0]
        idx = rng.choice(idx, min(1500, len(idx)), replace=False)
        P = pca.transform(X_test[idx])
        plt.scatter(P[:, 0], P[:, 1], s=6, alpha=0.4, label=groupe)
    plt.legend(markerscale=3)
    plt.xlabel("Composante 1"); plt.ylabel("Composante 2")
    plt.title("ACP : normal contre quelques attaques (jeu de test)")
    sauver("pca.png")


if __name__ == "__main__":
    data = charger_echantillon()
    repartition_classes(data)
    histogrammes(data)
    correlations(data)
    distance_au_normal(data)
    projection_pca(data)