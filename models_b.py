import time
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor


def _sous_echantillon(X_train, taille, graine):
    rng = np.random.RandomState(graine)
    indices = rng.choice(len(X_train), min(taille, len(X_train)), replace=False)
    return X_train[indices]


def entrainer_lof(X_train, n_voisins=35, taille_echantillon=20_000, graine=42):
    # LOF est lent et gourmand en memoire : sous-echantillon, comme One-Class SVM
    echantillon = _sous_echantillon(X_train, taille_echantillon, graine)

    debut = time.time()
    modele = LocalOutlierFactor(n_neighbors=n_voisins, novelty=True, n_jobs=-1)
    modele.fit(echantillon)
    duree = time.time() - debut

    def score(X):
        return -modele.score_samples(X)     # grand = anormal

    return score, duree


def entrainer_kmeans(X_train, n_groupes=8, graine=42):
    debut = time.time()
    modele = KMeans(n_clusters=n_groupes, n_init=10, random_state=graine).fit(X_train)
    duree = time.time() - debut

    def score(X):
        # distance au centre de groupe le plus proche : grand = loin de tout groupe normal
        return modele.transform(X).min(axis=1)

    return score, duree


def entrainer_autoencodeur(X_train, couches=(32, 8, 32), iterations=100, graine=42):
    debut = time.time()
    modele = MLPRegressor(hidden_layer_sizes=couches, max_iter=iterations,
                          early_stopping=True, random_state=graine)
    modele.fit(X_train, X_train)            # entree = sortie : le reseau apprend a recopier
    duree = time.time() - debut

    def score(X):
        # erreur de reconstruction moyenne : grand = mal reconstruit = anormal
        return ((X - modele.predict(X)) ** 2).mean(axis=1)

    return score, duree