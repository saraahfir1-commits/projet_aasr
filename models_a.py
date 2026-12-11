import time
from sklearn.ensemble import IsolationForest
import numpy as np
from sklearn.svm import OneClassSVM


def entrainer_isolation_forest(X_train, n_arbres=200, graine=42):
    debut = time.time()
    modele = IsolationForest(n_estimators=n_arbres, random_state=graine, n_jobs=-1)
    modele.fit(X_train)
    duree = time.time() - debut

    def score(X):
        return -modele.score_samples(X)     # grand = anormal

    return score, duree


def entrainer_ocsvm(X_train, nu=0.05, gamma="scale", taille_echantillon=20_000, graine=42):
    # One-Class SVM est lent : on l'entraine sur un sous-echantillon
    rng = np.random.RandomState(graine)
    indices = rng.choice(len(X_train), min(taille_echantillon, len(X_train)), replace=False)
    echantillon = X_train[indices]

    debut = time.time()
    modele = OneClassSVM(nu=nu, gamma=gamma).fit(echantillon)
    duree = time.time() - debut

    def score(X):
        return -modele.score_samples(X)     # grand = anormal

    return score, duree

if __name__ == "__main__":
    from data import charger_echantillon, preparer

    data = charger_echantillon()
    X_train, X_val, X_test, y_test, etiquettes_test, variables = preparer(data)

    score, duree = entrainer_isolation_forest(X_train)
    print(f"\nIsolation Forest entraine en {duree:.1f} s")

    s_val = score(X_val)
    s_test = score(X_test)

    print("\nScore moyen, normal (validation) :", round(float(s_val.mean()), 3))
    print("Score moyen, normal (test)       :", round(float(s_test[y_test == 0].mean()), 3))
    print("Score moyen, attaques (test)     :", round(float(s_test[y_test == 1].mean()), 3))

    print("\nScore moyen par type de trafic (test) :")
    for etiquette in sorted(set(etiquettes_test)):
        moyenne = s_test[etiquettes_test == etiquette].mean()
        print(f"  {etiquette:28s} {moyenne:.3f}")