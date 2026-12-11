# Détection d’anomalies dans le trafic réseau

Projet de TP de Master 1 ASR, thème 2. Cinq détecteurs sont comparés sur un échantillon de CIC-IDS2017 : Isolation Forest, One-Class SVM, Local Outlier Factor (LOF), K-means et un autoencodeur.

## Installation

Utiliser Python 3.12, ouvrir un terminal dans le dossier du projet puis créer un environnement virtuel.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Sous Linux ou macOS, activer l’environnement avec `source .venv/bin/activate`.

## Données

Placer `echantillon.csv` à côté de `main.py` pour reproduire l’expérience avec l’échantillon fourni dans l’archive. L’échantillon est ignoré par Git.

Pour reconstruire un échantillon, récupérer les CSV **MachineLearningCSV** de [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) et les placer dans `data/`. En l’absence d’`echantillon.csv`, le chargement lit les CSV sous ce dossier, nettoie les données et génère le fichier. Les jeux de données bruts restent locaux.

## Exécution

```text
python main.py
python analyse_donnees.py
python experiments.py cv
python experiments.py pollution
python experiments.py hyper
```

Exécuter `main.py` avant `analyse_donnees.py` pour que l’analyse réutilise le tableau de rappel par type d’attaque. Les tableaux et figures sont sauvegardés sous `resultats/`. La commande `python experiments.py` exécute les trois expériences. L’étude des hyperparamètres peut durer plusieurs minutes, notamment pour l’autoencodeur.

## Protocole et lecture des résultats

- Le trafic normal est réparti entre apprentissage, validation et test selon des proportions d’environ 60 %, 20 % et 20 %. Les attaques de l’échantillon sont réservées au test principal.
- La sélection de variables et la standardisation sont ajustées sur l’apprentissage. Le seuil est calibré sur la validation normale pour viser 5 % de faux positifs.
- La validation à cinq plis réajuste le prétraitement sur chaque ensemble d’apprentissage et utilise un test fixe. L’étude de pollution garde aussi son propre test fixe pour comparer les quatre taux.
- La colonne `PR_AUC` contient l’Average Precision (AP). Le temps d’inférence par ligne correspond au calcul des scores en lot.

## Organisation

| Fichier | Rôle |
|---|---|
| `main.py` | Entraînement et comparaison principale |
| `data.py` | Chargement, nettoyage et préparation |
| `models_a.py`, `models_b.py` | Implémentation des cinq détecteurs |
| `evaluate.py` | Calibration du seuil et évaluation |
| `visualisation.py` | Graphiques d’évaluation |
| `analyse_donnees.py` | Exploration, ACP et analyse par famille |
| `experiments.py` | Validation à cinq plis, pollution et hyperparamètres |
