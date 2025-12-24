# ML Atelier — Clustering de Clients de Cartes de Crédit

Ce projet présente un atelier de Machine Learning (apprentissage non supervisé) visant à segmenter des clients de cartes de crédit à partir du dataset `CC GENERAL.csv`. L’analyse est réalisée dans le notebook `main.ipynb` avec Python, Pandas, Scikit-learn et Matplotlib.

## Objectif du Projet

- Segmenter les clients selon leurs comportements d’utilisation (clustering).
- Comparer plusieurs algorithmes de clustering et évaluer la qualité des partitions.
- Mettre en évidence les groupes naturels et les comportements atypiques (outliers).

## Jeu de Données

- Fichier: `CC GENERAL.csv` (17 variables financières/comportementales).
- Prétraitement:
  - Suppression de `CUST_ID` (non pertinent pour la distance).
  - Imputation des valeurs manquantes (`fillna`).
  - Standardisation et normalisation (`StandardScaler`, `normalize`) pour aligner les échelles.

## Méthodologie

1. Préparation des données: nettoyage, standardisation/normalisation.
2. Réduction de dimensionnalité:
   - PCA (projection linéaire rapide).
   - t-SNE (projection non linéaire, meilleure séparation locale).
3. Détermination du nombre de clusters:
   - Méthode du coude (Elbow) sur l’inertie pour $K \in [1,10]$ → point d’inflexion autour de $K=3$ (ou 4).
4. Clustering — algorithmes comparés:
   - K-Means
   - Fuzzy C-Means
   - DBSCAN
   - Clustering hiérarchique (agglomératif)
   - Gaussian Mixture (EM)
   - SOM (Self-Organizing Maps)
5. Évaluation:
   - Score de Silhouette pour comparer objectivement la qualité des clusters.

## Résultats & Insights

- t-SNE sépare mieux les groupes naturels que la PCA pour la visualisation.
- Le coude suggère $K \approx 3$–4; poursuite de l’analyse avec $K=3$.
- K-Means: bon compromis rapidité/efficacité sur données normalisées.
- DBSCAN: efficace pour isoler le bruit et détecter des comportements atypiques (utile en banque/fraude).
- La réduction de dimension (notamment t-SNE) est clé pour l’interprétation visuelle.

## Reproduire l’Analyse

### Prérequis

- Python 3.x
- Jupyter Lab ou Jupyter Notebook

### Installation rapide

```bash
# (Optionnel) environnement virtuel
python3 -m venv .venv
source .venv/bin/activate

# Outils et bibliothèques
pip install --upgrade pip
pip install jupyterlab pandas numpy scikit-learn matplotlib seaborn
```

### Lancer le notebook

```bash
jupyter lab  # ou: jupyter notebook
```

Ouvrez `main.ipynb` et exécutez les cellules. Assurez-vous que `CC GENERAL.csv` est à la racine du projet ou adaptez le chemin.

## Structure du Projet

- `main.ipynb`: notebook Jupyter principal (exploration, PCA/t-SNE, clustering, évaluation).
- `CC GENERAL.csv`: dataset tabulaire.
- `.gitignore`: ignore caches, environnements, artefacts locaux.
- `README.md`: présentation du projet et guide rapide.
