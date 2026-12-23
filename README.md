# ⚽ Football Match Prediction — Étude d'efficience de marché

[![CI](https://github.com/AlbanHtn/football-match-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/AlbanHtn/football-match-prediction/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-49%20passing-brightgreen.svg)](#lancer-les-tests)

**Les données sportives pré-match (classement Elo, forme récente, statistiques de match) permettent-elles de prédire les résultats de football aussi bien que les cotes des bookmakers — sans utiliser ces cotes ?**

Pipeline end-to-end sur **32 145 matchs des 5 grands championnats européens (2006–2025)**, dont 26 785 de test : réconciliation des données, feature engineering temporel, et protocole d'évaluation strict anti-fuite (`TimeSeriesSplit`, 5 folds) comparant Régression Logistique, Random Forest et XGBoost à la baseline du marché.

> **Résultat clé :** sans les cotes, la régression logistique et la forêt aléatoire trouvent **52,5%** des résultats, contre **53,6%** pour le favori des bookmakers et **45,0%** en annonçant toujours la victoire à domicile. Elles font donc 86% du chemin entre ce plancher et le marché, XGBoost 79%. Aucun des trois modèles ne trouve de paris rentables : la simulation perd 5,8% à 7,1% des mises. C'est compatible avec un marché efficient, sans le prouver.

---

## Résultats clés

| Modèle | Accuracy — avec cotes | Accuracy — aveugle (sans cotes) |
|-------|----------------------|------------------------------|
| Toujours la victoire à domicile | — | 45,04% |
| Baseline marché *(parier sur le favori)* | — | **53,63%** |
| Régression Logistique | 53,39% | 52,45% |
| Random Forest | 53,41% | 52,47% |
| XGBoost | 52,54% | 51,86% |

*Moyenne sur 5 folds chronologiques `TimeSeriesSplit` (tests de janvier 2010 à février 2025). Les modèles "aveugles" utilisent uniquement des variables sportives (Elo, forme, statistiques de match) — aucune cote de bookmaker.*

**Diagnostics — XGBoost aveugle** (le moins précis des trois, mais celui dont la calibration et les paris sont illustrés plus bas) **:**

| Métrique | Valeur | Interprétation |
|--------|-------|-----------------|
| Accuracy | 51,86% | 1,8 point sous le favori des bookmakers, 6,8 points au-dessus de « toujours domicile » |
| Log Loss | 0,993 | Régression logistique : 0,984. Forêt aléatoire : 0,987 |
| Brier Score (Domicile) | 0,218 | — |
| Expected Calibration Error (ECE) | 1,7% | Écart moyen sur 10 tranches, pour la victoire à domicile seulement. Le modèle est trop sûr de lui aux extrêmes |
| ROI à seuil de value 0% | **−5,79%** | Pas de pari rentable. La marge moyenne des cotes est de 5,1%, et miser sur chaque favori perd 3,0% |

**Lire le ROI négatif :** un modèle qui battrait durablement le marché avec des données publiques serait suspect. Ici, il perd plus que la stratégie qui mise sur chaque favori, et plus il croit trouver une bonne affaire, plus il perd (−8,7% au seuil de 20%) : quand il s'écarte des cotes, ce sont en général les cotes qui ont raison. Cela ne démontre pas l'efficience du marché, car un meilleur modèle pourrait exister. C'est une validation de méthode, pas une stratégie de paris.

---

## Visualisations

<table>
<tr>
<td width="50%">

**Calibration (ECE = 1,7%)**
<img src="reports/figures/calibration_curve.png" alt="Courbe de calibration XGBoost">

</td>
<td width="50%">

**Matrice de confusion (aveugle)**
<img src="reports/figures/confusion_matrix.png" alt="Matrice de confusion XGBoost">

</td>
</tr>
<tr>
<td width="50%">

**Explicabilité SHAP (top variables)**
<img src="reports/figures/shap_summary.png" alt="SHAP summary plot">

</td>
<td width="50%">

**ROI par seuil de value**
<img src="reports/figures/roi_by_threshold.png" alt="ROI par seuil de value">

</td>
</tr>
</table>

*Au centre, les probabilités annoncées suivent les fréquences observées ; aux extrêmes, le modèle exagère. Il ne reconnaît que 6% des nuls (1% pour les deux autres modèles), s'appuie surtout sur l'écart de classement Elo, et son ROI baisse quand on ne garde que les paris qu'il juge les meilleurs.*

---

## Contexte métier

Les marchés de paris agrègent des flux d'information considérables — actualité des équipes, sentiment du public, positionnement des parieurs avertis — en un seul chiffre : la cote. Tester si un modèle piloté par la donnée peut approcher ou battre ce chiffre est un test direct d'efficience de marché, et un contrôle de cohérence standard que toute équipe quantitative de paris sportifs doit faire passer à ses modèles *avant* de leur confier du capital.

**Pourquoi ce test est difficile et honnête :**
- Le football est un sport à faible score et forte variance — une seule phase arrêtée change le résultat
- Les matchs nuls sont structurellement difficiles à prédire (~26% des matchs, faible corrélation avec le signal pré-match) : XGBoost n'en retrouve que 6%
- Les cotes des bookmakers encodent déjà quasiment toute l'information publique ; les battre durablement impliquerait soit du surapprentissage, soit une fuite de données, soit un edge réel (rare)
- Toute variable de forme récente ou de classement Elo calculée sans précaution introduit un biais d'anticipation (look-ahead bias) et produit une accuracy artificiellement gonflée — l'inverse de ce qui a été obtenu ici

---

## Méthodologie

### Protocole anti-fuite — Trois mécanismes indépendants

1. **Classement Elo** — fusionné via `pd.merge_asof(direction='backward')` : seul le dernier classement connu le jour du match est utilisé, jamais un classement postérieur.
2. **Forme récente / statistiques de match** — toutes les fenêtres glissantes (`k=5`) utilisent `.shift(1)` : le résultat du match courant ne fuite jamais dans ses propres variables. Les points pris sur 3 et 5 matchs sont fournis par le jeu de données ; recalculés sur 3 matchs, ils excluent bien le match courant.
3. **Validation croisée** — `TimeSeriesSplit(n_splits=5)` : les folds d'entraînement précèdent toujours chronologiquement leur fold de validation. Pas de mélange, pas de k-fold aléatoire.

### Deux variantes de modèle par algorithme

- **V1 — avec cotes** : inclut les probabilités implicites des bookmakers comme variables. Utilisé comme benchmark de borne supérieure — suit le marché de très près par construction.
- **V2 — aveugle** : variables purement sportives (Elo, forme, statistiques de match). C'est le modèle dont les résultats sont rapportés ci-dessus — il répond à la vraie question : *les données sportives publiques seules portent-elles un signal prédictif ?*

### Réconciliation des données

Les noms de clubs entre la source des résultats de matchs et la source des classements Elo ne correspondent pas exactement (accents, abréviations, traductions). Une passe de **fuzzy matching** (`rapidfuzz`) contre une table de correspondance curée (`club_mapping_clean.csv`) a porté la complétude des variables Elo de **59,5% à 90,6%** sur l'ensemble des 30 championnats fusionnés. Sur les cinq grands, il ne manque que 2 matchs sur 43 149.

---

## Architecture

```
src/football_prediction/          # Package Python installable (src layout, PEP 517)
│
├── config/
│   └── settings.py               # Dataclasses DataPaths + ModelConfig — aucun chemin en dur
│
├── data/
│   ├── ingestion.py               # Chargement CSV avec validation de schéma & parsing typé
│   ├── cleaning.py                # Filtre Big5, filtre année, filtre de complétude
│   └── merging.py                 # Jointure Elo via merge_asof(direction='backward')
│
├── features/
│   ├── elo_features.py            # EloDiff, EloTotal, EloAdvantage
│   ├── form_features.py           # Statistiques glissantes (5 matchs) + momentum de forme
│   └── odds_features.py           # Probabilités implicites, marge bookmaker
│
├── models/
│   ├── base.py                    # BaseMatchPredictor abstrait — fit / predict / save / load
│   ├── logistic_regression.py     # LR multinomiale dans un Pipeline StandardScaler
│   ├── random_forest.py           # RandomForest (n=200, max_depth=8, min_leaf=20)
│   └── xgboost_model.py           # XGBoost avec mapping labels H/D/A ↔ 0/1/2
│
├── evaluation/
│   ├── metrics.py                 # Accuracy, F1-macro, log loss, simulation ROI
│   └── baseline.py                # Baseline marché : argmax(probabilités implicites)
│
└── pipeline.py                    # Point d'entrée CLI : chargement → nettoyage → features → entraînement → évaluation
```

---

## Pipeline de données

```
  Matches.csv                 EloRatings.csv
  228 377 lignes               242 591 snapshots
  Football-Data.co.uk         ClubElo.com
        │                           │
        └─────────────┬─────────────┘
                       │
    Réconciliation des clubs par fuzzy matching (rapidfuzz)
    merge_asof(direction='backward') — pas d'anticipation
    Complétude des variables Elo : 59,5% → 90,6% (30 championnats)
                       │
        ┌──────────────▼──────────────┐
        │      Feature Engineering    │
        │  · EloDiff / EloTotal       │
        │  · Forme glissante, k=5 (lag-1)│  ← lag-1 : match courant exclu
        │  · Probabilités implicites   │  ← variables issues des cotes (V1 uniquement)
        └──────────────┬──────────────┘
                       │
        Filtre : Big 5 championnats, 2006–2025
        et matchs aux variables complètes → 32 145 matchs
                       │
        TimeSeriesSplit (5 folds, chronologique)
                       │
        ┌──────────────▼──────────────┐
        │   Classification 3 classes  │
        │   H (Domicile) / D / A (Ext.)│
        │  V1 (avec cotes) vs V2 (aveugle)│
        └──────────────────────────────┘
```

---

## Jeu de données

| Source | Fichier | Taille | Contenu |
|--------|------|------|---------|
| [Football-Data.co.uk](https://www.football-data.co.uk) | `Matches.csv` | 228 377 lignes | Résultats & statistiques de matchs, plusieurs championnats européens |
| [ClubElo.com](http://clubelo.com) | `EloRatings.csv` | 242 591 snapshots | Classement Elo bimensuel par club |

**Jeu de données de modélisation** : 34 454 matchs des cinq grands championnats depuis 2006 (Premier League · Ligue 1 · Bundesliga · Serie A · La Liga), dont **32 145** ont des cotes et des moyennes sur 5 matchs complètes.

Le rapport académique cite deux chiffres à lire autrement : 52 580 matchs est la taille d'un fichier intermédiaire de 11 divisions, que les modèles n'utilisent pas ; 96,7% est le rapport entre l'accuracy de XGBoost et celle du marché, sans tenir compte des 45,0% obtenus sans modèle.

Les deux fichiers viennent du jeu de données *Club Football Match Data (2000 - 2025)*, qui assemble ces deux sources (description d'origine : [README_DB_Elo_Match.md](README_DB_Elo_Match.md)). Ils sont versionnés dans ce dépôt, avec les fichiers intermédiaires : environ 190 Mo.

---

## Stack technique

| Catégorie | Outils |
|----------|-------|
| **ML Core** | scikit-learn, XGBoost, SHAP |
| **Données** | pandas, numpy, scipy, rapidfuzz |
| **Packaging** | pyproject.toml (PEP 517), src layout, setuptools |
| **Qualité** | pytest (49 tests), ruff, mypy, CI GitHub Actions |
| **Profiling** | ydata-profiling |
| **Sérialisation** | joblib |

---

## Structure du repository

```
.
├── src/football_prediction/    # Package Python principal (voir Architecture)
├── tests/                      # 49 tests unitaires
│   ├── test_data/               # Ingestion, nettoyage, fusion
│   ├── test_features/           # Variables Elo, variables cotes
│   └── test_models/             # Aller-retour modèle + métriques d'évaluation
├── Programmes/                  # Notebooks Jupyter (préparation données, EDA, modélisation)
│   ├── P5A_Prepa_donnees_V2.ipynb      # Pipeline ETL, réconciliation fuzzy-match, fusion Elo
│   ├── P5A_EDA_V2.ipynb                # EDA univariée
│   ├── P5A_EDA_comparative.ipynb       # Comparaison des versions du jeu de données
│   ├── P5A_EDA_YDataprofiling.ipynb    # Profiling HTML automatisé
│   ├── Modélisation_RF_V2.ipynb        # Random Forest — V1/V2 + SHAP
│   ├── Modélisation_RL_V2.ipynb        # Régression Logistique — V1/V2 + SHAP
│   └── Modélisation_XGB.ipynb          # XGBoost — V1/V2, calibration, simulation ROI
├── Donnees/                     # Données brutes et tables de référence (clubs, divisions)
├── Datasets_FV_zip/             # Fichiers intermédiaires, compressés
├── reports/                     # Rapport de projet académique (PDF) + figures/ (visualisations du README)
├── .github/workflows/ci.yml    # CI : pytest + ruff + mypy sur Python 3.11 & 3.12
├── pyproject.toml               # Métadonnées du projet + dépendances
└── requirements.txt              # Dépendances d'exécution
```

---

## Installation

```bash
git clone https://github.com/AlbanHtn/football-match-prediction.git
cd football-match-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

**Données** — `Matches.csv` et `EloRatings.csv` sont déjà dans `Donnees/`. Pour relancer les notebooks de modélisation, décompresser `Datasets_FV_zip/Matches_with_Elo.zip` dans `Donnees/`.

Le notebook de préparation, `Programmes/P5A_Prepa_donnees_V2.ipynb`, contient des chemins absolus à adapter.

---

## Utilisation

### Pipeline CLI

```bash
python -m football_prediction.pipeline --model xgb --min-year 2006
```

Cette commande entraîne la variante **avec cotes**, sur moins de variables que les notebooks, et la teste sur les 20% de matchs les plus récents (53,6%). Les tableaux ci-dessus viennent des notebooks, pas de cette commande.

### API Python

```python
from pathlib import Path

from football_prediction.data import (
    filter_big5, filter_post_year, load_elo, load_matches, merge_matches_with_elo
)
from football_prediction.features import add_elo_features
from football_prediction.features.form_features import add_form_momentum
from football_prediction.models import XGBoostPredictor

matches = load_matches(Path("Donnees/Matches.csv"))
matches = filter_post_year(filter_big5(matches), min_year=2006)
elo = load_elo(Path("Donnees/EloRatings.csv"))
df = merge_matches_with_elo(matches, elo)  # trié par date

df = add_elo_features(df)
df = add_form_momentum(df)

FEATURES = ["EloDiff", "EloTotal", "Form3Home", "Form3Away", "FormMomentumHome", "FormMomentumAway"]
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

model = XGBoostPredictor(feature_columns=FEATURES)
model.fit(train)
predictions = model.predict(test)  # "H" / "D" / "A"

model.save(Path("models/xgb_blind_v1.joblib"))
```

### Lancer les tests

```bash
pytest                      # Les 49 tests
pytest tests/test_data/     # Tests du pipeline de données uniquement
```

---

## Compétences démontrées

| Domaine | Compétences |
|--------|--------|
| **Machine Learning** | Classification multi-classes, validation croisée temporelle (`TimeSeriesSplit`), méthodes d'ensemble (XGBoost, RF), calibration de probabilités (ECE), explicabilité SHAP |
| **Finance quantitative / Analytics paris sportifs** | Extraction de probabilités implicites, analyse de marge bookmaker, simulation de value-betting, test d'efficience de marché |
| **Data Engineering** | Conception de pipeline ETL, jointures temporelles asof, fuzzy string matching (`rapidfuzz`), gestion multi-versions du jeu de données |
| **Génie logiciel** | Packaging Python (src layout, PEP 517), classes de base abstraites, annotations de type, conception CLI, sérialisation de modèle |
| **MLOps** | CI/CD (GitHub Actions), 49 tests unitaires sur 3 couches, linting (ruff), vérification statique de types (mypy) |
| **Rigueur statistique** | Conception anti-fuite (3 mécanismes indépendants), choix de baseline pertinent, reporting honnête d'un résultat à edge négatif |

---

## Auteurs

**Alban Haton** — Data/ML Engineer spécialisé en Sports Analytics
[GitHub](https://github.com/AlbanHtn) · [LinkedIn](https://www.linkedin.com/in/alban-haton) · alban.haton@gmail.com

Projet réalisé en binôme avec **Simon Guillet** dans le cadre de la 5ᵉ année du cursus ingénieur à Polytech Clermont (spécialité IA & Big Data). La refonte MLOps du dépôt (packaging, CI, tests, protocole d'évaluation anti-fuite) a ensuite été menée par Alban Haton.
