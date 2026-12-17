"""
Entraînement du modèle de prédiction de souscription (Bank Marketing).

Usage :  python train.py
Produit : model/pipeline.joblib  (prétraitement + modèle, un seul fichier)
          model/metadata.json    (modalités, métriques, modèle retenu)

Étapes :
 1. chargement du CSV brut
 2. split stratifié train 80 % / val 10 % / test 10 %
 3. GridSearchCV (CV 5 plis, score F1) sur le TRAIN pour 4 modèles
    (KNN, Arbre de décision, Régression logistique, Random Forest)
 4. choix du meilleur modèle sur la VALIDATION (F1 classe « Dépôt »)
 5. évaluation finale unique sur le TEST
 6. ré-entraînement du modèle retenu sur train + val, puis sauvegarde
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from fonctions import (CAT_COLS, FEATURE_COLS, META_PATH, MODEL_PATH, NUM_COLS,
                       RANDOM_STATE, charger_donnees, creer_pipeline, evaluation,
                       fractionner, separer_x_y)

warnings.filterwarnings("ignore", category=FutureWarning)

CANDIDATS = {
    "KNN": (KNeighborsClassifier(), {"model__n_neighbors": list(range(3, 31, 2))}),
    "Arbre de décision": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"model__criterion": ["gini", "entropy"], "model__max_depth": list(range(3, 15))},
    ),
    "Régression logistique": (
        LogisticRegression(max_iter=2000),
        {"model__alpha": list(np.logspace(-3, 3, 7))},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {"model__n_estimators": [100, 200], "model__max_depth": [8, 12, 16, None],
         "model__min_samples_leaf": [1, 3]},
    ),
}


def main():
    df = charger_donnees()
    x, y = separer_x_y(df)
    x_train, x_val, x_test, y_train, y_val, y_test = fractionner(x, y)
    print(f"Train {len(x_train)} | Val {len(x_val)} | Test {len(x_test)}")

    resultats, meilleurs = {}, {}
    for nom, (modele, grille) in CANDIDATS.items():
        grid = GridSearchCV(creer_pipeline(modele), grille, cv=5, scoring="f1", n_jobs=-1)
        grid.fit(x_train, y_train)
        meilleurs[nom] = grid.best_estimator_
        resultats[nom] = {"params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                     for k, v in grid.best_params_.items()},
                          "train": evaluation(grid.best_estimator_, x_train, y_train),
                          "validation": evaluation(grid.best_estimator_, x_val, y_val)}
        print(f"{nom:24s} val F1={resultats[nom]['validation']['f1']:.3f} "
              f"acc={resultats[nom]['validation']['accuracy']:.3f}  {resultats[nom]['params']}")

    choix = max(resultats, key=lambda n: resultats[n]["validation"]["f1"])
    test = evaluation(meilleurs[choix], x_test, y_test)
    print(f"\nModèle retenu : {choix}\nScores TEST : {test}")

    # Ré-entraînement sur train + val avec les mêmes hyperparamètres
    final = meilleurs[choix]
    final.fit(pd.concat([x_train, x_val]), pd.concat([y_train, y_val]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH, compress=3)
    meta = {
        "modele_retenu": choix,
        "feature_cols": FEATURE_COLS,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "modalites": {c: sorted(df[c].unique().tolist()) for c in CAT_COLS},
        "valeurs_defaut": {c: int(df[c].median()) for c in NUM_COLS},
        "bornes": {c: [int(df[c].min()), int(df[c].max())] for c in NUM_COLS},
        "comparaison": resultats,
        "test": test,
        "sklearn_version": sklearn.__version__,
    }
    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Sauvegardé : {MODEL_PATH} et {META_PATH}")


if __name__ == "__main__":
    main()
