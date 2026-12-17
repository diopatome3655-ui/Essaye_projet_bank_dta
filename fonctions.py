"""
Fonctions partagées par les notebooks et par train.py.

Ce module n'a AUCUN effet de bord à l'import (pas de lecture de fichier,
pas de split) : tout se fait via des fonctions appelées explicitement.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Bank_Data.csv"
MODEL_PATH = ROOT / "model" / "pipeline.joblib"
META_PATH = ROOT / "model" / "metadata.json"

TARGET = "y"
NUM_COLS = ["age", "duration", "campaign", "pdays", "previous"]
CAT_COLS = ["job", "marital", "education", "housing", "loan", "contact",
            "month", "day_of_week", "poutcome"]
FEATURE_COLS = ["age", "job", "marital", "education", "housing", "loan", "contact",
                "month", "day_of_week", "duration", "campaign", "pdays",
                "previous", "poutcome"]
RANDOM_STATE = 42


def charger_donnees(path=DATA_PATH) -> pd.DataFrame:
    """Charge le CSV brut et supprime les doublons exacts."""
    df = pd.read_csv(path)
    for col in CAT_COLS + [TARGET]:
        df[col] = df[col].astype(str).str.strip()
    return df.drop_duplicates().reset_index(drop=True)


def separer_x_y(df: pd.DataFrame):
    """x = 14 variables explicatives (texte brut), y = 0/1 (1 = 'yes')."""
    x = df[FEATURE_COLS].copy()
    y = (df[TARGET] == "yes").astype(int)
    return x, y


def fractionner(x, y, random_state=RANDOM_STATE):
    """Train 80 % / validation 10 % / test 10 %, stratifié sur y.

    Correction : la 2e découpe porte sur x_val_test / y_val_test
    (et non sur x, y), sinon val et test contiennent des lignes du train.
    """
    x_train, x_val_test, y_train, y_val_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=random_state)
    x_val, x_test, y_val, y_test = train_test_split(
        x_val_test, y_val_test, test_size=0.5, stratify=y_val_test,
        random_state=random_state)
    return x_train, x_val, x_test, y_train, y_val, y_test


def preprocesseur() -> ColumnTransformer:
    """Encodage + normalisation, ajustés UNIQUEMENT sur le train dans le Pipeline.

    - OneHotEncoder : une colonne binaire par modalité (pas d'ordre artificiel
      comme avec LabelEncoder) ; handle_unknown='ignore' évite un plantage si
      une modalité inconnue arrive dans l'application.
    - StandardScaler : uniquement sur les variables numériques.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


def creer_pipeline(modele) -> Pipeline:
    return Pipeline([("prep", preprocesseur()), ("model", modele)])


def evaluation(model, x, y) -> dict:
    """Métriques sur la classe positive (1 = dépôt).

    Correction : average='micro' donnait 4 fois l'accuracy. On calcule ici
    précision / rappel / F1 de la classe 'Dépôt' + ROC AUC.
    """
    y_pred = model.predict(x)
    res = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
    }
    if hasattr(model, "predict_proba"):
        res["roc_auc"] = roc_auc_score(y, model.predict_proba(x)[:, 1])
    return {k: round(float(v), 4) for k, v in res.items()}


def matrice_confusion(model, x, y, titre="Matrice de confusion"):
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, model.predict(x), labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Pas de dépôt (0)", "Dépôt (1)"]).plot()
    plt.title(titre)
    plt.show()


def boxplot_func(df, col):
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.figure(figsize=(25, 3))
    sns.boxplot(x=df[col])
    plt.show()
