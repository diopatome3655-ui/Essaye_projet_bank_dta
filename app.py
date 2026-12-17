"""
Application Streamlit : prédiction de la souscription à un dépôt à terme
(jeu de données Bank Marketing).

Fichiers nécessaires (créés par `python train.py`) :
    model/pipeline.joblib  -> prétraitement (OneHotEncoder + StandardScaler) + modèle
    model/metadata.json    -> modalités, valeurs par défaut, métriques
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prédiction souscription bancaire", page_icon="🏦", layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "pipeline.joblib"
META_PATH = BASE_DIR / "model" / "metadata.json"

LIBELLES = {
    "age": "Âge", "job": "Profession", "marital": "Situation matrimoniale",
    "education": "Niveau d'études", "housing": "Prêt immobilier", "loan": "Prêt personnel",
    "contact": "Type de contact", "month": "Mois du dernier contact",
    "day_of_week": "Jour du dernier contact", "duration": "Durée de l'appel (s)",
    "campaign": "Nb de contacts (campagne actuelle)",
    "pdays": "Jours depuis le dernier contact (999 = jamais)",
    "previous": "Nb de contacts (campagnes précédentes)",
    "poutcome": "Résultat de la campagne précédente",
}


@st.cache_resource
def charger():
    pipeline = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return pipeline, meta


try:
    pipeline, meta = charger()
except FileNotFoundError as e:
    st.error(f"Fichier manquant : {e.filename}. Lancez d'abord `python train.py`.")
    st.stop()

FEATURES = meta["feature_cols"]
CAT_COLS = meta["cat_cols"]
MODALITES = meta["modalites"]


def verifier(df: pd.DataFrame) -> pd.DataFrame:
    """Contrôle les colonnes et les types d'un DataFrame d'entrée."""
    manquantes = [c for c in FEATURES if c not in df.columns]
    if manquantes:
        raise ValueError("Colonnes manquantes : " + ", ".join(manquantes))
    df = df[FEATURES].copy()
    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip()
    for c in meta["num_cols"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    return df


def predire(df: pd.DataFrame) -> pd.DataFrame:
    x = verifier(df)
    proba = pipeline.predict_proba(x)[:, 1]
    sortie = df.copy()
    sortie["proba_depot"] = proba.round(3)
    sortie["prediction"] = ["Dépôt" if p >= 0.5 else "Pas de dépôt" for p in proba]
    return sortie


# ------------------------------------------------------------------ interface
st.title("🏦 Prédiction de la souscription à un dépôt à terme")
st.write(
    f"Modèle : **{meta['modele_retenu']}** entraîné sur les données de campagnes "
    "de marketing téléphonique d'une banque portugaise. Il estime la probabilité "
    "qu'un client souscrive à un dépôt à terme."
)

with st.sidebar:
    st.header("Performances (jeu de test)")
    t = meta["test"]
    st.metric("Accuracy", f"{t['accuracy']:.1%}")
    st.metric("F1 (classe Dépôt)", f"{t['f1']:.1%}")
    st.metric("Rappel (classe Dépôt)", f"{t['recall']:.1%}")
    st.metric("ROC AUC", f"{t['roc_auc']:.3f}")
    with st.expander("Comparaison des modèles (validation)"):
        st.dataframe(pd.DataFrame({n: r["validation"] for n, r in meta["comparaison"].items()}).T)

onglet1, onglet2 = st.tabs(["Prédiction simple", "Prédiction multiple (CSV)"])

with onglet1:
    with st.form("form_client"):
        saisies = {}
        cols = st.columns(3)
        for i, c in enumerate(FEATURES):
            with cols[i % 3]:
                if c in CAT_COLS:
                    saisies[c] = st.selectbox(LIBELLES.get(c, c), MODALITES[c], key=c)
                else:
                    mini, maxi = meta["bornes"][c]
                    saisies[c] = st.number_input(LIBELLES.get(c, c), min_value=mini, max_value=maxi,
                                                 value=meta["valeurs_defaut"][c], step=1, key=c)
        valider = st.form_submit_button("Prédire", type="primary")

    if valider:
        res = predire(pd.DataFrame([saisies])).iloc[0]
        if res["prediction"] == "Dépôt":
            st.success(f"Le client va probablement **souscrire** (probabilité {res['proba_depot']:.1%}).")
        else:
            st.warning(f"Le client ne va probablement **pas souscrire** (probabilité {res['proba_depot']:.1%}).")

with onglet2:
    st.write("Le CSV doit contenir les colonnes : " + ", ".join(f"`{c}`" for c in FEATURES))
    exemple = pd.DataFrame([{c: (MODALITES[c][0] if c in CAT_COLS else meta["valeurs_defaut"][c])
                             for c in FEATURES}])
    st.download_button("Télécharger un modèle de CSV", exemple.to_csv(index=False).encode("utf-8"),
                       "exemple_clients.csv", "text/csv")
    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])
    if fichier is not None:
        try:
            df_in = pd.read_csv(fichier, sep=None, engine="python")  # détecte , ou ;
            sortie = predire(df_in)
            st.success(f"{len(sortie)} prédictions effectuées.")
            st.dataframe(sortie, width="stretch")
            st.bar_chart(sortie["prediction"].value_counts())
            st.download_button("Télécharger les résultats", sortie.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
        except Exception as e:  # message lisible pour l'utilisateur
            st.error(f"Erreur : {e}")

st.caption("Note : la variable « durée de l'appel » n'est connue qu'après l'appel ; "
           "le modèle sert donc surtout à l'analyse a posteriori des campagnes.")
