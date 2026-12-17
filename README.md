# 🏦 Prédiction de la souscription à un dépôt à terme

Projet de classe – AIMS Sénégal, Data Science & Machine Learning.

À partir des données de campagnes de marketing téléphonique d'une banque portugaise
(11 640 clients, 14 variables), on prédit si un client va souscrire à un dépôt à terme (`y`).
Le modèle est servi par une application **Streamlit**.

## Résultats

Quatre modèles comparés (GridSearchCV, 5 plis, score F1 de la classe « Dépôt ») :

| Modèle (validation)    | Accuracy | F1 (Dépôt) | ROC AUC |
|------------------------|---------:|-----------:|--------:|
| KNN (k = 11)           | 0,812 | 0,745 | 0,885 |
| Arbre de décision      | 0,814 | 0,764 | 0,880 |
| Régression logistique  | 0,828 | 0,781 | 0,904 |
| **Random Forest**      | **0,848** | **0,817** | **0,921** |

Modèle retenu : **Random Forest**. Scores sur le jeu de test (jamais vu pendant les choix) :
accuracy 0,867, précision 0,820, rappel 0,853, F1 0,836, ROC AUC 0,936.

> La variable `duration` (durée de l'appel) n'est connue qu'après l'appel. Elle améliore
> beaucoup les scores, mais un modèle destiné à choisir *qui appeler* devrait l'exclure.

## Structure

```
app.py                  application Streamlit (fichier principal)
train.py                entraînement complet -> model/pipeline.joblib + model/metadata.json
fonctions.py            fonctions partagées (chargement, split, prétraitement, métriques)
model/pipeline.joblib   prétraitement (OneHotEncoder + StandardScaler) + Random Forest
model/metadata.json     modalités, valeurs par défaut, métriques
data/Bank_Data.csv      données brutes
notebooks/              01 exploration -> 07 Random Forest et modèle final
requirements.txt        dépendances de l'application (versions épinglées)
requirements-dev.txt    dépendances en plus pour les notebooks
```

## Lancer en local

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
pip install -r requirements-dev.txt
python train.py                 # facultatif : le modèle est déjà fourni
streamlit run app.py
```

## Déployer sur Streamlit Community Cloud

1. Créer un dépôt GitHub et y pousser **tout le contenu** de ce dossier (y compris `model/`).
2. Sur https://share.streamlit.io : **Create app** → choisir le dépôt, la branche `main`
   et le fichier principal `app.py`.
3. Dans **Advanced settings**, choisir **Python 3.12**.
4. **Deploy**. Les dépendances de `requirements.txt` s'installent automatiquement.

Si vous ré-entraînez le modèle avec une autre version de scikit-learn, mettez la même
version dans `requirements.txt`, sinon le fichier `pipeline.joblib` peut ne pas se charger.

## Corrections apportées par rapport à la première version

1. **Fractionnement** : la 2e découpe utilisait `x, y` au lieu de `x_val_test, y_val_test`,
   donc val et test contenaient des données du train (scores gonflés à 0,95). Le split est
   maintenant correct et stratifié.
2. **Scaler** : `scaler = scaler.fit_transform(x)` remplaçait l'objet par un tableau ;
   `scaler.joblib` ne contenait pas de StandardScaler. Il était aussi ajusté sur toutes les données.
3. **Incohérence entraînement / application** : les modèles étaient entraînés sur des
   données non normalisées alors que l'application les normalisait.
4. **Encodage** : un seul `LabelEncoder` pour toutes les colonnes, dont seul le dernier
   (`y`) était sauvegardé. Remplacé par un `OneHotEncoder` intégré au pipeline.
5. **Un seul fichier** `pipeline.joblib` (prétraitement + modèle) : impossible de désynchroniser
   l'encodage, la normalisation et le modèle.
6. **Métriques** : `average='micro'` revient à l'accuracy ; on mesure maintenant précision,
   rappel et F1 de la classe « Dépôt » et la ROC AUC. Le test n'est utilisé qu'une fois.
7. **Valeurs aberrantes** : l'imputation n'était jamais sauvegardée. Elle est retirée
   (valeurs réelles, Random Forest robuste) et la décision est expliquée dans le notebook 02.
8. **fonctions.py** lisait des fichiers et faisait le split à l'import ; ce n'est plus le cas.
9. **App** : la liste de colonnes de secours contenait `default` (absente) et oubliait les
   variables numériques ; l'app lit maintenant les colonnes depuis `metadata.json`.
10. **README** et **requirements.txt** (versions épinglées, encodage UTF-8) complétés.
