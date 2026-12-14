import joblib
import pandas as pd
import numpy as np
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest

# ==========================================
# STEP 1: LOAD DATA
# ==========================================

df = pd.read_csv("outputs/cleaned_claims.csv")

# Keep claim IDs separately for the final results
claim_ids = pd.read_csv(
    "dataset/2008_BSA_Inpatient_Claims_PUF.csv",
    usecols=["IP_CLM_ID"]
)["IP_CLM_ID"]
print("Dataset loaded:", df.shape)

# ==========================================
# STEP 2: SELECT FEATURES
# ==========================================

categorical_features = [
    "BENE_SEX_IDENT_CD",
    "BENE_AGE_CAT_CD",
    "IP_CLM_BASE_DRG_CD",
    "IP_CLM_ICD9_PRCDR_CD",
    "IP_CLM_DAYS_CD",
    "IP_DRG_QUINT_PMT_CD"
]

# Log transformation reduces the effect of very large payments
df["LOG_PAYMENT"] = np.log1p(
    df["IP_DRG_QUINT_PMT_AVG"]
)

# ==========================================
# STEP 3: ENCODE CATEGORICAL FEATURES
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            ),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            ["LOG_PAYMENT"]
        )
    ],
    sparse_threshold=1.0
)

X = preprocessor.fit_transform(df)

print("Features prepared:", X.shape)

# ==========================================
# STEP 4: TRAIN ISOLATION FOREST
# ==========================================

model = IsolationForest(
    n_estimators=100,
    contamination=0.02,
    random_state=42,
    n_jobs=-1
)

model.fit(X)

print("\nIsolation Forest training completed!")

# ==========================================
# STEP 5: PREDICT ANOMALIES
# ==========================================

predictions = model.predict(X)

# -1 means anomaly
#  1 means normal

df["anomaly_prediction"] = predictions

df["anomaly_flag"] = (
    df["anomaly_prediction"] == -1
).astype(int)

df["anomaly_score"] = -model.decision_function(X)

# ==========================================
# STEP 6: DISPLAY RESULTS
# ==========================================

print("\n========== ISOLATION FOREST RESULTS ==========")

print("\nNormal and anomalous claims:")
print(df["anomaly_prediction"].value_counts())

print("\nNumber of flagged claims:")
print(df["anomaly_flag"].sum())

print("\nTop 10 unusual claims:")
print(
    df.nlargest(10, "anomaly_score")[
        categorical_features
        + ["IP_DRG_QUINT_PMT_AVG", "anomaly_score"]
    ]
)

# ==========================================
# STEP 7: SAVE RESULTS
# ==========================================

results = df.copy()
results.insert(0, "IP_CLM_ID", claim_ids)

os.makedirs("outputs", exist_ok=True)

results.to_csv(
    "outputs/isolation_forest_results.csv",
    index=False
)

print("\nResults saved successfully!")
print("File: outputs/isolation_forest_results.csv")
# ==========================================
# STEP 8: SAVE MODEL FOR SHAP EXPLANATIONS
# ==========================================

os.makedirs("outputs/model_artifacts", exist_ok=True)

# Save trained Isolation Forest model
joblib.dump(
    model,
    "outputs/model_artifacts/isolation_model.pkl"
)

# Save preprocessing settings
joblib.dump(
    preprocessor,
    "outputs/model_artifacts/preprocessor.pkl"
)

# Save a small sample of claims as SHAP background data
shap_features = categorical_features + [
    "IP_DRG_QUINT_PMT_AVG"
]

background = df[shap_features].sample(
    n=30,
    random_state=42
)

background.to_csv(
    "outputs/model_artifacts/shap_background.csv",
    index=False
)

print("\nModel and SHAP background data saved successfully!")
