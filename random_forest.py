import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# STEP 1: LOAD CLEANED DATA
# ==========================================

df = pd.read_csv("outputs/cleaned_claims.csv")

print("Original dataset:", df.shape)

# Use a manageable sample for this experiment
df = df.sample(
    n=100000,
    random_state=42
).reset_index(drop=True)

print("Experiment sample:", df.shape)

# ==========================================
# STEP 2: SPLIT ORIGINAL CLAIMS FIRST
# ==========================================

train_base, test_base = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

# ==========================================
# STEP 3: CREATE SYNTHETIC ANOMALIES
# ==========================================

def create_experiment_data(data, seed):

    rng = np.random.default_rng(seed)

    # Original records: label 0
    normal = data.copy()
    normal["synthetic_label"] = 0

    # Modified copies: label 1
    anomaly = data.copy()
    anomaly["synthetic_label"] = 1

    # Create unusually high or low payment values
    factors = rng.choice(
        [0.2, 0.3, 3.0, 4.0, 5.0],
        size=len(anomaly)
    )

    anomaly["IP_DRG_QUINT_PMT_AVG"] = (
        anomaly["IP_DRG_QUINT_PMT_AVG"] * factors
    )

    # Change payment quintile to a different category
    old_quintile = anomaly["IP_DRG_QUINT_PMT_CD"].to_numpy()

    anomaly["IP_DRG_QUINT_PMT_CD"] = (
        (old_quintile - 1 + rng.integers(1, 5, len(anomaly))) % 5
    ) + 1

    # Change length-of-stay category
    old_days = anomaly["IP_CLM_DAYS_CD"].to_numpy()

    anomaly["IP_CLM_DAYS_CD"] = (
        (old_days - 1 + rng.integers(1, 4, len(anomaly))) % 4
    ) + 1

    # Combine normal and synthetic records
    combined = pd.concat(
        [normal, anomaly],
        ignore_index=True
    )

    return combined.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)


train_data = create_experiment_data(train_base, 10)
test_data = create_experiment_data(test_base, 20)

print("\nTraining experiment data:", train_data.shape)
print("Testing experiment data:", test_data.shape)

# ==========================================
# STEP 4: SELECT FEATURES
# ==========================================

categorical_features = [
    "BENE_SEX_IDENT_CD",
    "BENE_AGE_CAT_CD",
    "IP_CLM_BASE_DRG_CD",
    "IP_CLM_ICD9_PRCDR_CD",
    "IP_CLM_DAYS_CD",
    "IP_DRG_QUINT_PMT_CD"
]

def prepare_features(data):

    X = data[categorical_features].copy()

    for col in categorical_features:
        X[col] = X[col].astype(str)

    X["LOG_PAYMENT"] = np.log1p(
        data["IP_DRG_QUINT_PMT_AVG"]
    )

    return X


X_train = prepare_features(train_data)
X_test = prepare_features(test_data)

y_train = train_data["synthetic_label"]
y_test = test_data["synthetic_label"]

# ==========================================
# STEP 5: ENCODE FEATURES
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            ["LOG_PAYMENT"]
        )
    ]
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print("\nEncoded training features:", X_train_encoded.shape)

# ==========================================
# STEP 6: TRAIN RANDOM FOREST
# ==========================================

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train_encoded, y_train)

print("\nRandom Forest training completed!")

# ==========================================
# STEP 7: PREDICTIONS
# ==========================================

y_pred = model.predict(X_test_encoded)

# ==========================================
# STEP 8: EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n========== RANDOM FOREST RESULTS ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# STEP 9: SAVE RESULTS
# ==========================================

os.makedirs("outputs", exist_ok=True)

results = test_data.copy()
results["predicted_label"] = y_pred

results.to_csv(
    "outputs/random_forest_results.csv",
    index=False
)

metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Value": [accuracy, precision, recall, f1]
})

metrics.to_csv(
    "outputs/random_forest_metrics.csv",
    index=False
)

print("\nRandom Forest results saved successfully!")
# Save trained Random Forest model and preprocessor
os.makedirs("outputs/model_artifacts", exist_ok=True)

joblib.dump(
    model,
    "outputs/model_artifacts/random_forest_model.pkl"
)

joblib.dump(
    preprocessor,
    "outputs/model_artifacts/random_forest_preprocessor.pkl"
)

print("Random Forest model saved successfully!")
