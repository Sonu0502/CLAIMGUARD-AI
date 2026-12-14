
import pandas as pd
import os

# 1. Load original CMS dataset
file_path = "dataset/2008_BSA_Inpatient_Claims_PUF.csv"

df = pd.read_csv(file_path)

print("Original dataset:", df.shape)

# 2. Remove claim ID from ML features
df = df.drop(columns=["IP_CLM_ID"])

# 3. Preserve missing procedure codes
df["IP_CLM_ICD9_PRCDR_CD"] = (
    df["IP_CLM_ICD9_PRCDR_CD"]
    .fillna("MISSING")
    .astype(str)
)

# 4. Treat categorical codes as categories
categorical_columns = [
    "BENE_SEX_IDENT_CD",
    "BENE_AGE_CAT_CD",
    "IP_CLM_BASE_DRG_CD",
    "IP_CLM_ICD9_PRCDR_CD",
    "IP_CLM_DAYS_CD",
    "IP_DRG_QUINT_PMT_CD"
]

for col in categorical_columns:
    df[col] = df[col].astype(str)

# 5. Ensure payment is numeric
df["IP_DRG_QUINT_PMT_AVG"] = pd.to_numeric(
    df["IP_DRG_QUINT_PMT_AVG"],
    errors="coerce"
)

# 6. Check the cleaned dataset
print("\nCleaned dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nFirst five cleaned records:")
print(df.head())

# 7. Save cleaned copy
os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "outputs/cleaned_claims.csv",
    index=False
)

print("\nPreprocessing completed successfully!")
print("Cleaned dataset saved in outputs folder.")
