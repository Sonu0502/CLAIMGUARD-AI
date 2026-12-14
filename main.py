
import pandas as pd
import numpy as np
import os

# Step 1: Define dataset path
file_path = "dataset/2008_BSA_Inpatient_Claims_PUF.csv"

# Step 2: Check whether file exists
if os.path.exists(file_path):

    print("Dataset found successfully!")

    # Step 3: Load dataset
    df = pd.read_csv(file_path, low_memory=False)

    print("\nDataset loaded successfully!")

    # Step 4: Display dataset size
    print("\nNumber of rows and columns:")
    print(df.shape)

    # Step 5: Display column names
    print("\nDataset columns:")
    print(df.columns.tolist())

    # Step 6: Display first five records
    print("\nFirst five records:")
    print(df.head())

    # Step 7: Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Step 8: Check duplicate records
    print("\nDuplicate records:")
    print(df.duplicated().sum())

else:
    print("Dataset file not found!")
    print("Please check the dataset folder and filename.")

# ==========================================
# STEP 2: DETAILED DATASET ANALYSIS
# ==========================================

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all").to_string())

# Check unique values in categorical columns
categorical_columns = [
    "BENE_SEX_IDENT_CD",
    "BENE_AGE_CAT_CD",
    "IP_CLM_BASE_DRG_CD",
    "IP_CLM_ICD9_PRCDR_CD",
    "IP_CLM_DAYS_CD",
    "IP_DRG_QUINT_PMT_CD"
]

print("\n========== UNIQUE VALUES ==========")

for col in categorical_columns:
    print(f"\n{col}")
    print("Unique values:", df[col].nunique())
    print(df[col].value_counts(dropna=False).head(15))

# Missing value percentage
print("\n========== MISSING VALUE PERCENTAGE ==========")

missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage)

# Payment information
print("\n========== PAYMENT INFORMATION ==========")
print(df["IP_DRG_QUINT_PMT_AVG"].describe())

# Length of stay distribution
print("\n========== LENGTH OF STAY ==========")
print(df["IP_CLM_DAYS_CD"].value_counts().sort_index())

print("\n========== ANALYSIS COMPLETED ==========")

# ==========================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder if it does not exist
os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# GRAPH 1: Gender distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="BENE_SEX_IDENT_CD")
plt.title("Inpatient Claims by Gender Category")
plt.xlabel("Gender Category")
plt.ylabel("Number of Claims")
plt.savefig("outputs/1_gender_distribution.png")
plt.show()


# GRAPH 2: Age category distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="BENE_AGE_CAT_CD")
plt.title("Inpatient Claims by Age Category")
plt.xlabel("Age Category")
plt.ylabel("Number of Claims")
plt.savefig("outputs/2_age_distribution.png")
plt.show()


# GRAPH 3: Top 15 Base DRGs
top_drg = df["IP_CLM_BASE_DRG_CD"].value_counts().head(15)

plt.figure(figsize=(11, 6))
sns.barplot(x=top_drg.index, y=top_drg.values)
plt.title("Top 15 Base DRGs by Claim Count")
plt.xlabel("Base DRG")
plt.ylabel("Number of Claims")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/3_top_drg.png")
plt.show()


# GRAPH 4: Payment quintile distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="IP_DRG_QUINT_PMT_CD")
plt.title("Distribution of Payment Quintiles")
plt.xlabel("Payment Quintile")
plt.ylabel("Number of Claims")
plt.savefig("outputs/4_payment_quintile.png")
plt.show()


# GRAPH 5: Length of stay distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="IP_CLM_DAYS_CD")
plt.title("Distribution of Length of Stay Categories")
plt.xlabel("Length of Stay Category")
plt.ylabel("Number of Claims")
plt.savefig("outputs/5_length_of_stay.png")
plt.show()


print("\nEDA graphs generated successfully!")
print("Check the outputs folder for saved graphs.")

