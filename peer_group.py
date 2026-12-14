
import pandas as pd
import os

# 1. Load cleaned dataset
df = pd.read_csv("outputs/cleaned_claims.csv")

print("Dataset loaded:", df.shape)

# 2. Define peer-group columns
drg = "IP_CLM_BASE_DRG_CD"
payment = "IP_DRG_QUINT_PMT_CD"
stay = "IP_CLM_DAYS_CD"

# 3. Calculate total claims within each DRG
df["drg_total_count"] = (
    df.groupby(drg)[drg].transform("count")
)

# 4. Calculate payment quintile frequency within DRG
df["peer_payment_count"] = (
    df.groupby([drg, payment])[drg].transform("count")
)

df["peer_payment_percentage"] = (
    df["peer_payment_count"] / df["drg_total_count"] * 100
)

# 5. Calculate length-of-stay frequency within DRG
df["peer_los_count"] = (
    df.groupby([drg, stay])[drg].transform("count")
)

df["peer_los_percentage"] = (
    df["peer_los_count"] / df["drg_total_count"] * 100
)

# 6. Calculate DRG + payment + stay combination frequency
peer_columns = [drg, payment, stay]

df["peer_group_combo_count"] = (
    df.groupby(peer_columns)[drg].transform("count")
)

df["peer_group_combo_percentage"] = (
    df["peer_group_combo_count"] / df["drg_total_count"] * 100
)

# 7. Identify uncommon patterns (below 1%)
df["peer_payment_rare_flag"] = (
    df["peer_payment_percentage"] < 1
).astype(int)

df["peer_los_rare_flag"] = (
    df["peer_los_percentage"] < 1
).astype(int)

df["peer_group_rare_flag"] = (
    df["peer_group_combo_percentage"] < 1
).astype(int)

# 8. Display results
print("\nPeer-group analysis completed!")

print("\nRare payment patterns:")
print(df["peer_payment_rare_flag"].value_counts())

print("\nRare length-of-stay patterns:")
print(df["peer_los_rare_flag"].value_counts())

print("\nRare combinations:")
print(df["peer_group_rare_flag"].value_counts())

# 9. Save results
os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "outputs/peer_group_results.csv",
    index=False
)

print("\nResults saved successfully!")
