from pathlib import Path

import pandas as pd


# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "house_prices.csv"


# Load dataset
df = pd.read_csv(DATA_PATH)


print("\n========== DATASET SHAPE ==========")
print(df.shape)


print("\n========== COLUMNS ==========")
print(df.columns.tolist())


print("\n========== DATA TYPES ==========")
print(df.dtypes)


print("\n========== FIRST 5 ROWS ==========")
print(df.head())


print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


print("\n========== STATISTICS ==========")
print(df.describe())

print("\n========== MISSING VALUES BREAKDOWN ==========")

missing = df.isnull().sum()

missing_percentage = (missing / len(df)) * 100

missing_df = pd.DataFrame({
    "Missing Count": missing,
    "Missing Percentage": missing_percentage,
    "Data Type": df.dtypes,
})

missing_df = missing_df[
    missing_df["Missing Count"] > 0
].sort_values(
    by="Missing Count",
    ascending=False,
)

print(missing_df)