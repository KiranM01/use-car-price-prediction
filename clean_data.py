import pandas as pd
import numpy as np

print("DATA CLEANING")
print("=" * 50)

print("Loading raw data...")
df_raw = pd.read_csv('data/car_data_raw.csv')

print(f"Raw data shape: {df_raw.shape}")

print("Checking missing values...")
print(df_raw.isnull().sum())

print(f"Rows before cleaning: {len(df_raw)}")
df_clean = df_raw.dropna(subset=['company', 'model', 'selling_price'])
df_clean = df_clean.dropna(subset=['kms_driven', 'owner'])

before_dedup = len(df_clean)
df_clean = df_clean.drop_duplicates()
print(f"Removed {before_dedup - len(df_clean)} duplicate rows")

print("Standardizing formats...")
df_clean['fuel_type'] = df_clean['fuel_type'].str.title()
df_clean['transmission'] = df_clean['transmission'].str.title()
df_clean['company'] = df_clean['company'].str.title()

# Convert model names to proper format
print("   - Standardizing model names...")
df_clean['model'] = df_clean['model'].str.title()
df_clean['company'] = df_clean['company'].str.title()

df_clean = df_clean[df_clean['kms_driven'] >= 1000]
df_clean = df_clean[df_clean['selling_price'] >= 100000]

print(f"Final rows: {len(df_clean)}")
print(f"Companies: {len(df_clean['company'].unique())}")

df_clean.to_csv('data/car_data.csv', index=False)
print("Cleaned data saved to car_data.csv")

print(f"Original: {len(df_raw)} rows")
print(f"Cleaned: {len(df_clean)} rows")
print(f"Removed: {len(df_raw) - len(df_clean)} rows")
