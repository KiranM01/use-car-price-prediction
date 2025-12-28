import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Load the dataset
df = pd.read_csv('data/car_data.csv')

print("Dataset shape:", df.shape)
print("First few rows:")
print(df.head())

print("Missing values:")
print(df.isnull().sum())

df = df.drop_duplicates()
print(f"Dataset shape after removing duplicates: {df.shape}")

X = df.drop('selling_price', axis=1)
y = df['selling_price']

label_encoders = {}
categorical_columns = ['company', 'model', 'fuel_type', 'transmission']

for col in categorical_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

print("Features after encoding:")
print(X.head())

print("Feature columns:", X.columns.tolist())
print("Target variable range:", y.min(), "-", y.max())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

print("Training model...")
model.fit(X_train, y_train)

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Training Score (R²): {train_score:.4f}")
print(f"Testing Score (R²): {test_score:.4f}")

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"RMSE: ₹{rmse:.2f}")
# SAVE MODEL & ENCODERS
# ========================

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

# Save the trained model
joblib.dump(model, 'model/car_price_model.pkl')
print("\n✓ Model saved as 'model/car_price_model.pkl'")

# Save label encoders
joblib.dump(label_encoders, 'model/label_encoders.pkl')
print("✓ Label encoders saved as 'model/label_encoders.pkl'")

# Save feature names for reference
joblib.dump(X.columns.tolist(), 'model/feature_names.pkl')
print("✓ Feature names saved as 'model/feature_names.pkl'")

print("\n✓ Model training completed successfully!")
