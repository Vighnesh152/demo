import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
dataset_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "fetal_health.csv")
df = pd.read_csv(dataset_path)

# Load scaler
scaler = joblib.load(os.path.join(os.path.dirname(__file__), "scaler.pkl"))

# Load model
model = joblib.load(os.path.join(os.path.dirname(__file__), "fetal_model.pkl"))

# Get features
X = df.drop("fetal_health", axis=1)
y = df["fetal_health"]

# Find best examples of each class with high confidence
samples = {1: None, 2: None, 3: None}
confidence = {1: 0, 2: 0, 3: 0}

# Scale features
X_scaled = scaler.transform(X)

# Get predictions and probabilities
predictions = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)

# Find high-confidence examples
for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
    conf = max(proba)
    if conf > confidence[pred]:
        confidence[pred] = conf
        samples[pred] = X.iloc[i].values.tolist()
        print(f"\nClass {pred} (Confidence: {conf*100:.2f}%)")
        print(f"Values: {samples[pred]}")

print("\n\n=== Export for Frontend ===")
print(f"normal: {samples[1]},")
print(f"suspect: {samples[2]},")
print(f"pathological: {samples[3]},")
