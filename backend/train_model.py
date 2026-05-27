import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Load dataset
dataset_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "fetal_health.csv")
df = pd.read_csv(dataset_path)

print(f"Dataset shape: {df.shape}")
print(f"Class distribution:\n{df['fetal_health'].value_counts().sort_index()}")

# Features and target - Use ALL 21 features for better accuracy
X = df.drop("fetal_health", axis=1)
y = df["fetal_health"]

print(f"\nFeatures: {list(X.columns)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features for better model performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model with optimized parameters
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced'
)

model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
print("\n" + "="*50)
print("Model Performance:")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['Normal', 'Suspect', 'Pathological']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Save model and scaler
model_path = os.path.join(os.path.dirname(__file__), "fetal_model.pkl")
scaler_path = os.path.join(os.path.dirname(__file__), "scaler.pkl")

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print(f"\n✅ Model trained and saved to {model_path}")
print(f"✅ Scaler saved to {scaler_path}")