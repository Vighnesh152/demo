from flask import Flask, request, jsonify, make_response
import joblib
import os
import numpy as np

app = Flask(__name__)

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response

# Load model and scaler from the same directory as this script
model_path = os.path.join(os.path.dirname(__file__), "fetal_model.pkl")
scaler_path = os.path.join(os.path.dirname(__file__), "scaler.pkl")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

@app.route("/")
def home():
    return "FetalAI Backend Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json["features"]
        
        # Convert to numpy array and scale
        features_array = np.array(data).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Get prediction probability
        prediction_proba = model.predict_proba(features_scaled)[0]
        confidence = max(prediction_proba) * 100

        labels = {
            1: "Normal",
            2: "Suspect",
            3: "Pathological"
        }

        return jsonify({
            "prediction": int(prediction),
            "status": labels[int(prediction)],
            "confidence": round(confidence, 2),
            "probabilities": {
                "Normal": round(prediction_proba[0] * 100, 2),
                "Suspect": round(prediction_proba[1] * 100, 2),
                "Pathological": round(prediction_proba[2] * 100, 2)
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/features", methods=["GET"])
def get_features():
    # Return feature names and ranges for validation
    return jsonify({
        "features": [
            "baseline value",
            "accelerations",
            "fetal_movement",
            "uterine_contractions",
            "light_decelerations",
            "severe_decelerations",
            "prolongued_decelerations",
            "abnormal_short_term_variability",
            "mean_value_of_short_term_variability",
            "percentage_of_time_with_abnormal_long_term_variability",
            "mean_value_of_long_term_variability",
            "histogram_width",
            "histogram_min",
            "histogram_max",
            "histogram_number_of_peaks",
            "histogram_number_of_zeroes",
            "histogram_mode",
            "histogram_mean",
            "histogram_median",
            "histogram_variance",
            "histogram_tendency"
        ],
        "count": 21
    })

if __name__ == "__main__":
    app.run(debug=True)