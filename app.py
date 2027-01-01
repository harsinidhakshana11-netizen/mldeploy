
from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Create Flask application
app = Flask(__name__)

# Load trained model and preprocessor
model = joblib.load("logistic_regression_model.joblib")
preprocessor = joblib.load("preprocessor.joblib")


# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get JSON data from request
        data = request.get_json()

        # Check whether input data is provided
        if not data:
            return jsonify({
                "status": "error",
                "message": "No input data provided"
            }), 400

        # Convert JSON data into DataFrame
        if isinstance(data, dict):
            input_df = pd.DataFrame([data])
        elif isinstance(data, list):
            input_df = pd.DataFrame(data)
        else:
            return jsonify({
                "status": "error",
                "message": "Invalid input format"
            }), 400

        # Preprocess input data
        processed_data = preprocessor.transform(input_df)

        # Predict diabetes
        prediction = model.predict(processed_data)

        # Calculate prediction probabilities
        probability = model.predict_proba(processed_data)[:, 1]

        # Prepare prediction results
        results = []

        for pred, prob in zip(prediction, probability):
            results.append({
                "prediction": int(pred),
                "probability_of_diabetes": float(prob)
            })

        # Return successful response
        return jsonify({
            "status": "success",
            "results": results
        }), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


# Run Flask application
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
