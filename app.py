from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

try:
    # Load model, scaler, and imputer
    print("Loading model files...")
    model = joblib.load('linear_model.pkl')
    scaler = joblib.load('scaler.pkl')
    imputer = joblib.load('imputer.pkl')
    print("Model files loaded successfully.")
except Exception as e:
    print(f"Error loading files: {e}")
    raise

# Define feature order
features = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON input
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        # Validate all features present
        input_data = []
        for feat in features:
            if feat not in data:
                return jsonify({'error': f'Missing feature: {feat}'}), 400
            try:
                input_data.append(float(data[feat]))
            except (ValueError, TypeError):
                return jsonify({'error': f'Invalid value for {feat}: must be numeric'}), 400
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data], columns=features)
        
        # Impute
        input_df = imputer.transform(input_df)
        
        # Scale
        input_scaled = scaler.transform(input_df)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        
        return jsonify({'prediction': round(prediction, 2)})
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, port=5000)