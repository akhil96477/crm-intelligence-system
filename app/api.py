from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load models and preprocessor
try:
    preprocessor = joblib.load('models/preprocessor.joblib')
    conversion_model = joblib.load('models/conversion_model.joblib')
    # sales_model = joblib.load('models/sales_model.joblib')
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "CRM Intelligence API is running."})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Convert single dict to DataFrame
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)

        # Preprocess data
        processed_data = preprocessor.transform(df)
        
        # Get feature names back to ensure columns align
        cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_feature_names = cat_encoder.get_feature_names_out(['Location', 'LeadSource'])
        feature_names = ['Age', 'Income', 'WebsiteVisits', 'EmailOpens', 'CallsMade', 'DealSize'] + list(cat_feature_names)
        
        processed_df = pd.DataFrame(processed_data, columns=feature_names)
        
        # Drop DealSize for classification since it causes data leakage
        X_class = processed_df.drop(['DealSize'], axis=1)

        # Predict Conversion
        conversion_prob = conversion_model.predict_proba(X_class)[:, 1]
        conversion_pred = conversion_model.predict(X_class)

        # Build response
        results = []
        for i in range(len(df)):
            results.append({
                "CustomerID": df['CustomerID'].iloc[i] if 'CustomerID' in df.columns else "Unknown",
                "Conversion_Probability": float(conversion_prob[i]),
                "Will_Convert": int(conversion_pred[i])
            })

        return jsonify({"predictions": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
