"""
Titanic Survival Prediction System
CSC415 Holiday Assignment - Project 4
Author: SOMADE TOLUWANI (22CH032062)
"""

from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'titanic_survival_model.pkl')
model_data = None

def get_model():
    global model_data
    if model_data is None:
        model_data = joblib.load(MODEL_PATH)
    return model_data

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        md = get_model()
        
        # Prepare features: Pclass, Sex (encoded), Age, SibSp, Fare
        # Sex encoding: handle string or numeric
        sex_val = data['sex'].lower()
        sex_encoded = md['le_sex'].transform([sex_val])[0]
        
        features = np.array([[
            int(data['pclass']),
            sex_encoded,
            float(data['age']),
            int(data['sibsp']),
            float(data['fare'])
        ]])
        
        # Scale
        features_scaled = md['scaler'].transform(features)
        
        # Predict
        prediction = md['model'].predict(features_scaled)[0]
        result = "Survived" if prediction == 1 else "Did Not Survive"
        
        # Probability
        probs = md['model'].predict_proba(features_scaled)[0]
        confidence = float(probs[prediction])
        
        return jsonify({
            'success': True,
            'prediction': result,
            'confidence': confidence,
            'survived': bool(prediction == 1)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5002)
