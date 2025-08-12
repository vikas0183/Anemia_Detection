from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import os

app = Flask(__name__)

model = joblib.load('anemia_rf_model.pkl')

def risk_level(prob):
    if prob < 30:
        return 'Low Risk'
    elif prob < 70:
        return 'Moderate Risk, better to see a Doctor'
    else:
        return 'High Risk, See a Doctor Immediately'

@app.route('/')
def serve_frontend():
    return send_from_directory('.', 'index.html')  # assumes index.html in same folder as app.py

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        features = np.array([
            data['Gender'],
            data['Hemoglobin'],
            data['MCH'],
            data['MCHC'],
            data['MCV']
        ]).reshape(1, -1)

        prob = model.predict_proba(features)[0][1] * 100
        risk = risk_level(prob)

        return jsonify({
            'risk_percentage': round(prob, 2),
            'risk_level': risk
        })

    except (KeyError, TypeError, ValueError):
        return jsonify({'error': 'Invalid input data'}), 400

if __name__ == '__main__':
    app.run(debug=True)
