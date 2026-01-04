from flask import Flask, request, jsonify, render_template
import numpy as np
from keras.models import load_model
import joblib

app = Flask(__name__)

# Load model and scaler
model = load_model('heart_disease_nn_model_improved.h5')
scaler = joblib.load('scaler.pkl')

def predict_heart_disease(input_data):
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)
    result = round(prediction[0][0])
    return "Heart Disease Detected" if result == 1 else "No Heart Disease"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/result', methods=['POST'])
def result():
    try:
        # Extract features from form
        data = [
            float(request.form.get('Age')),
            float(request.form.get('Sex')),
            float(request.form.get('Chest Pain')),
            float(request.form.get('Resting Blood Pressure')),
            float(request.form.get('Serum Cholesterol')),
            int(request.form.get('Fasting Blood Sugar')),
            int(request.form.get('Resting Electrocardiographic Results')),
            int(request.form.get('Maximum Heart Rate Achieved')),
            int(request.form.get('Exercise Induced Angina')),
            float(request.form.get('Oldpeak (ST Depression)')),
            int(request.form.get('Slope of Peak Exercise ST Segment')),
            float(request.form.get('Number of Major Vessels')),
            float(request.form.get('Thalassemia'))
        ]
        prediction = predict_heart_disease(data)
        return render_template('result.html', prediction_text=f'Prediction: {prediction}')
    except Exception as e:
        return render_template('result.html', prediction_text=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)
