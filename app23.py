from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('random_forest_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/result', methods=['POST'])
def result():
    # Extract data from the form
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
    
    # Predict using the model
    prediction = model.predict([data])[0]
    
    # Interpret the prediction result
    result = ""
    if prediction == 1:
        result = "Heart Disease Detected"
    else:
        result = "No Heart Disease"

    return render_template('result.html', prediction_text=f'Prediction: {result}')

if __name__ == "__main__":
    app.run(debug=True)

