
from fastapi import FastAPI
from typing import List
import joblib
import numpy as np
import os

app = FastAPI()

# Get the directory where app.py is located
APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Construct absolute paths to the model and scaler files
model_path = os.path.join(APP_DIR, "heart_disease_model.pkl")
scaler_path = os.path.join(APP_DIR, "scaler.pkl")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

@app.get("/")
def home():
    return {
        "message": "Heart Disease Prediction API"
    }

@app.post("/predict")
def predict(features: List[float]):
    # Scale the input features
    scaled_features = scaler.transform(np.array(features).reshape(1, -1))

    prediction = model.predict(scaled_features)

    return {
        "prediction": int(prediction[0])
    }
