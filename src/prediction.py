"""
Prediction Module
Loads model and predicts churn
"""

import joblib
import pandas as pd


class Predictor:
    def __init__(self, model_path="model.pkl"):
        data = joblib.load(model_path)
        self.model = data["model"]
        self.features = data["features"]

    def predict(self, input_dict):
        # Convert input to DataFrame
        df = pd.DataFrame([input_dict])

        # Add missing columns
        for col in self.features:
            if col not in df:
                df[col] = 0

        # Ensure correct order
        df = df[self.features]

        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0][1]

        return prediction, probability