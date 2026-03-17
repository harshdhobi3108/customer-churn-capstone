"""
Model Training Module (Production-Ready)

- Trains Random Forest model
- Evaluates performance
- Saves model + feature schema (IMPORTANT for deployment)
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score
)


class ModelTrainer:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42
        )

    def train(self, X: pd.DataFrame, y: pd.Series):
        """
        Train model and evaluate performance
        """

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # Train model
        self.model.fit(X_train, y_train)

        # Predictions
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        # Evaluation
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        print("\n📊 MODEL PERFORMANCE")
        print("=" * 40)
        print(f"Accuracy   : {accuracy:.4f}")
        print(f"ROC-AUC    : {roc_auc:.4f}")
        print("\nClassification Report:\n")
        print(classification_report(y_test, y_pred))

        return self.model

    def save_model(self, X: pd.DataFrame, filepath: str = "model.pkl"):
        """
        Save model + feature schema (CRITICAL FIX)
        """

        model_data = {
            "model": self.model,
            "features": X.columns.tolist()
        }

        joblib.dump(model_data, filepath)

        print(f"\n✅ Model and feature schema saved at: {filepath}")