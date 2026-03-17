"""
Data Preprocessing Module
Handles cleaning, encoding, and feature engineering
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()

    def load_data(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Drop duplicates
        df.drop_duplicates(inplace=True)

        # Handle missing values
        df.fillna(method='ffill', inplace=True)

        return df

    def encode_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for col in df.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le

        return df

    def scale_features(self, X: pd.DataFrame) -> pd.DataFrame:
        X_scaled = self.scaler.fit_transform(X)
        return pd.DataFrame(X_scaled, columns=X.columns)

    def preprocess(self, df: pd.DataFrame, target_column: str):
        df = self.clean_data(df)
        df = self.encode_features(df)

        X = df.drop(columns=[target_column])
        y = df[target_column]

        X = self.scale_features(X)

        return X, y