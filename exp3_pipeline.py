
import os
import joblib
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class DataPipeline:

    def __init__(self, artifact_dir="artifacts"):
        self.artifact_dir = artifact_dir
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
        os.makedirs(artifact_dir, exist_ok=True)

    def extract(self):
        data = load_iris(as_frame=True)
        df = data.frame
        print("[EXTRACT] Dataset loaded:", df.shape)
        return df

    def validate(self, df):
        missing = int(df.isnull().sum().sum())
        assert missing == 0, "Missing values detected!"
        assert "target" in df.columns, "Target column missing!"
        print("[VALIDATE] No missing values. Target present.")
        return df

    def transform(self, df):
        X = df.drop(columns=["target"])
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print("[TRANSFORM] Standard scaling completed.")
        return X_train_scaled, X_test_scaled, y_train, y_test

    def train(self, X_train, X_test, y_train, y_test):
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        print("[TRAIN] Model training completed.")
        print("Accuracy:", round(acc, 3))
        print("Classification Report:")
        print(classification_report(y_test, y_pred))

    def persist(self):
        model_path = os.path.join(self.artifact_dir, "model.pkl")
        scaler_path = os.path.join(self.artifact_dir, "scaler.pkl")

        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

        print("[PERSIST] Model saved:", model_path)
        print("[PERSIST] Scaler saved:", scaler_path)

    def run(self):
        print("=== Automated Pipeline Started ===")

        df = self.extract()
        df = self.validate(df)

        X_train, X_test, y_train, y_test = self.transform(df)

        self.train(X_train, X_test, y_train, y_test)
        self.persist()

        print("=== Pipeline Completed Successfully ===")


if __name__ == "__main__":
    pipeline = DataPipeline()
    pipeline.run()
