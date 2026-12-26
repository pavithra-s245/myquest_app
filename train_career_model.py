"""
Prototype ML Training Script — Student Skill Analysis & Career Intelligence.

IMPORTANT: This script uses a clearly documented illustrative prototype dataset
(`dataset_sample.csv`). Do NOT treat metrics on synthetic/prototype rows as
real-world validated placement accuracy. Replace `dataset_sample.csv` with
anonymized alumni outcome records before production deployment.

Usage:
    pip install pandas scikit-learn joblib
    python train_career_model.py
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

NUMERIC_FEATURES = [
    "cgpa",
    "technical_score",
    "soft_score",
    "activity_score",
    "assessment_score",
    "coding_interest",
    "design_interest",
    "analytics_interest",
    "people_interest",
]

def main():
    df = pd.read_csv("dataset_sample.csv")
    X = df[NUMERIC_FEATURES]
    y_raw = df["career"]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), NUMERIC_FEATURES)],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=10,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    # Note: Small prototype CSV fits full dataset for demo artifact export.
    # For real multi-hundred-row datasets, enable stratified train/test split:
    if len(df) >= 60:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        print("Held-out Prototype Evaluation Report:")
        print(classification_report(y_test, preds, target_names=label_encoder.classes_, zero_division=0))
    else:
        pipeline.fit(X, y)
        print("Prototype notice: dataset has <60 rows; fitted full prototype artifact.")

    joblib.dump({"pipeline": pipeline, "label_encoder": label_encoder}, "career_model.joblib")
    print("Saved model bundle to career_model.joblib")

if __name__ == "__main__":
    main()
