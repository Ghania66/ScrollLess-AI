
# ml_engine.py

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MODEL_DIR = Path("data/models")
MODEL_PATH = MODEL_DIR / "distraction_model.joblib"

NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "duration_sec",
    "reopen_count_30m",
]

CATEGORICAL_FEATURES = [
    "category",
    "user_current_goal",
]

FEATURE_COLUMNS = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

TARGET_COLUMN = "is_distracted"


def prepare_features(df):

    """
    Extract and validate the model features.
    """

    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df.copy()

    # Extract time features if not already present.
    if "timestamp" in data.columns:

        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

        if "hour" not in data.columns:
            data["hour"] = data["timestamp"].dt.hour

        if "day_of_week" not in data.columns:
            data["day_of_week"] = (
                data["timestamp"].dt.dayofweek
            )

    X = data[FEATURE_COLUMNS].copy()

    y = pd.to_numeric(
        data[TARGET_COLUMN],
        errors="coerce"
    )

    X["hour"] = pd.to_numeric(
        X["hour"], errors="coerce"
    )

    X["day_of_week"] = pd.to_numeric(
        X["day_of_week"], errors="coerce"
    )

    X["duration_sec"] = pd.to_numeric(
        X["duration_sec"], errors="coerce"
    )

    X["reopen_count_30m"] = pd.to_numeric(
        X["reopen_count_30m"],
        errors="coerce"
    )

    valid = y.isin([0, 1])

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    if len(X) < 20:
        raise ValueError(
            "At least 20 valid records are required."
        )

    if y.nunique() < 2:
        raise ValueError(
            "Training data must contain both classes."
        )

    return X, y


def build_model():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])

    return model


def train_model(df):

    X, y = prepare_features(df)

    # Stratified split preserves class proportions.
    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    model = build_model()

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    metrics = {
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "classification_report": report,
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
    }

    return model, metrics


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Train the model first."
        )

    return joblib.load(MODEL_PATH)


def get_risk_label(probability):

    if probability >= 0.70:
        return "High"

    if probability >= 0.40:
        return "Moderate"

    return "Low"


def predict_distraction_risk(
    app_name,
    category,
    duration_sec,
    reopen_count_30m,
    user_current_goal,
    timestamp=None,
    model=None
):
    """
    Predict distraction probability for one usage event.

    Returns:
        probability, risk_level, feature_input
    """

    if model is None:
        model = load_model()

    timestamp = (
        pd.Timestamp.now()
        if timestamp is None
        else pd.Timestamp(timestamp)
    )

    row = pd.DataFrame([{
        "hour": timestamp.hour,
        "day_of_week": timestamp.dayofweek,
        "duration_sec": duration_sec,
        "reopen_count_30m": reopen_count_30m,
        "category": category,
        "user_current_goal": user_current_goal,
    }])

    probability = float(
        model.predict_proba(row)[0][1]
    )

    probability = float(
        np.clip(probability, 0, 1)
    )

    return {
        "probability": probability,
        "risk_level": get_risk_label(
            probability
        ),
        "app_name": app_name,
        "features": row.to_dict(
            orient="records"
        )[0]
    }


def get_feature_importance(model):

    preprocessing = model.named_steps[
        "preprocessing"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    names = preprocessing.get_feature_names_out()

    importance = classifier.feature_importances_

    result = pd.DataFrame({
        "feature": names,
        "importance": importance
    })

    return result.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)


if __name__ == "__main__":

    from simulator import load_or_generate_data

    df = load_or_generate_data()

    model, metrics = train_model(df)

    print("\nModel training completed!")

    print("Accuracy:", round(
        metrics["accuracy"], 4
    ))

    print("F1-score:", round(
        metrics["f1_score"], 4
    ))

    print("\nClassification report:")
    print(metrics["classification_report"])

    result = predict_distraction_risk(
        app_name="Instagram",
        category="Social Media",
        duration_sec=900,
        reopen_count_30m=8,
        user_current_goal="Studying Python",
        model=model
    )

    print("\nExample prediction:")
    print(result)

    print("\nTop important features:")
    print(get_feature_importance(model).head(10))



def predict_risk(model, app_name, category, hour,
                 duration_sec, reopens, goal):

    import pandas as pd

    # Get the current day of the week
    day_of_week = pd.Timestamp.now().dayofweek

    # Prepare all six features used during model training
    sample = pd.DataFrame([{
        "hour": hour,
        "day_of_week": day_of_week,
        "duration_sec": duration_sec,
        "reopen_count_30m": reopens,
        "category": category,
        "user_current_goal": goal
    }])

    probability = model.predict_proba(sample)[0][1]

    if probability >= 0.70:
        level = "High"

    elif probability >= 0.40:
        level = "Moderate"

    else:
        level = "Low"

    return float(probability), level
