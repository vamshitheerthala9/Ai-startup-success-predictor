"""
Model pipeline for the AI Startup Success Predictor.

Trains a Random Forest classifier (the stronger of the two models compared
in the original analysis) to predict startup `status`
(acquired / closed / ipo / operating) from company-level features.

Handles class imbalance via balanced class weighting (the notebook version
used repeated balanced sub-sampling; here we use `class_weight="balanced"`
for a single fast-to-serialize model appropriate for a deployed app).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

NUMERIC_FEATURES = [
    "age",
    "investment_rounds",
    "invested_companies",
    "funding_rounds",
    "milestones",
    "relationships",
    "num_acquisitions_made",
    "num_products",
    "log_fund_tot",
    "person_financed",
    "startup_financed",
    "fin_org_financed",
]

CATEGORICAL_FEATURES = [
    "macro_sector",
    "macro_area",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "status"
CLASS_LABELS = ["acquired", "closed", "ipo", "operating"]


@dataclass
class TrainedArtifacts:
    pipeline: Pipeline
    label_encoder: LabelEncoder
    metrics: dict = field(default_factory=dict)
    feature_names: list = field(default_factory=list)


def build_pipeline(n_estimators=150, random_state=42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", clf),
    ])
    return pipeline


def train_and_evaluate(df: pd.DataFrame, test_size=0.2, random_state=42) -> TrainedArtifacts:
    X = df[ALL_FEATURES].copy()
    y_raw = df[TARGET].copy()

    label_encoder = LabelEncoder()
    label_encoder.fit(CLASS_LABELS)
    y = label_encoder.transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc_ovr": roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=label_encoder.classes_, zero_division=0
        ),
    }

    feature_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())

    return TrainedArtifacts(
        pipeline=pipeline,
        label_encoder=label_encoder,
        metrics=metrics,
        feature_names=feature_names,
    )


def get_feature_importances(artifacts: TrainedArtifacts) -> pd.DataFrame:
    model = artifacts.pipeline.named_steps["model"]
    importances = model.feature_importances_
    df = pd.DataFrame({
        "feature": artifacts.feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def predict_single(pipeline: Pipeline, label_encoder: LabelEncoder, record: dict) -> dict:
    """Predict status probabilities for a single startup record (a dict of
    the ALL_FEATURES keys). Returns predicted class + probability per class.
    """
    row = pd.DataFrame([record])[ALL_FEATURES]
    proba = pipeline.predict_proba(row)[0]
    classes = label_encoder.classes_
    result = {cls: float(p) for cls, p in zip(classes, proba)}
    predicted = classes[int(np.argmax(proba))]
    return {"predicted_status": predicted, "probabilities": result}
