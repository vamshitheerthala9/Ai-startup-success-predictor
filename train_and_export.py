"""
Trains the final Random Forest model on the (synthetic) startup dataset
and serializes the artifacts needed by app.py:

    - startup_model.pkl     -> trained sklearn Pipeline (preprocessing + RF)
    - label_encoder.pkl     -> LabelEncoder mapping class indices <-> status labels
    - feature_importances.pkl -> DataFrame of feature importances
    - metrics.pkl           -> dict of evaluation metrics from the held-out test set

Run:
    python train_and_export.py
"""

import pickle

from data_gen import generate_startup_dataset
from model_pipeline import get_feature_importances, train_and_evaluate

OUT_MODEL = "startup_model.pkl"
OUT_LABEL_ENCODER = "label_encoder.pkl"
OUT_IMPORTANCES = "feature_importances.pkl"
OUT_METRICS = "metrics.pkl"


def main():
    print("Generating dataset...")
    df = generate_startup_dataset(n=8000, seed=42)

    print("Training model...")
    artifacts = train_and_evaluate(df)

    print(f"Test accuracy:          {artifacts.metrics['accuracy']:.3f}")
    print(f"Test balanced accuracy: {artifacts.metrics['balanced_accuracy']:.3f}")
    print(f"Test F1 (macro):        {artifacts.metrics['f1_macro']:.3f}")
    print(f"Test ROC AUC (OvR):     {artifacts.metrics['roc_auc_ovr']:.3f}")

    with open(OUT_MODEL, "wb") as f:
        pickle.dump(artifacts.pipeline, f)
    print(f"Saved {OUT_MODEL}")

    with open(OUT_LABEL_ENCODER, "wb") as f:
        pickle.dump(artifacts.label_encoder, f)
    print(f"Saved {OUT_LABEL_ENCODER}")

    importances = get_feature_importances(artifacts)
    with open(OUT_IMPORTANCES, "wb") as f:
        pickle.dump(importances, f)
    print(f"Saved {OUT_IMPORTANCES}")

    with open(OUT_METRICS, "wb") as f:
        pickle.dump(artifacts.metrics, f)
    print(f"Saved {OUT_METRICS}")


if __name__ == "__main__":
    main()
