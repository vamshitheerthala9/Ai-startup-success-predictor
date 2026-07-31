"""
AI Startup Success Predictor — Streamlit App
=============================================

Run locally with:
    pip install -r requirements.txt
    streamlit run app.py

Loads the pre-trained model artifacts (startup_model.pkl, label_encoder.pkl,
feature_importances.pkl, metrics.pkl) produced by train_and_export.py and
serves an interactive prediction UI plus a model performance / insights tab.
"""

import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from model_pipeline import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

st.set_page_config(
    page_title="AI Startup Success Predictor",
    page_icon="🚀",
    layout="wide",
)

MACRO_SECTORS = ["digital", "technology", "other"]
MACRO_AREAS = [
    "NORTH AMERICA", "NORTH EUROPE", "WEST EUROPE", "SOUTH EUROPE",
    "MIDDLE EAST", "SOUTH ASIA", "EAST ASIA", "SOUTH AMERICA",
    "SOUTH-EAST ASIA", "OCEANIA", "NORTH ASIA (Russia)", "AFRICA",
    "CENTRAL AMERICA",
]


@st.cache_resource
def load_artifacts():
    with open("startup_model.pkl", "rb") as f:
        pipeline = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open("feature_importances.pkl", "rb") as f:
        importances = pickle.load(f)
    with open("metrics.pkl", "rb") as f:
        metrics = pickle.load(f)
    return pipeline, label_encoder, importances, metrics


def predict(pipeline, label_encoder, record: dict):
    row = pd.DataFrame([record])[ALL_FEATURES]
    proba = pipeline.predict_proba(row)[0]
    classes = label_encoder.classes_
    predicted = classes[int(np.argmax(proba))]
    return predicted, dict(zip(classes, proba))


def main():
    st.title("🚀 AI Startup Success Predictor")
    st.caption(
        "Predicts whether a startup is likely to be **acquired**, **closed (fail)**, "
        "**go public (IPO)**, or remain **operating**, based on funding, traction, "
        "and location/sector features."
    )

    try:
        pipeline, label_encoder, importances, metrics = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model artifacts not found. Run `python train_and_export.py` first "
            "to generate startup_model.pkl, label_encoder.pkl, "
            "feature_importances.pkl, and metrics.pkl in this directory."
        )
        st.stop()

    tab_predict, tab_insights, tab_about = st.tabs(
        ["🔮 Predict", "📊 Model Insights", "ℹ️ About"]
    )

    # ---------------- Predict tab ----------------
    with tab_predict:
        st.subheader("Enter startup details")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Company age (years since founding)", 0, 60, 5)
            funding_total_usd = st.number_input(
                "Total funding raised (USD)", min_value=0, value=1_000_000, step=50_000
            )
            funding_rounds = st.number_input("Number of funding rounds", 0, 20, 2)
            investment_rounds = st.number_input(
                "Number of investment rounds participated in (as investor)", 0, 50, 0
            )

        with col2:
            milestones = st.number_input("Number of milestones reached", 0, 20, 1)
            relationships = st.number_input(
                "Number of relationships with external entities", 0, 100, 4
            )
            invested_companies = st.number_input(
                "Number of companies invested in", 0, 50, 0
            )
            num_acquisitions_made = st.number_input(
                "Number of acquisitions made by this company", 0, 20, 0
            )

        with col3:
            num_products = st.number_input("Number of products launched", 0, 20, 1)
            macro_sector = st.selectbox("Market macro-sector", MACRO_SECTORS)
            macro_area = st.selectbox("Geographic macro-region", MACRO_AREAS)
            st.markdown("**Funding sources**")
            person_financed = st.checkbox("Financed by a physical person", value=True)
            startup_financed = st.checkbox("Financed by another startup", value=False)
            fin_org_financed = st.checkbox("Financed by a financial organization", value=True)

        if st.button("Predict outcome", type="primary", use_container_width=True):
            log_fund_tot = float(np.log1p(funding_total_usd))
            record = {
                "age": age,
                "investment_rounds": investment_rounds,
                "invested_companies": invested_companies,
                "funding_rounds": funding_rounds,
                "milestones": milestones,
                "relationships": relationships,
                "num_acquisitions_made": num_acquisitions_made,
                "num_products": num_products,
                "log_fund_tot": log_fund_tot,
                "person_financed": int(person_financed),
                "startup_financed": int(startup_financed),
                "fin_org_financed": int(fin_org_financed),
                "macro_sector": macro_sector,
                "macro_area": macro_area,
            }

            predicted, proba = predict(pipeline, label_encoder, record)

            st.markdown("### Result")
            emoji = {"ipo": "📈", "acquired": "🤝", "operating": "🟢", "closed": "🔴"}
            st.markdown(f"## {emoji.get(predicted, '')} Predicted status: **{predicted.upper()}**")

            proba_df = pd.DataFrame({
                "status": list(proba.keys()),
                "probability": list(proba.values()),
            }).sort_values("probability", ascending=False)

            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.dataframe(
                    proba_df.style.format({"probability": "{:.1%}"}),
                    hide_index=True, use_container_width=True,
                )
            with col_b:
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.bar(proba_df["status"], proba_df["probability"], color="#4C72B0")
                ax.set_ylabel("Probability")
                ax.set_ylim(0, 1)
                plt.xticks(rotation=20)
                st.pyplot(fig)

            st.info(
                "This prediction reflects patterns learned from historical data. "
                "It is a decision-support signal, not a guarantee — always pair it "
                "with domain judgment and up-to-date due diligence."
            )

    # ---------------- Insights tab ----------------
    with tab_insights:
        st.subheader("Model performance (held-out test set)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        m2.metric("Balanced Accuracy", f"{metrics['balanced_accuracy']:.1%}")
        m3.metric("F1 (macro)", f"{metrics['f1_macro']:.2f}")
        m4.metric("ROC AUC (OvR)", f"{metrics['roc_auc_ovr']:.2f}")

        st.markdown("#### Classification report")
        st.code(metrics["classification_report"])

        st.markdown("#### Confusion matrix")
        classes = list(pd.Categorical(["acquired", "closed", "ipo", "operating"]))
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=[f"true_{c}" for c in ["acquired", "closed", "ipo", "operating"]],
            columns=[f"pred_{c}" for c in ["acquired", "closed", "ipo", "operating"]],
        )
        st.dataframe(cm_df, use_container_width=True)

        st.subheader("Feature importance")
        top_n = st.slider("Number of features to show", 5, len(importances), 15)
        top_importances = importances.head(top_n).iloc[::-1]
        fig2, ax2 = plt.subplots(figsize=(7, max(3, top_n * 0.3)))
        ax2.barh(top_importances["feature"], top_importances["importance"], color="#DD8452")
        ax2.set_xlabel("Importance (mean decrease in impurity)")
        st.pyplot(fig2)

    # ---------------- About tab ----------------
    with tab_about:
        st.markdown(
            """
### About this app

This app predicts the likely status of a startup — **acquired**, **closed**,
**IPO**, or **operating** — using a Random Forest classifier trained on
company-level features: funding history, milestones, external relationships,
founding age, market sector, and geographic region.

**Feature drivers** (informed by prior exploratory analysis of startup
outcome data): total funding raised, company age, number of relationships
with external entities, milestones achieved, and number of funding rounds
are consistently the strongest predictors of outcome.

**Important caveats**
- The bundled model is trained on **synthetic data** generated to reflect
  patterns described in an exploratory analysis of historical startup
  data (funding, milestones, relationships, geography, sector). Swap in
  your own labeled dataset (see `data_gen.py` / `model_pipeline.py`) for
  production use.
- Class imbalance: most startups remain "operating," so overall accuracy
  is dominated by that class — check balanced accuracy and per-class
  recall (Model Insights tab) for a fuller picture.
- This tool is for exploratory / decision-support purposes only. It does
  not constitute investment advice.

See `references.txt` for data source notes, methodology references, and
library citations.
            """
        )


if __name__ == "__main__":
    main()
