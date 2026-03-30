import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# ==============================
# DATA FUNCTIONS
# ==============================
def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    return df, iris.target_names


def get_features(df):
    return [col for col in df.columns if col not in ["target", "species"]]


# ==============================
# MODEL FUNCTIONS
# ==============================
def split_data(X, y, test_size, random_state):
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def train_models(X_train, y_train):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    lr = LogisticRegression(max_iter=300, random_state=42)
    lr.fit(X_train_scaled, y_train)

    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=6,
        random_state=42
    )
    rf.fit(X_train_scaled, y_train)

    return lr, rf, scaler


def evaluate(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro"),
        "Recall": recall_score(y_true, y_pred, average="macro"),
        "F1 Score": f1_score(y_true, y_pred, average="macro"),
    }


# ==============================
# MAIN APP
# ==============================
def main():
    st.set_page_config(page_title="Iris Classifier", layout="wide")

    st.title("🌸 Iris Flower Classification App")
    st.caption("Explore, analyze, and predict Iris flower species using ML models")

    # Load data
    df, class_names = load_data()
    features = get_features(df)

    # Sidebar controls
    st.sidebar.header("⚙️ Configuration")
    test_size = st.sidebar.slider("Test Size", 0.15, 0.5, 0.25)
    random_state = st.sidebar.number_input("Random State", 0, 9999, 42)
    selected_model = st.sidebar.radio(
        "Select Model",
        ["Random Forest", "Logistic Regression"]
    )

    # Prepare data
    X = df[features]
    y = df["target"]

    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
    lr_model, rf_model, scaler = train_models(X_train, y_train)

    X_test_scaled = scaler.transform(X_test)

    lr_pred = lr_model.predict(X_test_scaled)
    rf_pred = rf_model.predict(X_test_scaled)

    lr_metrics = evaluate(y_test, lr_pred)
    rf_metrics = evaluate(y_test, rf_pred)

    # ==============================
    # TABS
    # ==============================
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data",
        "⚙️ Preprocessing",
        "📈 Visualization",
        "🔮 Prediction"
    ])

    # ==============================
    # DATA TAB
    # ==============================
    with tab1:
        st.subheader("Dataset Overview")
        st.dataframe(df, use_container_width=True)

    # ==============================
    # PREPROCESSING TAB
    # ==============================
    with tab2:
        st.subheader("Feature Scaling (Standardization)")

        before = X_train.head()
        after = pd.DataFrame(
            scaler.transform(before),
            columns=features,
            index=before.index
        )

        col1, col2 = st.columns(2)
        with col1:
            st.write("Raw Data")
            st.dataframe(before)

        with col2:
            st.write("Scaled Data")
            st.dataframe(after)

        st.subheader("Model Performance Comparison")

        metrics_df = pd.DataFrame(
            [lr_metrics, rf_metrics],
            index=["Logistic Regression", "Random Forest"]
        )

        st.dataframe(metrics_df, use_container_width=True)

    # ==============================
    # VISUALIZATION TAB
    # ==============================
    with tab3:
        st.subheader("Feature Visualization")

        fig = px.scatter(
            df,
            x="petal length (cm)",
            y="petal width (cm)",
            color="species",
            title="Petal Length vs Width"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Confusion Matrix")

        model_choice = st.selectbox(
            "Select Model",
            ["Random Forest", "Logistic Regression"]
        )

        preds = rf_pred if model_choice == "Random Forest" else lr_pred
        cm = confusion_matrix(y_test, preds)

        fig_cm = px.imshow(
            cm,
            text_auto=True,
            labels=dict(x="Predicted", y="Actual")
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("Feature Importance (Random Forest)")

        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": rf_model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        fig_imp = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h"
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # ==============================
    # PREDICTION TAB
    # ==============================
    with tab4:
        st.subheader("Predict Iris Species")

        inputs = []
        for col in features:
            val = st.slider(
                col,
                float(df[col].min()),
                float(df[col].max()),
                float(df[col].mean())
            )
            inputs.append(val)

        input_df = pd.DataFrame([inputs], columns=features)
        input_scaled = scaler.transform(input_df)

        model = rf_model if selected_model == "Random Forest" else lr_model

        if st.button("Predict"):
            pred = model.predict(input_scaled)[0]
            probs = model.predict_proba(input_scaled)[0]

            st.success(f"Predicted Species: {class_names[pred]}")

            prob_df = pd.DataFrame({
                "Species": class_names,
                "Probability": probs
            })

            st.dataframe(prob_df, use_container_width=True)

            fig = px.bar(
                prob_df,
                x="Species",
                y="Probability",
                title="Prediction Confidence"
            )
            st.plotly_chart(fig, use_container_width=True)


# ==============================
# RUN APP
# ==============================
if __name__ == "__main__":
    main() 