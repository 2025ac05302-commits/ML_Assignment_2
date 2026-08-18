import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="ML Classification Model Comparison",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("Machine Learning Classification Models")

st.write(
    "This application demonstrates and evaluates five classification "
    "models using the Breast Cancer Wisconsin Diagnostic dataset."
)


# --------------------------------------------------
# Model Files
# --------------------------------------------------

model_files = {
    "Logistic Regression": "model/logistic_regression.joblib",
    "Decision Tree": "model/decision_tree.joblib",
    "K-Nearest Neighbors": "model/knn.joblib",
    "Naive Bayes": "model/naive_bayes.joblib",
    "Random Forest (Ensemble)": "model/random_forest.joblib"
}


# --------------------------------------------------
# Model Selection
# --------------------------------------------------

st.sidebar.header("Model Selection")

selected_model = st.sidebar.selectbox(
    "Select a classification model",
    list(model_files.keys())
)


# --------------------------------------------------
# Test Data Upload
# --------------------------------------------------

st.subheader("Upload Test Data")

uploaded_file = st.file_uploader(
    "Upload test_data.csv",
    type=["csv"]
)


if uploaded_file is None:

    st.info(
        "Please upload test_data.csv to evaluate the classification models."
    )

    st.stop()


# --------------------------------------------------
# Load Test Data
# --------------------------------------------------

data = pd.read_csv(uploaded_file)

st.subheader("Test Data Preview")

st.dataframe(data.head())


# --------------------------------------------------
# Validate Target
# --------------------------------------------------

target_column = "diagnosis"

if target_column not in data.columns:

    st.error(
        "Invalid test data. The CSV must contain the 'diagnosis' column."
    )

    st.stop()


# --------------------------------------------------
# Prepare Features and Target
# --------------------------------------------------

X = data.drop(
    columns=[
        target_column,
        "id",
        "Unnamed: 32"
    ],
    errors="ignore"
)

y = data[target_column].map({
    "B": 0,
    "M": 1
})


# --------------------------------------------------
# Evaluate All Models
# --------------------------------------------------

results = {}

for model_name, model_path in model_files.items():

    model = joblib.load(model_path)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results[model_name] = {
        "Accuracy": accuracy_score(
            y,
            predictions
        ),

        "AUC": roc_auc_score(
            y,
            probabilities
        ),

        "Precision": precision_score(
            y,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y,
            predictions,
            zero_division=0
        ),

        "MCC": matthews_corrcoef(
            y,
            predictions
        )
    }


# --------------------------------------------------
# Model Comparison
# --------------------------------------------------

st.subheader("Model Performance Comparison")

comparison_df = pd.DataFrame(results).T

comparison_df.index.name = "ML Model Name"

st.dataframe(
    comparison_df.round(4),
    use_container_width=True
)


# --------------------------------------------------
# Selected Model Details
# --------------------------------------------------

st.subheader(
    f"{selected_model} - Evaluation Metrics"
)

selected_model_object = joblib.load(
    model_files[selected_model]
)

predictions = selected_model_object.predict(X)

probabilities = selected_model_object.predict_proba(X)[:, 1]


accuracy = accuracy_score(
    y,
    predictions
)

auc = roc_auc_score(
    y,
    probabilities
)

precision = precision_score(
    y,
    predictions,
    zero_division=0
)

recall = recall_score(
    y,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y,
    predictions,
    zero_division=0
)

mcc = matthews_corrcoef(
    y,
    predictions
)


# --------------------------------------------------
# Metric Display
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Accuracy",
    f"{accuracy:.4f}"
)

col2.metric(
    "AUC",
    f"{auc:.4f}"
)

col3.metric(
    "Precision",
    f"{precision:.4f}"
)


col4, col5, col6 = st.columns(3)

col4.metric(
    "Recall",
    f"{recall:.4f}"
)

col5.metric(
    "F1 Score",
    f"{f1:.4f}"
)

col6.metric(
    "MCC",
    f"{mcc:.4f}"
)


# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y,
    predictions
)

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)


# --------------------------------------------------
# Classification Report
# --------------------------------------------------

st.subheader("Classification Report")

report = classification_report(
    y,
    predictions,
    target_names=["Benign", "Malignant"],
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(
    report_df.round(4),
    use_container_width=True
)