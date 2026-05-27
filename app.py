import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

# Load model
with open("models/rf_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load dataset
data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target

# Features
x = df.drop("target", axis=1)
y = df["target"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale
x_test_scaled = scaler.transform(x_test)

# Predictions
y_pred = model.predict(x_test_scaled)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Page config
st.set_page_config(
    page_title="Random Forest Classifier",
    layout="centered"
)

# Title
st.title("Random Forest Classifier - Breast Cancer Prediction")

# Performance
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("Accuracy", f"{accuracy:.3f}")
c2.metric("Precision", f"{precision:.3f}")

c3, c4 = st.columns(2)
c3.metric("Recall", f"{recall:.3f}")
c4.metric("F1 Score", f"{f1:.3f}")

# Hyperparameters
st.subheader("Model Hyperparameters")

h1, h2 = st.columns(2)
h1.metric("Estimators", "200")
h2.metric("Max Depth", "8")

h3, h4 = st.columns(2)
h3.metric("Min Samples Split", "5")
h4.metric("Min Samples Leaf", "2")

# Confusion Matrix
st.subheader("Confusion Matrix")

fig_cm, ax_cm = plt.subplots()

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Malignant", "Benign"]
)

disp.plot(ax=ax_cm)

st.pyplot(fig_cm)

# Feature Importance
st.subheader("Top 10 Feature Importance")

feature_importance = pd.DataFrame({
    "Feature": x.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

fig_imp, ax_imp = plt.subplots()

ax_imp.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax_imp.invert_yaxis()
ax_imp.set_xlabel("Importance Score")

st.pyplot(fig_imp)

# Random Forest Tree
st.subheader("Random Forest Tree Visualization")

fig_tree, ax_tree = plt.subplots(figsize=(20, 10))

plot_tree(
    model.estimators_[0],
    feature_names=x.columns,
    class_names=["Malignant", "Benign"],
    filled=True,
    rounded=True,
    max_depth=3
)

st.pyplot(fig_tree)

# Actual vs Predicted
st.subheader("Actual vs Predicted")

fig_ap, ax_ap = plt.subplots()

ax_ap.scatter(
    range(len(y_test)),
    y_test,
    label="Actual",
    alpha=0.6
)

ax_ap.scatter(
    range(len(y_pred)),
    y_pred,
    label="Predicted",
    alpha=0.6
)

ax_ap.legend()
ax_ap.set_xlabel("Samples")
ax_ap.set_ylabel("Class")

st.pyplot(fig_ap)

# Input
st.subheader("Enter Tumor Details")

mean_radius = st.slider("Mean Radius", 5.0, 30.0, 14.0)
mean_texture = st.slider("Mean Texture", 5.0, 40.0, 20.0)
mean_perimeter = st.slider("Mean Perimeter", 40.0, 200.0, 90.0)
mean_area = st.slider("Mean Area", 100.0, 2500.0, 600.0)

input_data = pd.DataFrame([x.mean()])

input_data["mean radius"] = mean_radius
input_data["mean texture"] = mean_texture
input_data["mean perimeter"] = mean_perimeter
input_data["mean area"] = mean_area

if st.button("Predict"):

    scaled_input = scaler.transform(input_data)

    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0]

    if prediction == 0:
        st.error("Malignant Tumor Detected")
    else:
        st.success("Benign Tumor Detected")

    st.subheader("Prediction Probability")

    fig_prob, ax_prob = plt.subplots()

    ax_prob.bar(
        ["Malignant", "Benign"],
        probability
    )

    st.pyplot(fig_prob)