import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------- Dataset ----------------------

data = {
    "Amount": [100, 5000, 200, 10000, 150, 7000, 300, 12000, 250, 8000,
               180, 9500, 220, 11000, 170, 6500, 280, 10500, 190, 8500],

    "Time": [10, 2, 15, 1, 20, 3, 25, 2, 18, 1,
             22, 2, 14, 1, 21, 4, 16, 2, 19, 3],

    "Transactions_Per_Day": [2, 20, 3, 25, 2, 18, 4, 30, 3, 22,
                             2, 24, 3, 28, 2, 17, 4, 27, 3, 21],

    "Fraud": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
              0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# ---------------------- Features ----------------------

X = df.drop("Fraud", axis=1)
y = df["Fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------- Model ----------------------

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

# ---------------------- Streamlit ----------------------

st.set_page_config(page_title="Credit Card Fraud Detection")

st.title("💳 Credit Card Fraud Detection")

st.write("### Enter Transaction Details")

amount = st.number_input(
    "Transaction Amount",
    min_value=0,
    max_value=100000,
    value=1000,
    step=1
)

time = st.number_input(
    "Transaction Time (Hour)",
    min_value=0,
    max_value=23,
    value=12,
    step=1
)

transactions = st.number_input(
    "Transactions Per Day",
    min_value=0,
    max_value=100,
    value=5,
    step=1
)

if st.button("Predict Fraud"):

    input_df = pd.DataFrame({
        "Amount": [amount],
        "Time": [time],
        "Transactions_Per_Day": [transactions]
    })

    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1]

    if prediction[0] == 1:
        st.error("⚠ Fraud Transaction Detected")
    else:
        st.success("✅ Genuine Transaction")

    st.write(f"Fraud Probability: {probability:.2%}")

# ---------------------- Accuracy ----------------------

st.subheader("Model Accuracy")
st.write(f"Accuracy: {accuracy:.2f}")

# ---------------------- Confusion Matrix ----------------------

st.subheader("Confusion Matrix")

cm_df = pd.DataFrame(
    cm,
    index=["Actual Genuine", "Actual Fraud"],
    columns=["Predicted Genuine", "Predicted Fraud"]
)

st.dataframe(cm_df)

fig, ax = plt.subplots()

ax.imshow(cm)

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Genuine", "Fraud"])
ax.set_yticklabels(["Genuine", "Fraud"])

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white")

st.pyplot(fig)

# ---------------------- Classification Report ----------------------

st.subheader("Classification Report")
st.text(report)

# ---------------------- Dataset ----------------------

st.subheader("Dataset")
st.dataframe(df)