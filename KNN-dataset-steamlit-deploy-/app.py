import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Customer Risk Prediction System (KNN)",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------
st.title("Customer Risk Prediction System (KNN)")
st.write("This system predicts customer risk by comparing them with similar customers.")

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("credit_risk_dataset.csv")  # 👈 your dataset filename

# Handle missing values
df = df.dropna()

# Convert categorical → numerical
df["cb_person_default_on_file"] = df["cb_person_default_on_file"].map(
    {"Y": 1, "N": 0}
)

# -----------------------------
# Feature Selection
# -----------------------------
features = [
    "person_age",
    "person_income",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "cb_person_default_on_file"
]

X = df[features]
y = df["loan_status"]   # Target

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Customer Details")

age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.number_input("Annual Income", min_value=10000, step=1000)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=1000, step=1000)
loan_percent_income = st.sidebar.slider("Loan % of Income", 0.0, 1.0, 0.2)
credit_history_length = st.sidebar.slider("Credit History Length (Years)", 0, 30, 5)
default_history = st.sidebar.selectbox("Previous Default on File", ["No", "Yes"])

k_value = st.sidebar.slider("K Value (Neighbors)", 1, 15, 5)

default_val = 1 if default_history == "Yes" else 0

user_input = np.array([[age, income, loan_amount,
                        loan_percent_income,
                        credit_history_length,
                        default_val]])

# -----------------------------
# Scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
user_scaled = scaler.transform(user_input)

# -----------------------------
# Train KNN
# -----------------------------
knn = KNeighborsClassifier(n_neighbors=k_value)
knn.fit(X_scaled, y)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Customer Risk"):

    prediction = knn.predict(user_scaled)[0]
    distances, neighbors = knn.kneighbors(user_scaled)

    neighbor_data = df.iloc[neighbors[0]]
    majority_class = neighbor_data["loan_status"].mode()[0]

    # -----------------------------
    # Result Display
    # -----------------------------
    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.markdown(
            "<h2 style='color:red; text-align:center;'>🔴 High Risk Customer</h2>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<h2 style='color:green; text-align:center;'>🟢 Low Risk Customer</h2>",
            unsafe_allow_html=True
        )

    # -----------------------------
    # Nearest Neighbors Explanation
    # -----------------------------
    st.markdown("---")
    st.subheader("Nearest Neighbors Explanation")

    st.write(f"**Number of neighbors considered:** {k_value}")
    st.write(
        "**Majority class among neighbors:** "
        + ("High Risk" if majority_class == 1 else "Low Risk")
    )

    display_df = neighbor_data[features + ["loan_status"]]
    display_df["Risk Label"] = display_df["loan_status"].map(
        {1: "High Risk", 0: "Low Risk"}
    )

    st.dataframe(display_df)

    # -----------------------------
    # Business Insight
    # -----------------------------
    st.markdown("---")
    st.subheader("Business Insight")
    st.write(
        "This decision is based on similarity with nearby customers in feature space. "
        "Customers with similar income, loan burden, credit history, and default behavior "
        "tend to show similar loan risk patterns."
    )
