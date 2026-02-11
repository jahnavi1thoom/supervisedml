import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Page Configuration
st.set_page_config("Multiple Linear Regression - Salary Prediction", layout="centered")

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")


# Title Card
st.markdown("""
<div class="card">
    <h1>Salary Prediction Multiple Linear Regression</h1>
    <p>Predict <b>Employee Salary</b> using <b>Years of Experience</b> and <b>Job Title</b></p>
</div>
""", unsafe_allow_html=True)


# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv("Salary_data.csv")

data = load_data()

# -------- Handle Missing Values --------
data["Years of Experience"] = pd.to_numeric(data["Years of Experience"], errors="coerce")
data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
data["Salary"] = pd.to_numeric(data["Salary"], errors="coerce")

data = data.dropna(subset=["Years of Experience", "Age", "Salary"])

# Dataset Preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(data[["Years of Experience", "Age", "Salary"]].head(10))
st.markdown('</div>', unsafe_allow_html=True)


# -------- Prepare Data --------
data = data.dropna(subset=["Years of Experience", "Job Title", "Salary"])

X = data[["Years of Experience", "Job Title"]]
y = data["Salary"]

# Categorical + Numeric handling
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Job Title"])
    ],
    remainder="passthrough"   # keeps Years of Experience
)

# Build Pipeline
model = Pipeline(steps=[
    ("prep", preprocess),
    ("reg", LinearRegression())
])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



# Train
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------- Metrics --------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
k =  X_test.shape[1]
n = len(y_test)
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)


# -------- Visualization --------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Experience vs Salary (Regression Visualization)")

fig, ax = plt.subplots()

ax.scatter(data["Years of Experience"], data["Salary"], alpha=0.6)
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary")

# Create regression line prediction using a common job
common_job = data["Job Title"].mode()[0]

exp_range = np.linspace(
    data["Years of Experience"].min(),
    data["Years of Experience"].max(),
    100
)

plot_df = pd.DataFrame({
    "Years of Experience": exp_range,
    "Job Title": [common_job] * 100
})

salary_line = model.predict(plot_df)

ax.plot(exp_range, salary_line, color="red")

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)


# -------- Performance Metrics UI --------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")
c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")
c3, c4 = st.columns(2)
c3.metric("R²", f"{r2:.3f}")
c4.metric("Adjusted R²", f"{adj_r2:.3f}")
st.markdown('</div>', unsafe_allow_html=True)


# -------- Model Coefficients (Pipeline Safe) --------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Interpretation")

prep = model.named_steps["prep"]
reg = model.named_steps["reg"]

# get feature names after encoding
feature_names = prep.get_feature_names_out()
coefficients = reg.coef_

# Create dataframe SAFELY (not inside f-string!)
coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
}).sort_values(by="Coefficient", ascending=False)

# Experience coefficient
exp_coef = coef_df[coef_df["Feature"].str.contains("Years of Experience")]["Coefficient"].values[0]

st.write(f"**Experience Effect (Coefficient):** {exp_coef:.3f}")
st.write("**Top Influential Factors**")
st.dataframe(coef_df.head(10))

st.markdown('</div>', unsafe_allow_html=True)



# -------- Prediction --------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Employee Salary")

exp = st.slider(
    "Years of Experience",
    int(data["Years of Experience"].min()),
    int(data["Years of Experience"].max()),
    2
)

job = st.selectbox("Select Job Title", sorted(data["Job Title"].unique()))

input_df = pd.DataFrame([[exp, job]], columns=["Years of Experience", "Job Title"])

salary = model.predict(input_df)[0]

st.markdown(
    f'<div class="prediction-box">Estimated Salary: $ {salary:,.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)



