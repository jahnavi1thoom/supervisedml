import streamlit as st
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error, r2_score


#page configuration
st.set_page_config(" Multiple Linear Regression",layout="centered")
 
#load css
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>",unsafe_allow_html=True)
load_css("styles.css")

#title
st.markdown("""
<div class="card">
            <h1> Multiple Linear Regression</h1>
            <p>Predict<b>Tip Amount </b>from <b>Total Bill </b>using Multiple Linear Regression...</p>

            
 </div>
""",unsafe_allow_html=True)


#Load data

@st.cache_data
def load_data():
    return sns.load_dataset("tips")
data=load_data()

#Dataset preview

st.markdown('<div class="card">',unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(data[["total_bill","size","tip"]].head(10))
st.markdown('</div>',unsafe_allow_html=True)

#prepare data
X=data[["total_bill","size"]]
y=data["tip"]   
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

#train model
model=LinearRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

#metric evaluation
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pred)
adj_r2=1-(1-r2)*(len(y_test)-1)/(len(y_test)-2)

#visualization
st.markdown('<div class="card">',unsafe_allow_html=True)
st.subheader("Total Bill vs Tip Amount(with multiple linear regression)")
fig, ax = plt.subplots()
ax.scatter(data["total_bill"],data["tip"],alpha=0.6)
ax.plot(data["total_bill"],model.predict(scaler.transform(X)),color='red')
ax.set_xlabel("Total Bill ($) ")
ax.set_ylabel("Tip Amount ($)")
st.pyplot(fig)
st.markdown('</div>',unsafe_allow_html=True)

#performance metrics
st.markdown('<div class="card">',unsafe_allow_html=True)
st.subheader("Model Performance")
c1,c2=st.columns(2)
c1.metric("MAE",f"{mae:.2f}")
c2.metric("RMSE",f"{rmse:.2f}")
c3,c4=st.columns(2)
c3.metric("R²",f"{r2:.3f}")
c4.metric("Adjusted R²",f"{adj_r2:.3f}")
st.markdown('</div>',unsafe_allow_html=True)

#m & c
st.markdown(f"""
            <div class="card">
            <h3>Model Interception</h3>
            <p><b>co-efficient:(Total bill):</b> {model.coef_[0]:.3f} <br>
            <b>co-efficient:(Group Size):</b> {model.coef_[1]:.3f} <br>
            <b>Intercept:</b> {model.intercept_:.3f}</p>
            <p>Tip Depends upon the <b> Bill amount</b> and <b> number of people </b>
            </p>
            </div>
           """,unsafe_allow_html=True)


#prediction
st.markdown('<div class="card">',unsafe_allow_html=True)
st.subheader("Predict Tip Amount")
bill=st.slider("Total Bill Amount ($)",float(data.total_bill.min()),float(data.total_bill.max()),30.0)
size=st.slider("Group Size",int(data["size"].min()),int(data["size"].max()),2)
input_scaled=scaler.transform([[bill,size]])
tip=model.predict(input_scaled)[0]
st.markdown(f'<div class="prediction-box">Predict Tip $ {tip:.2f}</div>',unsafe_allow_html=True)
st.markdown('</div>',unsafe_allow_html=True)

