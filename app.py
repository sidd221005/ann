import tensorflow as tf 
import streamlit as st
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder  
import pickle
import numpy as np
import pandas as pd

#load the trained model and the label encoder, scaler, and onehotencoder
model=load_model('my_model.h5')


with open('label_encoder_gender.pkl','rb') as f:
    label_encoder_gender=pickle.load(f)

with open('sclaer.pkl','rb') as f:
    scaler=pickle.load(f)

with open('onehotencoder_geography.pkl','rb') as f:
    onehotencoder_geography=pickle.load(f)


#customer churn prediction
st.title('Customer Churn Prediction')

# Get user input
credit_score = st.number_input('Credit Score')
age = st.slider('Age', 18, 92)
tenure = st.slider('Tenure', 0, 10)
balance = st.number_input('Balance')
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.checkbox('Has Credit Card')
is_active_member = st.checkbox('Is Active Member')
estimated_salary = st.number_input('Estimated Salary')
geography = st.selectbox('Geography', onehotencoder_geography.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)

#prepare the input data for prediction
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [1 if has_cr_card else 0],
    'IsActiveMember': [1 if is_active_member else 0],
    'EstimatedSalary': [estimated_salary],
    'Geography': [geography],
    'Gender': [gender]
})



geo_encoded = onehotencoder_geography.transform(
    pd.DataFrame({'Geography': [geography]})
).toarray()

geo_df = pd.DataFrame(
    geo_encoded,
    columns=onehotencoder_geography.get_feature_names_out(['Geography'])
)

input_data['Gender'] = label_encoder_gender.transform(input_data['Gender'])
input_data = pd.concat([input_data.drop(columns=['Geography']), geo_df], axis=1)
input_data = input_data[scaler.feature_names_in_]

input_data_scaled = scaler.transform(input_data)


prediction = model.predict(input_data_scaled)
probab=prediction[0][0]



if probab>0.5:
    st.success("The customer is likely to churn.")
else:
    st.info("The customer is not likely to churn.")

st.caption("Churn probability: {:.2f}%".format(probab * 100))

