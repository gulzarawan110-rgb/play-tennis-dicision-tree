import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Dataset
data = {
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain','Rain','Overcast',
                'Sunny','Sunny','Rain','Sunny','Overcast','Overcast','Rain'],
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool','Cool',
                    'Mild','Cool','Mild','Mild','Mild','Hot','Mild'],
    'Humidity': ['High','High','High','High','Normal','Normal','Normal',
                 'High','Normal','Normal','Normal','High','Normal','High'],
    'Wind': ['Weak','Strong','Weak','Weak','Weak','Strong','Strong',
             'Weak','Weak','Weak','Strong','Strong','Weak','Strong'],
    'PlayTennis': ['No','No','Yes','Yes','Yes','No','Yes',
                    'No','Yes','Yes','Yes','Yes','Yes','No']
}

df = pd.DataFrame(data)

# Encoding
le_o, le_t, le_h, le_w, le_y = LabelEncoder(), LabelEncoder(), LabelEncoder(), LabelEncoder(), LabelEncoder()

df['Outlook'] = le_o.fit_transform(df['Outlook'])
df['Temperature'] = le_t.fit_transform(df['Temperature'])
df['Humidity'] = le_h.fit_transform(df['Humidity'])
df['Wind'] = le_w.fit_transform(df['Wind'])
df['PlayTennis'] = le_y.fit_transform(df['PlayTennis'])

X = df.drop('PlayTennis', axis=1)
y = df['PlayTennis']

# Model
model = DecisionTreeClassifier(criterion="entropy")
model.fit(X, y)

# UI
st.title("🎾 Play Tennis Prediction")

outlook = st.selectbox("Outlook", ['Sunny', 'Overcast', 'Rain'])
temperature = st.selectbox("Temperature", ['Hot', 'Mild', 'Cool'])
humidity = st.selectbox("Humidity", ['High', 'Normal'])
wind = st.selectbox("Wind", ['Weak', 'Strong'])

if st.button("Predict"):
    inp = [[
        le_o.transform([outlook])[0],
        le_t.transform([temperature])[0],
        le_h.transform([humidity])[0],
        le_w.transform([wind])[0]
    ]]
    pred = model.predict(inp)
    result = le_y.inverse_transform(pred)[0]

    st.success(f"Prediction: {result}")
