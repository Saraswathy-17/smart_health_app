# super_smart_health_dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import plotly.graph_objects as go
import time

# ===== Multilingual Support =====
lang_dict = {
    'English': {'title':'Smart Health Dashboard','patient':'Patient','select_patient':'Select Patient',
                'risk':'Hepatitis-A Risk','alert':'🚨 HIGH RISK!','vitals':'Vitals','symptoms':'Symptoms',
                'ml_prediction':'ML Prediction','details':'Patient Details','gauge':'Risk Gauge',
                'trend':'Vitals Trend'},
    'Tamil': {'title':'ஸ்மார்ட் ஹெல்த் டாஷ்போர்டு','patient':'நோயாளி','select_patient':'நோயாளியைத் தேர்ந்தெடு',
              'risk':'ஹெபட்டிடிஸ்-ஏ அபாயம்','alert':'🚨 உயர் அபாயம்!','vitals':'விடல்ஸ்','symptoms':'அறிகுறிகள்',
              'ml_prediction':'எம்எல் முன்னறிவு','details':'நோயாளி விவரங்கள்','gauge':'அபாய அளவு','trend':'விடல்ஸ் டிரெண்ட்'},
    'Telugu': {'title':'స్మార్ట్ హెల్త్ డ్యాష్‌బోర్డ్','patient':'రోగి','select_patient':'రోగిని ఎంచుకోండి',
               'risk':'హెపటైటిస్-ఏ ప్రమాదం','alert':'🚨 హై రిస్క్!','vitals':'విటల్స్','symptoms':'లక్షణాలు',
               'ml_prediction':'ఎం.ఎల్ ముందస్తు','details':'రోగి వివరాలు','gauge':'రిస్క్ గేజ్','trend':'విటల్స్ ట్రెండ్'},
    'Kannada': {'title':'ಸ್ಮಾರ್ಟ್ ಹೆಲ್ತ್ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್','patient':'ರೋಗಿ','select_patient':'ರೋಗಿಯನ್ನು ಆಯ್ಕೆಮಾಡಿ',
                'risk':'ಹೆಪಟಿಟಿಸ್-ಎ ಅಪಾಯ','alert':'🚨 ಹೆಚ್ಚು ಅಪಾಯ!','vitals':'ವಿಟಲ್ಸ್','symptoms':'ಲಕ್ಷಣಗಳು',
                'ml_prediction':'ಎಂಎಲ್ ಮುನ್ನಡೆ','details':'ರೋಗಿ ವಿವರಗಳು','gauge':'ಅಪಾಯ ಗೇಜ್','trend':'ವಿಟಲ್ಸ್ ಟ್ರೆಂಡ್'},
    'Malayalam': {'title':'സ്മാർട്ട് ഹെൽത്ത് ഡാഷ്‌ബോർഡ്','patient':'രോഗി','select_patient':'രോഗിയെ തിരഞ്ഞെടുക്കുക',
                  'risk':'ഹെപ്പറ്റൈറ്റിസ്-എ റിസ്‌ക്','alert':'🚨 ഉയർന്ന അപകടം!','vitals':'വൈറ്റൽസ്','symptoms':'ലക്ഷണങ്ങൾ',
                  'ml_prediction':'എംഎൽ പ്രവചനം','details':'രോഗി വിശദാംശങ്ങൾ','gauge':'റിസ്ക് ഗേജ്','trend':'വൈറ്റൽസ് ട്രെൻഡ്'}
}

lang = st.sidebar.selectbox("Language", list(lang_dict.keys()))
text = lang_dict[lang]

st.set_page_config(page_title=text['title'], layout="wide")
st.title(text['title'])

# ===== Simulate Patients =====
num_patients = 5000
np.random.seed(42)
patients = pd.DataFrame({
    'Patient_ID':[f'P{i+1:04d}' for i in range(num_patients)],
    'Age':np.random.randint(1,80,num_patients),
    'Gender':np.random.choice(['Male','Female'],num_patients),
    'Body_Temperature':np.round(np.random.uniform(36,40,num_patients),1),
    'Heart_Rate':np.random.randint(60,110,num_patients),
    'SpO2':np.random.randint(90,100,num_patients),
    'Fever':np.random.randint(0,2,num_patients),
    'Fatigue':np.random.randint(0,2,num_patients),
    'Abdominal_Pain':np.random.randint(0,2,num_patients),
    'Loss_of_Appetite':np.random.randint(0,2,num_patients),
    'Nausea':np.random.randint(0,2,num_patients),
    'Vomiting':np.random.randint(0,2,num_patients),
    'Dark_Urine':np.random.randint(0,2,num_patients),
    'Jaundice':np.random.randint(0,2,num_patients),
    'Hepatitis_A_Status':np.random.randint(0,2,num_patients)
})

# ===== Train ML Model =====
features = patients.drop(columns=['Patient_ID','Hepatitis_A_Status','Gender'])
target = patients['Hepatitis_A_Status']
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(features,target)

# ===== Select Patient =====
patient_id = st.sidebar.selectbox(text['select_patient'], patients['Patient_ID'])
patient_index = patients[patients['Patient_ID']==patient_id].index[0]

# ===== Tabs =====
tab1, tab2, tab3, tab4 = st.tabs([text['details'], text['symptoms'], text['gauge'], text['trend']])

# ===== Tab 1: Patient Details & Vitals =====
with tab1:
    st.subheader(text['vitals'])
    st.write(f"ID: {patient_id}")
    st.write(f"Age: {patients.at[patient_index,'Age']}")
    st.write(f"Gender: {patients.at[patient_index,'Gender']}")
    
    # Dynamic vitals
    patients.at[patient_index,'Body_Temperature'] = np.round(np.random.uniform(36,40),1)
    patients.at[patient_index,'Heart_Rate'] = np.random.randint(60,110)
    patients.at[patient_index,'SpO2'] = np.random.randint(90,100)
    
    st.write(f"Temperature: {patients.at[patient_index,'Body_Temperature']} °C")
    st.write(f"Heart Rate: {patients.at[patient_index,'Heart_Rate']} bpm")
    st.write(f"SpO2: {patients.at[patient_index,'SpO2']}%")
    
    # ML Prediction
    patient_features = patients.loc[patient_index].drop(['Patient_ID','Hepatitis_A_Status','Gender']).values.reshape(1,-1)
    pred = model.predict(patient_features)[0]
    risk_label = 'High Risk' if pred==1 else 'Low Risk'
    st.subheader(text['ml_prediction'])
    st.write(risk_label)
    if pred==1:
        st.warning(text['alert'])
    else:
        st.success("✅ Low Risk")

# ===== Tab 2: Symptoms Radar =====
with tab2:
    st.subheader(text['symptoms'])
    symptom_cols = ['Fever','Fatigue','Abdominal_Pain','Loss_of_Appetite','Nausea','Vomiting','Dark_Urine','Jaundice']
    values = patients.loc[patient_index,symptom_cols].values.flatten()
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=values, theta=symptom_cols, fill='toself', name='Symptoms'))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ===== Tab 3: Risk Gauge =====
with tab3:
    st.subheader(text['gauge'])
    risk_value = int(pred*100)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_value,
        title={'text': "Hepatitis-A Risk"},
        gauge={'axis': {'range': [0,100]},
               'bar': {'color': "red" if pred==1 else "green"}}))
    st.plotly_chart(fig_gauge)

# ===== Tab 4: Vitals Trend =====
with tab4:
    st.subheader(text['trend'])
    trend_length = 10
    temp_trend = np.round(np.random.uniform(36,40,trend_length),1)
    hr_trend = np.random.randint(60,110,trend_length)
    spo2_trend = np.random.randint(90,100,trend_length)
    time_index = list(range(trend_length))
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=time_index, y=temp_trend, mode='lines+markers', name='Temperature °C'))
    fig_trend.add_trace(go.Scatter(x=time_index, y=hr_trend, mode='lines+markers', name='Heart Rate bpm'))
    fig_trend.add_trace(go.Scatter(x=time_index, y=spo2_trend, mode='lines+markers', name='SpO2 %'))
    fig_trend.update_layout(xaxis_title='Time', yaxis_title='Values', legend_title='Vitals')
    st.plotly_chart(fig_trend)
