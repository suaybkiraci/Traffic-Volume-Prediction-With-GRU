import streamlit as st
import requests

st.title("Traffic Volume Prediction App")
st.markdown("""
This app predicts traffic volume based on the last 24 hours of weather and time data using a GRU model served via FastAPI.
default values are provided for demonstration. if you have your own data, you can input it below. 
""")

sequence_input = []

# form block for user input
with st.form('manual_input_form'):
    st.subheader("input data of 24 hours")

    # collect 24 time steps of input
    for i in range(24):
        st.markdown(f"** Hour {i+1}**")
        col1,col2,col3,col4,col5,col6,col7 = st.columns(7)

        temp = col1.number_input('Temp (K)', value=300.0, min_value=270.0, max_value=330.0, step=0.1, key=f'temp_{i}')
        rain = col2.number_input('Rain (mm)', value=0.0, min_value=0.0, max_value=100.0, step=0.1, key=f'rain_{i}')
        snow = col3.number_input('Snow (mm)', value=0.0, min_value=0.0, max_value=100.0, step=0.1, key=f'snow_{i}')
        clouds = col4.slider('Clouds (%)', min_value=0, max_value=100, value=40, key=f'clouds_{i}')
        hour = i 
        day_of_week = col6.selectbox('Day', options=list(range(7)), index=1, key=f'day_{i}')
        month = col7.selectbox('Month', options=list(range(1,13)), index=5, key=f'month_{i}')

        sequence_input.append([temp, rain, snow, clouds, hour, day_of_week, month])

    submitted = st.form_submit_button("Predict Traffic Volume")

if submitted:
    try: 
        API_URL = "http://localhost:8000/predict"

        response = requests.post(API_URL, json={"seq": sequence_input})
        if response.status_code ==200:
            result= response.json()
            predicted_volume = result['predicted_traffic_volume']
            st.success(f"Predicted Traffic Volume: {int(predicted_volume)} vehicle/hour")
        else:
            st.error(f"API Error: {response.status_code}")
            st.text(response.text)
    except Exception as e:
        st.error(f"Error: {e}")