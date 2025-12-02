"""
Traffic Volume Estimation with GRU (Gated Recurrent Unit) 

Problem definition: Estimating traffic volume based on historical traffic data using GRU neural networks.

Data:https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
    -2012-2018
    -Hourly data
    -48000 samples
    -target variable: traffic volume
    -features: date_time, holiday, temperature, rain-snow, clouds_all, weather_main

Technologies/tools:
    - Pytorch: GRU based time series modeling
    - FastAPI: serving the model via REST API
    - Streamlit: interactive web app for visualization

Plan:
    -Data analysis  (load_data.py)
    -Data preprocessing  (preprocessing.py)
    -model training (train.py)
    -test and evaluation (test.py)
    -fastAPI deployment (api.py)
    -fastAPI testing (test_api.py)
    -streamlit app (app.py)

install libraries: 
    pip install pandas numpy matplotlib seaborn scikit-learn torch fastapi uvicorn streamlit

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset

df=pd.read_csv('Metro_Interstate_Traffic_Volume.csv')
print(df.info())

print(df.describe())

# date_time column to datetime type
df['date_time'] = pd.to_datetime(df['date_time'])
df.set_index('date_time', inplace=True) # set date_time as index

#visualize traffic volume over time
plt.figure()
plt.plot(df['traffic_volume'], label='Traffic Volume', color='blue')
plt.title('Traffic Volume Over Time')
plt.xlabel('Date Time')
plt.ylabel('Traffic Volume')
plt.legend()
plt.show()

# hourly traffic volume distribution
df['hour'] = df.index.hour

hourly_avg = df.groupby('hour')['traffic_volume'].mean()
plt.figure()
sns.barplot(x=hourly_avg.index, y=hourly_avg.values, palette='viridis')
plt.title('Average Hourly Traffic Volume')
plt.xlabel('Hour of Day')
plt.ylabel('Average Traffic Volume')
plt.show()