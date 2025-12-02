import requests
import random

API_URL = "http://127.0.0.1:8000/predict"

# Generate a random input data
sample_sequence=[]
for i in range(24):
    temp= random.uniform(250, 320)
    rain=0
    snow=0
    clouds= random.uniform(0, 100)
    hour= i
    day_of_week= random.randint(0,6)
    month= random.randint(1,12)
    sample_sequence.append([temp, rain, snow, clouds, hour, day_of_week, month])

# post request to the API
response = requests.post(API_URL, json={"seq": sample_sequence})

if response.status_code == 200:
    result = response.json()
    print("Predicted traffic volume:", result['predicted_traffic_volume'])
else:
    print("Failed to get a valid response from the API. Status code:", response.status_code)