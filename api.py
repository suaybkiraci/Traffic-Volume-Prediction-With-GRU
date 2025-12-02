from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import torch
import torch.nn as nn
import joblib

app = FastAPI(title="GRU Traffic Volume Prediction API")

class InputData(BaseModel):
    seq: list  # 24 time steps, each with 7 features


#gRU model definition

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):   
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])  
        return out

# load model and scalers
INPUT_SIZE = 7
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1

model = GRUModel(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)
model.load_state_dict(torch.load('gru_model.pth'))
model.eval()

scaler_y = joblib.load('scaler_y.save')

# API endpoint for prediction
@app.post("/predict")
def predict(input_data: InputData):
    """
    Docstring for predict
    
    :param input_data: Description
    :type input_data: InputData
    """
    
    input_seq = np.array(input_data.seq).astype(np.float32)

    if input_seq.shape != (24, 7):
        return {"error": "Input sequence must be of shape (24, 7)"}
    
    input_tensor = torch.tensor(input_seq).unsqueeze(0)  # add batch dimension [1, 24, 7]

    with torch.no_grad():
        pred_scaled = model(input_tensor)
        pred_scaled = pred_scaled.numpy()

    pred_orig = scaler_y.inverse_transform(pred_scaled)

    predicted_value = float(pred_orig[0][0])

    return {"predicted_traffic_volume": predicted_value}
