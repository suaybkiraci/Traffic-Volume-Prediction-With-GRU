import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_squared_error,mean_absolute_error, root_mean_squared_error

#GRU model definition

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):   
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])  
        return out

#hyperparameters
SEQ_LEN = 24
INPUT_SIZE = 7
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1

# Load test data
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

model= GRUModel(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)

model.load_state_dict(torch.load('gru_model.pth')) #load trained weights
model.eval()  # Set the model to evaluation mode

# Make predictions
with torch.no_grad(): # no need to track gradients during evaluation
    y_pred = model(X_test)

predictions = y_pred.numpy()

# take back normalization (inverse transform)
scaler_y = joblib.load('scaler_y.save')
pred_orig = scaler_y.inverse_transform(predictions)
y_test_orig = scaler_y.inverse_transform(y_test)

# Evaluation metrics
rmse = root_mean_squared_error(y_test_orig, pred_orig)
mae = mean_absolute_error(y_test_orig, pred_orig)

print(f'RMSE: {rmse}')
print(f'MAE: {mae}')

# Plot actual vs predicted
plt.figure()
plt.plot(y_test_orig[:200], label='Actual Traffic Volume', color='blue')
plt.plot(pred_orig[:200], label='Predicted Traffic Volume', color='red')
plt.title('Actual vs Predicted Traffic Volume')
plt.xlabel('Time')
plt.ylabel('Traffic Volume')
plt.legend()
plt.show()