import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

#hyperparameters
BATCH_SIZE = 64
INPUT_SIZE = 7  # number of features
HIDDEN_SIZE = 64 # hidden state size
NUM_LAYERS = 2  # number of GRU layers
OUTPUT_SIZE = 1 
LEARNING_RATE = 0.001
NUM_EPOCHS = 5

# Load preprocessed data
X_train = np.load('X_train.npy')  # shape: (num_samples, seq_length=24, num_features=7)
y_train = np.load('y_train.npy')  # shape: (num_samples, target_value=1)

# Convert to PyTorch tensors from numpy arrays
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

#data loader
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Define GRU model
class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):   # x shape: (batch_size, seq_length, input_size)
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])  # take the output of the last time step
        return out

model= GRUModel(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training loop
losts_list = []  # to store loss values
for epoch in range(NUM_EPOCHS): 
    model.train()
    epoch_loss = 0
    for X_batch, y_batch in train_loader:
        outputs=model(X_batch)
        loss= criterion(outputs, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    average_loss = epoch_loss / len(train_loader)
    losts_list.append(average_loss)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {average_loss:.4f}")

# Plot training loss
plt.figure()
plt.plot(losts_list, marker='o')
plt.title('Training Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.tight_layout()
plt.show()

# Save the trained model
torch.save(model.state_dict(), 'gru_model.pth')
