import logging
from typing import Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)

class LSTMNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNetwork, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])

class DeepLearningModels:
    """Container for deep learning models"""

    def __init__(self):
        self.models = {}

    def init_lstm(self, input_size, hidden_size, num_layers, output_size):
        logger.info("Initializing LSTM model")
        lstm = LSTMNetwork(input_size, hidden_size, num_layers, output_size)
        self.models["lstm"] = lstm
        return lstm

    def train_lstm(self, train_loader, num_epochs=10, lr=0.001):
        model = self.models.get("lstm")
        if model is None:
            raise ValueError("LSTM not initialized")
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        for epoch in range(num_epochs):
            for inputs, targets in train_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            logger.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
