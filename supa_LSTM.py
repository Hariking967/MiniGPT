import torch
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, cell_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.cell_size = cell_size
        self.output_size = output_size
        self.lt_memory = None
        self.st_memory = None
        self.ltremember = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Sigmoid()
        )
        self.potltper = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Sigmoid()
        )
        self.potlt = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Tanh()
        )
        self.update_ltmem = nn.Linear(hidden_size, cell_size)
        self.potmper = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Sigmoid()
        )
        self.potm = nn.Sequential(
            nn.Tanh()
        )
        self.helplttost = nn.Linear(cell_size, hidden_size)

    def forward(self, x, st_memory, lt_memory):
        batch = x.shape[0]
        if lt_memory is None:
            lt_memory = x.new_zeros((batch, self.cell_size))
        if st_memory is None:
            st_memory = x.new_zeros((batch, self.hidden_size))
        combined = torch.cat((x, st_memory), dim=1)
        y1 = self.ltremember(combined)
        lt_memory = lt_memory * y1
        y2 = self.potlt(combined)
        y2per = self.potltper(combined)
        y3 = y2 * y2per
        lt_memory = self.update_ltmem(y3)
        y4per = self.potmper(combined)
        y4 = self.potm(self.helplttost(lt_memory))
        y5 = y4 * y4per
        hidden = y5
        cell = lt_memory
        return [hidden, cell]

class WeatherLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, cell_size, output_size):
        super().__init__()
        self.lstm = LSTM(input_size, hidden_size, cell_size, output_size)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        st_memory = None
        lt_memory = None
        for t in range(seq_len):
            [st_memory, lt_memory] = self.lstm(x[:, t, :], st_memory, lt_memory)
        out = self.fc(st_memory)
        return out

import pandas as pd
import numpy as np
import torch.optim as optim
from sklearn.model_selection import train_test_split
df = pd.read_csv('Dataset/seattle-weather.csv')
weather_counts = {
    "rain": 0,
    "sun": 1,
    "fog": 2,
    "drizzle": 3,
    "snow": 4
}
df['weather'] = df['weather'].map(weather_counts)
from sklearn.preprocessing import StandardScaler
features = ['precipitation', 'temp_max', 'temp_min', 'wind']
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])
seq_len = 14
x_seq = []
y_seq = []

X = df[features].values
y = df['weather'].values

for i in range(len(df) - seq_len):
    x_seq.append(X[i:i+seq_len])      # sequence of 7 days
    y_seq.append(y[i+seq_len])        # target is day after sequence

x_seq = np.array(x_seq)               # shape: (num_samples, seq_len, input_size)
y_seq = np.array(y_seq)               # shape: (num_samples,)

# Convert to torch tensors
X_tensor = torch.tensor(x_seq, dtype=torch.float32)
y_tensor = torch.tensor(y_seq, dtype=torch.long)

# ---------------------------
# Train/test split
# ---------------------------
# For time series, avoid shuffling
split_idx = int(len(X_tensor) * 0.7)
X_train, X_test = X_tensor[:split_idx], X_tensor[split_idx:]
y_train, y_test = y_tensor[:split_idx], y_tensor[split_idx:]

input_size = len(features)
hidden_size = 32
cell_size = hidden_size
num_classes = 5
num_epochs = 200
batch_size = 32
lr = 0.001

model = WeatherLSTM(input_size, hidden_size, cell_size, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

for epoch in range(num_epochs):
    permutation = torch.randperm(X_train.size(0))
    for i in range(0, X_train.size(0), batch_size):
        idx = permutation[i:i+batch_size]
        batch_x, batch_y = X_train[idx], y_train[idx]

        optimizer.zero_grad()
        out = model(batch_x)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

with torch.no_grad():
    out_test = model(X_test)
    preds = torch.argmax(out_test, dim=1)
    accuracy = (preds == y_test).float().mean()
    print("Test Accuracy:", accuracy.item())