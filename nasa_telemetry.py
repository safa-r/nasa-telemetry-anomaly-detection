import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 1. Load real NASA SMAP/MSL telemetry channel (column 0 is the sensor value)
# Update these paths to wherever you saved the NASA .npy files
train_raw = np.load("data/train/P-1.npy")[:, 0]
test_raw = np.load("data/test/P-1.npy")[:, 0]

# 2. Slice the time series into overlapping windows of 50 time steps
WINDOW = 50
def create_windows(series, window_size):
    return np.array([series[i : i + window_size] for i in range(len(series) - window_size)])

X_train = torch.tensor(create_windows(train_raw, WINDOW), dtype=torch.float32).to(device)
X_test = torch.tensor(create_windows(test_raw, WINDOW), dtype=torch.float32).to(device)

# 3. Define a Telemetry Autoencoder (compresses 50 steps -> 8 features -> reconstructs 50 steps)
class TelemetryAutoencoder(nn.Module):
    def __init__(self, window_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(window_size, 24),
            nn.Tanh(),
            nn.Linear(24, 8),
            nn.Tanh()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 24),
            nn.Tanh(),
            nn.Linear(24, window_size)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = TelemetryAutoencoder(WINDOW).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
loss_fn = nn.MSELoss()

# 4. Train ONLY on nominal (healthy) spacecraft telemetry
for epoch in range(200):
    reconstructed = model(X_train)
    loss = loss_fn(reconstructed, X_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1:3d} | Nominal Reconstruction Loss: {loss.item():.5f}")

# 5. Evaluate on unseen test telemetry to detect spacecraft anomalies
with torch.no_grad():
    train_err = torch.mean((model(X_train) - X_train) ** 2, dim=1)
    threshold = torch.quantile(train_err, 0.995).item()  # 99.5th percentile of healthy error

    test_pred = model(X_test)
    test_err = torch.mean((test_pred - X_test) ** 2, dim=1).cpu().numpy()

# 6. Plot the test telemetry and highlight detected anomalies
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax1.plot(test_raw[WINDOW:], color="black", linewidth=1, label="NASA Test Telemetry (Channel P-1)")
anomaly_idx = np.where(test_err > threshold)[0]
ax1.scatter(anomaly_idx, test_raw[WINDOW:][anomaly_idx], color="red", s=15, zorder=5, label="Flagged Anomaly")
ax1.set_ylabel("Normalized Sensor Value")
ax1.set_title("NASA Spacecraft Telemetry Anomaly Detection (PyTorch Autoencoder)")
ax1.legend()

ax2.plot(test_err, color="blue", linewidth=1, label="Reconstruction Error (MSE)")
ax2.axhline(threshold, color="red", linestyle="--", label="Anomaly Threshold (99.5%)")
ax2.set_ylabel("Reconstruction Error")
ax2.set_xlabel("Telemetry Time Step")
ax2.legend()

plt.tight_layout()
plt.show()


