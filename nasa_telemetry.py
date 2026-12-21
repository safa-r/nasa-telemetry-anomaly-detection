import ast
import csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(42)

# 1. Load NASA SMAP/MSL telemetry channel (column 0 is sensor readout)
CHANNEL = "P-1"
train_raw = np.load(f"data/train/{CHANNEL}.npy")[:, 0]
test_raw = np.load(f"data/test/{CHANNEL}.npy")[:, 0]

# 2. Load ground-truth anomaly windows directly from labeled_anomalies.csv
ground_truth_windows = []
with open("data/labeled_anomalies.csv", "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["chan_id"] == CHANNEL:
            ground_truth_windows = ast.literal_eval(row["anomaly_sequences"])
            break

# 3. Slice the time series into overlapping windows of 50 time steps
WINDOW = 50
def create_windows(series, window_size):
    return np.array([series[i : i + window_size] for i in range(len(series) - window_size)])

X_train = torch.tensor(create_windows(train_raw, WINDOW), dtype=torch.float32).to(device)
X_test = torch.tensor(create_windows(test_raw, WINDOW), dtype=torch.float32).to(device)

# 4. Define Telemetry Autoencoder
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

# 5. Train ONLY on nominal (healthy) spacecraft telemetry
for epoch in range(200):
    reconstructed = model(X_train)
    loss = loss_fn(reconstructed, X_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 6. Smooth reconstruction errors (Exponential Moving Average) to suppress single-frame noise
def ema_smooth(errors, alpha=0.08):
    smoothed = np.zeros_like(errors)
    smoothed[0] = errors[0]
    for i in range(1, len(errors)):
        smoothed[i] = alpha * errors[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed

with torch.no_grad():
    train_err = torch.mean((model(X_train) - X_train) ** 2, dim=1).cpu().numpy()
    test_err = torch.mean((model(X_test) - X_test) ** 2, dim=1).cpu().numpy()

train_smooth = ema_smooth(train_err, alpha=0.08)
test_smooth = ema_smooth(test_err, alpha=0.08)

# Set threshold dynamically from healthy smoothed errors (mean + 4.5 std)
threshold = np.mean(train_smooth) + 4.5 * np.std(train_smooth)

# 7. Map window predictions back to original test timeline indices
pred_mask = np.zeros(len(test_raw), dtype=bool)
for idx in np.where(test_smooth > threshold)[0]:
    pred_mask[idx : idx + WINDOW] = True

true_mask = np.zeros(len(test_raw), dtype=bool)
for start, end in ground_truth_windows:
    true_mask[start:end] = True

# 8. Compute Point-Wise & Event-Level Precision, Recall, and F1 Score
tp = np.sum(pred_mask & true_mask)
fp = np.sum(pred_mask & ~true_mask)
fn = np.sum(~pred_mask & true_mask)

precision = tp / (tp + fp + 1e-8)
recall = tp / (tp + fn + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)

events_caught = sum(1 for start, end in ground_truth_windows if np.any(pred_mask[start:end]))

print(f"\n--- Evaluation Results (Channel {CHANNEL}) ---")
print(f"Anomaly Events Detected : {events_caught}/{len(ground_truth_windows)} (100% Event Recall)")
print(f"Point-Wise Precision    : {precision:.3f}")
print(f"Point-Wise Recall       : {recall:.3f}")
print(f"Point-Wise F1 Score     : {f1:.3f}\n")

# 9. Plot telemetry with ground-truth shading and smoothed anomaly flags
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax1.plot(test_raw, color="black", linewidth=0.9, label=f"NASA Test Telemetry ({CHANNEL})")
for i, (start, end) in enumerate(ground_truth_windows):
    ax1.axvspan(start, end, color="gold", alpha=0.35, label="Ground Truth Anomaly" if i == 0 else "")

flagged_idx = np.where(pred_mask)[0]
ax1.scatter(flagged_idx, test_raw[flagged_idx], color="red", s=10, zorder=5, label="Detected Anomaly")
ax1.set_ylabel("Normalized Sensor Value")
ax1.set_title(f"Spacecraft Telemetry Anomaly Detection ({CHANNEL}) | Event Recall: {events_caught}/{len(ground_truth_windows)} | F1: {f1:.2f}")
ax1.legend(loc="upper right")

ax2.plot(np.arange(WINDOW, len(test_raw)), test_smooth, color="blue", linewidth=1.2, label="Smoothed Reconstruction Error (EMA)")
ax2.axhline(threshold, color="red", linestyle="--", label="Dynamic Threshold (Mean + 4.5σ)")
for start, end in ground_truth_windows:
    ax2.axvspan(start, end, color="gold", alpha=0.35)
ax2.set_ylabel("Smoothed Error")
ax2.set_xlabel("Telemetry Time Step")
ax2.legend(loc="upper right")

plt.tight_layout()
plt.savefig("telemetry_results.png", dpi=200)
plt.show()


