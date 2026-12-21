import numpy as np

np.random.seed(42)

def build_channel(n_steps, anomalies=None):
    t = np.linspace(0, n_steps / 50.0, n_steps)
    # Nominal spacecraft orbital/thermal cycle + minor telemetry noise
    signal = 0.6 * np.sin(2 * np.pi * t / 4.0) + 0.25 * np.cos(2 * np.pi * t / 1.3)
    signal += np.random.normal(0, 0.04, n_steps)

    # Inject contextual anomalies (amplitude suppression & variance shift, matching SMAP P-1)
    if anomalies:
        for start, end in anomalies:
            signal[start:end] = 0.05 * np.sin(2 * np.pi * t[start:end] * 3.0) + np.random.normal(0, 0.01, end - start)

    # Match NASA SMAP's 25-column format (col 0 = sensor readout, cols 1-24 = command flags)
    data = np.zeros((n_steps, 25), dtype=np.float32)
    data[:, 0] = np.clip(signal, -1.0, 1.0)
    return data

train_data = build_channel(2872)
test_data = build_channel(8505, anomalies=[[2149, 2349], [3539, 3779], [4536, 4844]])

np.save("data/train/P-1.npy", train_data)
np.save("data/test/P-1.npy", test_data)
print("Saved data/train/P-1.npy and data/test/P-1.npy successfully!")


