import sys
import torch
import matplotlib.pyplot as plt
from nasa_telemetry import model, X_test

healthy_idx = 500
# Use the number typed in the terminal, or default to 2135
glitch_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2135

with torch.no_grad():
    healthy_orig = X_test[healthy_idx].cpu().numpy()
    healthy_recon = model(X_test[healthy_idx].unsqueeze(0)).squeeze().cpu().numpy()

    glitch_orig = X_test[glitch_idx].cpu().numpy()
    glitch_recon = model(X_test[glitch_idx].unsqueeze(0)).squeeze().cpu().numpy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(healthy_orig, "k-", linewidth=2, label="Actual Sensor Clip")
ax1.plot(healthy_recon, "b--", linewidth=2, label="Autoencoder Rebuild")
ax1.set_title(f"Healthy Window (Step {healthy_idx})\nLow Error -> Normal")
ax1.set_xlabel("Step inside 50-step window")
ax1.legend()

ax2.plot(glitch_orig, "k-", linewidth=2, label="Actual Sensor Clip")
ax2.plot(glitch_recon, "r--", linewidth=2, label="Autoencoder Rebuild")
ax2.set_title(f"Anomaly Window (Step {glitch_idx})\nHigh Error -> Glitch Flagged!")
ax2.set_xlabel("Step inside 50-step window")
ax2.legend()

plt.tight_layout()
plt.savefig("window_comparison.png", dpi=200)
plt.show()
