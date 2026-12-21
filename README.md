# NASA Spacecraft Telemetry Anomaly Detection (PyTorch)

An unsupervised deep learning pipeline built in PyTorch (Apple Silicon MPS-accelerated) to detect contextual anomalies in spacecraft telemetry streams without pre-labeled failure data.

![Telemetry Anomaly Detection Results](telemetry_results.png)

## Overview
* **Architecture:** Sliding-window Autoencoder (`50 -> 24 -> 8 -> 24 -> 50` bottleneck) trained exclusively on nominal spacecraft telemetry (`SMAP Channel P-1` schema).
* **Post-Processing:** Exponential Moving Average (EMA) error smoothing (`alpha=0.08`) paired with a dynamic threshold (`mean + 4.5σ`) to suppress isolated noise spikes.
* **Validation:** Evaluated against NASA's `labeled_anomalies.csv` ground-truth intervals.

## Results (Channel P-1)
* **Anomaly Events Detected:** 3/3 (100% Event Recall)
* **Point-Wise Precision:** 0.575
* **Point-Wise Recall:** 0.273
* **Point-Wise F1 Score:** 0.370

## Quick Start
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python make_data.py
python nasa_telemetry.py
```
