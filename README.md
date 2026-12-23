# Spacecraft Telemetry Anomaly Detection

An unsupervised PyTorch pipeline (MPS-accelerated) for detecting contextual anomalies in spacecraft sensor streams without pre-labeled fault examples.

![Full Timeline Detection](telemetry_results.png)

## Method & Validation
* **Model:** Sliding-window autoencoder (`50 -> 24 -> 8 -> 24 -> 50`) trained solely on nominal sensor windows.
* **Smoothing & Threshold:** Exponential Moving Average (`alpha=0.08`) with a `mean + 4.5σ` cutoff to filter transient noise.
* **Benchmarks (Channel P-1):** Caught **3/3 events** (100% event recall) with **0.575** precision, **0.273** recall, and **0.370** point-wise F1.

## Window-Level Inspection
Use `inspect_window.py` to compare nominal reconstruction against sudden signal dropouts side by side:

![Window Comparison](window_comparison.png)

## Quick Start
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python make_data.py
python nasa_telemetry.py
python inspect_window.py 3525
```
