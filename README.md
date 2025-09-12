# Intrusion Detection Simulator — Sample & ML Demo (Synthetic CPS)

**Why is the full repository private?**  
The full IDS project contains institutional data and remains private.  
This folder provides **clean, reproducible samples** demonstrating approach and code quality.

## Files
- `ids_demo.py` — simple threshold-based detection with synthetic traffic.
- `ids_demo_ml.py` — ML baseline on synthetic CPS features (Logistic Regression, metrics).
- `requirements.txt` — minimal dependencies.

## Quickstart
```bash
# 1) Create a fresh virtual environment (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the simple threshold demo
python ids_demo.py

# 4) Run the ML demo (saves ROC curve figure)
python ids_demo_ml.py
```

## Notes
- The ML demo uses synthetic features:
  - `signal_amp`, `jitter_ms`, `pkt_size`, `src_entropy`, `dst_role` (categorical 0..2).
- The full private project additionally:
  - compares multiple models (LogReg, RF, XGBoost),
  - implements **multi-agent RL** adversarial scenarios,
  - includes ablation studies and robustness checks.
