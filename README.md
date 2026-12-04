# SME Credit Default Calibration & Expected-Loss Eval (`credit-default-calibration-eval`)

> **Problem:** Three credit models can share the **exact same `0.860` ROC-AUC and `0.614` KS statistic**—yet an uncalibrated model trained on balanced 50/50 data produces **30.1% ECE**, over-rejects 73% of creditworthy SMEs, and leaves **€3.6M+ in holdout net profit** on the table under an expected-value cutoff (`PD < 17.7%`).

![SME Credit Default Calibration Dashboard](assets/credit_calibration_overview.png)

## Key Verified Results (Strict Holdout: 1,080 SMEs · 6.57% Default · 14% Margin · 65% LGD)

Trained on 1,800 SMEs, calibrated on 720 SMEs (Platt Sigmoid IRLS & pure-Python PAVA Isotonic Regression), and evaluated strictly out-of-sample on 1,080 SMEs under the identical expected-profit cutoff (`PD < 17.72%`):

| Credit Scoring Model | ROC-AUC | KS Stat | Brier Score | ECE (%) | Approval Rate | Predicted EL (€) vs. Actual Loss (€) | **Net Portfolio Profit** | Profit Gain vs. Uncal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated (50/50 GNB)** | 0.860 | 0.614 | 0.1673 | 30.07% | 27.1% | €925k vs. €27k *(34× over-reserved)* | **€1,991,342** | — |
| **Platt Sigmoid Calibrated** | 0.860 | 0.614 | **0.0474** | **1.20%** | 90.2% | €1,271k vs. €881k | **€5,605,066** | **+€3,613,724** |
| **Isotonic PAVA Calibrated** | 0.860 | 0.614 | 0.0481 | 1.91% | 89.0% | €1,300k vs. €753k | **€5,659,577** | **+€3,668,235** |

## Quickstart

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"

# Run the SME credit calibration benchmark and regenerate JSON/CSV + PNG chart
python -m credit_cal.cli --out-dir outputs --chart assets/credit_calibration_overview.png

# Run automated pytest suite
python -m pytest -v
```

## Author

**Alejandro Montejo de Luna** — MIT License (`LICENSE`).
