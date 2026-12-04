"""Pure-NumPy Uncalibrated Oversampled GNB vs Platt Scaling vs PAVA Isotonic Calibration."""

from __future__ import annotations

import numpy as np

from credit_cal.schemas import CreditEvalReport, ModelCalibrationMetrics

GROSS_MARGIN = 0.14  # 14% trade gross margin on performing credit lines
LGD = 0.65           # 65% Loss Given Default on defaulted credit lines
BREAKEVEN_PD = GROSS_MARGIN / (GROSS_MARGIN + LGD)  # ~17.72% EV breakeven PD


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class OversampledGaussianNB:
    """Gaussian Naive Bayes trained with 50/50 balanced class prior (classic miscalibration source!)."""

    def __init__(self) -> None:
        self.mu0_: np.ndarray | None = None
        self.var0_: np.ndarray | None = None
        self.mu1_: np.ndarray | None = None
        self.var1_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OversampledGaussianNB":
        X0 = X[y == 0]
        X1 = X[y == 1]
        self.mu0_, self.var0_ = np.mean(X0, axis=0), np.var(X0, axis=0) + 1e-6
        self.mu1_, self.var1_ = np.mean(X1, axis=0), np.var(X1, axis=0) + 1e-6
        return self

    def raw_log_odds(self, X: np.ndarray) -> np.ndarray:
        assert self.mu0_ is not None and self.var0_ is not None
        assert self.mu1_ is not None and self.var1_ is not None
        ll1 = -0.5 * np.sum(np.log(2.0 * np.pi * self.var1_) + ((X - self.mu1_) ** 2) / self.var1_, axis=1)
        ll0 = -0.5 * np.sum(np.log(2.0 * np.pi * self.var0_) + ((X - self.mu0_) ** 2) / self.var0_, axis=1)
        # Equal 50/50 balanced prior -> zero prior log-odds offset!
        return ll1 - ll0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.raw_log_odds(X))


class PlattCalibrator:
    """Platt Sigmoid Calibration: P(y=1|s) = sigmoid(a * s + b) fitted via pure-NumPy IRLS."""

    def __init__(self) -> None:
        self.a_ = 1.0
        self.b_ = 0.0

    def fit(self, raw_scores: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        Phi = np.column_stack([np.ones(len(raw_scores)), raw_scores])
        beta = np.array([0.0, 1.0], dtype=float)
        reg = np.diag([0.0, 1e-4])
        for _ in range(30):
            p = _sigmoid(Phi @ beta)
            w = np.clip(p * (1.0 - p), 1e-6, None)
            step = np.linalg.solve((Phi.T * w) @ Phi + reg, Phi.T @ (p - y) + reg @ beta)
            beta -= step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        self.b_, self.a_ = float(beta[0]), float(beta[1])
        return self

    def predict(self, raw_scores: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a_ * raw_scores + self.b_)


class IsotonicPAVACalibrator:
    """Non-parametric Pool Adjacent Violators Algorithm (PAVA) monotonic calibration."""

    def __init__(self) -> None:
        self.x_knots_: np.ndarray | None = None
        self.y_knots_: np.ndarray | None = None

    def fit(self, raw_scores: np.ndarray, y: np.ndarray) -> "IsotonicPAVACalibrator":
        order = np.argsort(raw_scores)
        xs = raw_scores[order]
        ys = y[order].astype(float)

        # Stack of blocks: [sum_y, count, min_x, max_x]
        blocks: list[list[float]] = []
        for x_val, y_val in zip(xs, ys):
            blocks.append([float(y_val), 1.0, float(x_val), float(x_val)])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                b1 = blocks.pop()
                blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2], b2[3]])

        self.x_knots_ = np.array([0.5 * (b[2] + b[3]) for b in blocks], dtype=float)
        self.y_knots_ = np.array([b[0] / b[1] for b in blocks], dtype=float)
        return self

    def predict(self, raw_scores: np.ndarray) -> np.ndarray:
        assert self.x_knots_ is not None and self.y_knots_ is not None
        return np.clip(np.interp(raw_scores, self.x_knots_, self.y_knots_), 0.001, 0.999)


def _roc_auc_and_ks(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-probs)
    y_s = y_true[order]
    n_pos = max(1.0, float(np.sum(y_s == 1)))
    n_neg = max(1.0, float(np.sum(y_s == 0)))
    tpr = np.cumsum(y_s == 1) / n_pos
    fpr = np.cumsum(y_s == 0) / n_neg
    fpr_prev = np.concatenate([[0.0], fpr[:-1]])
    tpr_prev = np.concatenate([[0.0], tpr[:-1]])
    auc = float(np.sum((fpr - fpr_prev) * 0.5 * (tpr + tpr_prev)))
    ks = float(np.max(np.abs(tpr - fpr)))
    return auc, ks


def _calibration_bins_and_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_pred: list[float] = []
    bin_obs: list[float] = []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(probs[mask]))
            mo = float(np.mean(y_true[mask]))
            bin_pred.append(mp)
            bin_obs.append(mo)
            ece += (cnt / n) * abs(mp - mo)
    return np.array(bin_pred), np.array(bin_obs), float(ece * 100.0)


def run_credit_calibration_benchmark(data: dict[str, np.ndarray]) -> tuple[CreditEvalReport, dict]:
    """Train GNB on 50%, calibrate on 20%, evaluate strictly out-of-sample on 30% holdout."""
    X, y, ead = data["X"], data["y"], data["ead_eur"]
    n = len(y)
    n_tr = int(n * 0.50)
    n_cal = int(n * 0.20)

    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_cal, y_cal = X[n_tr : n_tr + n_cal], y[n_tr : n_tr + n_cal]
    X_te, y_te, ead_te = X[n_tr + n_cal :], y[n_tr + n_cal :], ead[n_tr + n_cal :]

    gnb = OversampledGaussianNB().fit(X_tr, y_tr)
    cal_raw = gnb.raw_log_odds(X_cal)
    te_raw = gnb.raw_log_odds(X_te)

    probs_uncal = _sigmoid(te_raw)
    probs_platt = PlattCalibrator().fit(cal_raw, y_cal).predict(te_raw)
    probs_iso = IsotonicPAVACalibrator().fit(cal_raw, y_cal).predict(te_raw)

    def _eval(name: str, display: str, probs: np.ndarray, uncal_profit: float | None = None) -> tuple[ModelCalibrationMetrics, tuple[np.ndarray, np.ndarray]]:
        auc, ks = _roc_auc_and_ks(y_te, probs)
        brier = float(np.mean((probs - y_te) ** 2))
        bp, bo, ece = _calibration_bins_and_ece(y_te, probs, n_bins=10)

        # Identical Expected-Profit Credit Approval Policy: Approve iff PD < BREAKEVEN_PD (~17.7%)
        approved = probs < BREAKEVEN_PD
        app_rate = float(np.mean(approved) * 100.0)
        app_def = float(np.mean(y_te[approved]) * 100.0) if np.any(approved) else 0.0

        pred_el = float(np.sum(probs[approved] * LGD * ead_te[approved]))
        actual_loss = float(np.sum(y_te[approved] * LGD * ead_te[approved]))
        gross_rev = float(np.sum((1.0 - y_te[approved]) * GROSS_MARGIN * ead_te[approved]))
        net_profit = gross_rev - actual_loss
        gain = 0.0 if uncal_profit is None else (net_profit - uncal_profit)

        return (
            ModelCalibrationMetrics(
                model_name=name,
                display_name=display,
                roc_auc=round(auc, 3),
                ks_statistic=round(ks, 3),
                brier_score=round(brier, 4),
                ece_pct=round(ece, 2),
                approval_rate_pct=round(app_rate, 1),
                approved_default_rate_pct=round(app_def, 2),
                predicted_expected_loss_eur=round(pred_el, 0),
                actual_realized_loss_eur=round(actual_loss, 0),
                net_portfolio_profit_eur=round(net_profit, 0),
                profit_gain_vs_uncalibrated_eur=round(gain, 0),
            ),
            (bp, bo),
        )

    m_uncal, bins_uncal = _eval("uncalibrated_gnb", "Uncalibrated (50/50 GNB)", probs_uncal)
    m_platt, bins_platt = _eval("platt_calibrated", "Platt Sigmoid Calibrated", probs_platt, m_uncal.net_portfolio_profit_eur)
    m_iso, bins_iso = _eval("isotonic_pava", "Isotonic PAVA Calibrated", probs_iso, m_uncal.net_portfolio_profit_eur)

    report = CreditEvalReport(
        total_smes=n,
        train_smes=len(X_tr),
        cal_smes=len(X_cal),
        test_smes=len(X_te),
        test_default_rate_pct=round(float(np.mean(y_te) * 100.0), 2),
        gross_margin_pct=round(GROSS_MARGIN * 100.0, 1),
        lgd_pct=round(LGD * 100.0, 1),
        ev_breakeven_pd_pct=round(BREAKEVEN_PD * 100.0, 2),
        models=[m_uncal, m_platt, m_iso],
    )
    curves = {"uncal": bins_uncal, "platt": bins_platt, "iso": bins_iso}
    return report, curves
