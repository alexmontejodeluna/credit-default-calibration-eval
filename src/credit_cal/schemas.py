"""Pydantic v2 contracts for credit default calibration and expected-loss portfolio evaluation."""

from __future__ import annotations

from pydantic import BaseModel


class ModelCalibrationMetrics(BaseModel):
    model_name: str
    display_name: str
    roc_auc: float
    ks_statistic: float
    brier_score: float
    ece_pct: float
    approval_rate_pct: float
    approved_default_rate_pct: float
    predicted_expected_loss_eur: float
    actual_realized_loss_eur: float
    net_portfolio_profit_eur: float
    profit_gain_vs_uncalibrated_eur: float


class CreditEvalReport(BaseModel):
    total_smes: int
    train_smes: int
    cal_smes: int
    test_smes: int
    test_default_rate_pct: float
    gross_margin_pct: float
    lgd_pct: float
    ev_breakeven_pd_pct: float
    models: list[ModelCalibrationMetrics]
