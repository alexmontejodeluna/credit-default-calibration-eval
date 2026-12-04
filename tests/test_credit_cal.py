"""Automated pytest suite verifying Platt & Isotonic calibration gains and CLI outputs."""

from __future__ import annotations

from pathlib import Path

from credit_cal.cli import main as cli_main
from credit_cal.dataset import generate_sme_credit_dataset
from credit_cal.models import run_credit_calibration_benchmark


def test_platt_and_isotonic_slash_ece_brier_and_lift_profit() -> None:
    data = generate_sme_credit_dataset(n_smes=3_600, seed=42)
    report, _ = run_credit_calibration_benchmark(data)
    m_uncal, m_platt, m_iso = report.models

    # Same strong ranking power (ROC-AUC >= 0.80)
    assert m_uncal.roc_auc >= 0.80
    assert abs(m_platt.roc_auc - m_uncal.roc_auc) < 0.01

    # Platt & Isotonic drastically cut Brier Score & ECE
    assert m_platt.brier_score < m_uncal.brier_score * 0.60
    assert m_platt.ece_pct < m_uncal.ece_pct * 0.25
    assert m_iso.ece_pct < m_uncal.ece_pct * 0.30

    # Calibration unlocks substantial portfolio net profit under identical EV cutoff
    assert m_platt.profit_gain_vs_uncalibrated_eur > 150_000.0
    assert m_iso.profit_gain_vs_uncalibrated_eur > 150_000.0


def test_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    chart_path = tmp_path / "credit.png"
    code = cli_main(["--out-dir", str(out_dir), "--chart", str(chart_path)])
    assert code == 0
    assert (out_dir / "credit_calibration_report.json").exists()
    assert (out_dir / "model_calibration.csv").exists()
    assert chart_path.exists() and chart_path.stat().st_size > 20_000
