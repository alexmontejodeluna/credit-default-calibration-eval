"""CLI entrypoint for SME Credit Default Probability Calibration benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from credit_cal.dataset import generate_sme_credit_dataset
from credit_cal.models import run_credit_calibration_benchmark
from credit_cal.plotting import render_credit_dashboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SME credit default probability calibration benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for JSON/CSV outputs.")
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path("assets/credit_calibration_overview.png"),
        help="Path for the 4-panel executive PNG dashboard.",
    )
    args = parser.parse_args(argv)

    data = generate_sme_credit_dataset(n_smes=3_600, seed=42)
    report, curves = run_credit_calibration_benchmark(data)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "credit_calibration_report.json").write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    with (args.out_dir / "model_calibration.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(report.models[0].model_dump().keys()))
        writer.writeheader()
        for m in report.models:
            writer.writerow(m.model_dump())

    render_credit_dashboard(report, curves, args.chart)

    print(
        f"SME Credit Calibration Complete | Holdout: {report.test_smes:,} SMEs "
        f"({report.test_default_rate_pct:.2f}% default, EV Cutoff PD < {report.ev_breakeven_pd_pct:.2f}%)"
    )
    for m in report.models:
        print(
            f"  - {m.display_name:26s} | AUC: {m.roc_auc:.3f} | KS: {m.ks_statistic:.3f} | "
            f"Brier: {m.brier_score:.4f} | ECE: {m.ece_pct:5.2f}% | App: {m.approval_rate_pct:4.1f}% | "
            f"Pred EL: EUR {m.predicted_expected_loss_eur:9,.0f} vs Act: EUR {m.actual_realized_loss_eur:9,.0f} | "
            f"Net Profit: EUR {m.net_portfolio_profit_eur:10,.0f} (+EUR {m.profit_gain_vs_uncalibrated_eur:,.0f})"
        )
    print(f"Artifacts written to: {args.out_dir} and {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
