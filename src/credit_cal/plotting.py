"""4-panel executive Credit Risk dashboard for Probability Calibration & Expected-Loss Optimization."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from credit_cal.schemas import CreditEvalReport


def render_credit_dashboard(
    report: CreditEvalReport,
    curves: dict,
    output_path: Path,
) -> Path:
    """Render a high-contrast 2x2 Credit Risk & Calibration dashboard."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")

    m_uncal, m_platt, m_iso = report.models

    fig.suptitle(
        "SME Credit Default Calibration: Same ROC-AUC, Massively Higher Portfolio Profit",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        (
            f"Holdout ({report.test_smes:,} SMEs, {report.test_default_rate_pct:.1f}% Default, EV Cutoff PD < {report.ev_breakeven_pd_pct:.1f}%)  |  "
            f"ECE: {m_uncal.ece_pct:.1f}% → {m_platt.ece_pct:.2f}% (Platt)  |  "
            f"Net Profit: €{m_uncal.net_portfolio_profit_eur/1e6:.2f}M → €{m_platt.net_portfolio_profit_eur/1e6:.2f}M "
            f"(+€{m_platt.profit_gain_vs_uncalibrated_eur/1e3:,.0f}k)"
        ),
        ha="center",
        fontsize=10.1,
        color="#334155",
        fontweight="bold",
    )

    # --- Panel 1: Reliability Diagram (Calibration Curve) ---
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    ax1.plot([0, 100], [0, 100], color="#0F172A", linestyle=":", linewidth=1.6, label="Perfect Calibration (45°)")
    for key, lbl, col, mk in [
        ("uncal", f"Uncalibrated 50/50 GNB (ECE {m_uncal.ece_pct:.1f}%)", "#DC2626", "o"),
        ("platt", f"Platt Sigmoid (ECE {m_platt.ece_pct:.2f}%)", "#059669", "s"),
        ("iso", f"Isotonic PAVA (ECE {m_iso.ece_pct:.2f}%)", "#0284C7", "^"),
    ]:
        bp, bo = curves[key]
        ax1.plot(bp * 100.0, bo * 100.0, color=col, linewidth=2.1, marker=mk, markersize=6.0, label=lbl)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Mean Predicted Default Probability (%)", fontsize=9.3, color="#334155")
    ax1.set_ylabel("Observed Default Rate (%)", fontsize=9.3, color="#334155")
    ax1.set_title("1. Reliability Diagram: Exposing Overconfident PDs", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    # --- Panel 2: Calibration Error (Brier Score & ECE %) ---
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    names = [m.display_name for m in report.models]
    briers = [m.brier_score for m in report.models]
    eces = [m.ece_pct for m in report.models]
    x = np.arange(len(names))
    w = 0.34

    b1 = ax2.bar(x - w / 2, briers, w, color="#0284C7", edgecolor="#1E293B", linewidth=0.7, label="Brier Score — Lower Better")
    ax2.set_ylabel("Brier Score", fontsize=9.3, color="#0369A1", fontweight="bold")
    ax2.set_ylim(0, max(briers) * 1.32)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.5, fontweight="bold")
    ax2.grid(True, axis="y")

    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + w / 2, eces, w, color="#EA580C", edgecolor="#1E293B", linewidth=0.7, label="Expected Calibration Error (%) — Lower Better")
    ax2_r.set_ylabel("ECE (%)", fontsize=9.3, color="#C2410C", fontweight="bold")
    ax2_r.set_ylim(0, max(eces) * 1.32)

    for bar, val in zip(b1, briers):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(briers) * 0.025, f"{val:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0369A1")
    for bar, val in zip(b2, eces):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(eces) * 0.025, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9A3412")

    hl2, ll2 = ax2.get_legend_handles_labels()
    hr2, lr2 = ax2_r.get_legend_handles_labels()
    ax2.legend(hl2 + hr2, ll2 + lr2, loc="upper right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    ax2.set_title(f"2. Calibration Quality (Identical ROC-AUC ≈ {m_platt.roc_auc:.3f})", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)

    # --- Panel 3: Holdout Portfolio Net Profit (€M) & Approval Rate (%) ---
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    profits_m = [m.net_portfolio_profit_eur / 1_000_000.0 for m in report.models]
    cols3 = ["#DC2626", "#059669", "#0284C7"]
    bars3 = ax3.bar(names, profits_m, color=cols3, width=0.52, edgecolor="#1E293B", linewidth=0.7)
    ax3.set_ylim(0, max(profits_m) * 1.30)
    ax3.set_ylabel("Holdout Net Portfolio Profit (€ Millions)", fontsize=9.3, color="#334155")
    ax3.set_title("3. Realized Portfolio Profit Under EV Cutoff (PD < 17.7%)", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax3.grid(True, axis="y")
    ax3.tick_params(axis="x", labelsize=8.5)
    for i, (bar, m) in enumerate(zip(bars3, report.models)):
        gain_txt = "" if i == 0 else f"\n(+€{m.profit_gain_vs_uncalibrated_eur/1000:,.0f}k)"
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(profits_m) * 0.025,
            f"€{m.net_portfolio_profit_eur/1e6:.2f}M (App {m.approval_rate_pct:.0f}%){gain_txt}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#0F172A",
        )

    # --- Panel 4: Predicted Expected Loss vs Actual Realized Loss (€k) ---
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    pred_el_k = [m.predicted_expected_loss_eur / 1_000.0 for m in report.models]
    act_l_k = [m.actual_realized_loss_eur / 1_000.0 for m in report.models]
    b_p = ax4.bar(x - w / 2, pred_el_k, w, color="#6366F1", edgecolor="#1E293B", linewidth=0.7, label="Model Predicted Expected Loss (€k)")
    b_a = ax4.bar(x + w / 2, act_l_k, w, color="#059669", edgecolor="#1E293B", linewidth=0.7, label="Actual Realized Default Loss (€k)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(names, fontsize=8.5, fontweight="bold")
    ax4.set_ylim(0, max(max(pred_el_k), max(act_l_k)) * 1.32)
    ax4.set_ylabel("Approved Portfolio Loss (€ thousands)", fontsize=9.3, color="#334155")
    ax4.set_title("4. IFRS 9 Reserve Accuracy: Predicted EL vs Realized Loss", fontsize=11.3, fontweight="bold", color="#0F172A", pad=8)
    ax4.grid(True, axis="y")
    for bar, val in zip(b_p, pred_el_k):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(max(pred_el_k), max(act_l_k)) * 0.025, f"€{val:,.0f}k", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#4338CA")
    for bar, val in zip(b_a, act_l_k):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(max(pred_el_k), max(act_l_k)) * 0.025, f"€{val:,.0f}k", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#047857")
    ax4.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
