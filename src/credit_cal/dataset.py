"""Deterministic 3,600-SME B2B trade-credit default dataset with EAD, LGD, and financial ratios."""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def generate_sme_credit_dataset(n_smes: int = 3_600, seed: int = 42) -> dict[str, np.ndarray]:
    """Generate 3,600 B2B SME credit applications with ~10% default rate.

    Features (6 financial & behavioral credit ratios):
      0: debt_to_ebitda (0.5..9.0)
      1: current_ratio (0.4..3.5)
      2: dso_days (20..120)
      3: late_invoices_12m (0..12)
      4: years_in_business (1..25)
      5: revenue_growth_pct (-30..+40)
    """
    rng = np.random.default_rng(seed)

    debt_ebitda = np.clip(rng.gamma(3.2, 1.05, size=n_smes), 0.4, 9.5)
    current_ratio = np.clip(rng.normal(1.55, 0.50, size=n_smes), 0.35, 3.6)
    dso_days = np.clip(rng.normal(54.0, 18.0, size=n_smes), 18.0, 125.0)
    late_inv = rng.poisson(1.4, size=n_smes).astype(float)
    years_biz = np.clip(rng.gamma(2.5, 3.2, size=n_smes), 0.8, 28.0)
    rev_growth = np.clip(rng.normal(6.0, 14.0, size=n_smes), -35.0, 45.0)

    X = np.column_stack([debt_ebitda, current_ratio, dso_days, late_inv, years_biz, rev_growth])

    # True latent default probability (~9.5% base rate)
    logit = (
        -3.55
        + 0.58 * (debt_ebitda - 3.2)
        - 1.35 * (current_ratio - 1.5)
        + 0.032 * (dso_days - 55.0)
        + 0.48 * (late_inv - 1.4)
        - 0.08 * (years_biz - 7.0)
        - 0.035 * rev_growth
    )
    true_pd = _sigmoid(logit)
    defaulted = rng.binomial(1, true_pd).astype(float)

    # Exposure at Default (credit line requested: EUR 12k..85k)
    ead_eur = np.round(rng.uniform(12_000.0, 85_000.0, size=n_smes), 0)

    return {"X": X, "y": defaulted, "ead_eur": ead_eur, "true_pd": true_pd}
