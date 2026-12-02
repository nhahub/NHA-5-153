"""Drift statistics: Population Stability Index (PSI) plus two-sample hypothesis tests.

PSI is an *effect size* for distribution shift (insensitive to sample size), the tests say whether a shift
could be sampling noise. An alert needs both, which keeps false alarms down on small windows and avoids
firing on statistically-significant-but-trivial shifts on big ones.

    PSI < 0.10  stable      0.10 - 0.25  moderate shift      > 0.25  major shift   (industry convention)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4


def _psi(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p = np.clip(ref_p, EPS, None)
    cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def quantile_edges(ref: np.ndarray, n_bins: int = 10) -> np.ndarray:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi_numeric(ref, cur, n_bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = quantile_edges(ref, n_bins)
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref, cur) -> float:
    ref, cur = pd.Series(ref), pd.Series(cur)
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, c)


def classify(psi: float, p_value: float, psi_warn: float, psi_critical: float, alpha: float) -> str:
    if psi >= psi_critical and p_value < alpha:
        return "critical"
    if psi >= psi_warn and p_value < alpha:
        return "warning"
    return "ok"


def numeric_drift(name: str, ref, cur, p: dict) -> dict:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ks = stats.ks_2samp(ref, cur)
    psi = psi_numeric(ref, cur)
    return {
        "feature": name, "type": "numeric", "psi": round(psi, 4), "test": "KS 2-sample",
        "statistic": round(float(ks.statistic), 4), "p_value": float(ks.pvalue),
        "ref_mean": round(float(ref.mean()), 4), "cur_mean": round(float(cur.mean()), 4),
        "ref_median": round(float(np.median(ref)), 4), "cur_median": round(float(np.median(cur)), 4),
        "status": classify(psi, ks.pvalue, p["psi_warn"], p["psi_critical"], p["ks_alpha"]),
    }


def categorical_drift(name: str, ref, cur, p: dict) -> dict:
    ref, cur = pd.Series(ref), pd.Series(cur)
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    table = np.array([
        ref.value_counts().reindex(cats, fill_value=0).to_numpy(),
        cur.value_counts().reindex(cats, fill_value=0).to_numpy(),
    ])
    table = table[:, table.sum(axis=0) > 0]
    chi2, pval, _, _ = stats.chi2_contingency(table)
    psi = psi_categorical(ref, cur)
    return {
        "feature": name, "type": "categorical", "psi": round(psi, 4), "test": "chi-square",
        "statistic": round(float(chi2), 3), "p_value": float(pval),
        "ref_mean": round(float(np.mean(ref)), 4), "cur_mean": round(float(np.mean(cur)), 4),
        "ref_median": round(float(np.median(ref)), 4), "cur_median": round(float(np.median(cur)), 4),
        "status": classify(psi, pval, p["psi_warn"], p["psi_critical"], p["ks_alpha"]),
    }


def binomial_share_test(observed_share: float, n: int, expected_share: float) -> float:
    """Two-sided p-value for an observed proportion vs. an expected one (normal approximation)."""
    se = np.sqrt(expected_share * (1 - expected_share) / max(n, 1))
    z = (observed_share - expected_share) / se if se > 0 else 0.0
    return float(2 * stats.norm.sf(abs(z)))
