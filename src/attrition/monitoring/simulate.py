"""Traffic simulator: produces realistic prediction / outcome logs so monitoring and alerting can be demonstrated
and tested without waiting for months of production traffic.

    python -m attrition.monitoring.simulate --scenario stable
    python -m attrition.monitoring.simulate --scenario covariate_shift    # hiring wave + pay freeze
    python -m attrition.monitoring.simulate --scenario concept_drift      # attrition drivers change

Scenarios (employees are sampled from the **held-out test split**, never from training data)
    stable           same population, labels from the real data -> no alert expected
    covariate_shift  many new joiners (tenure x0.4), salary -12 %, higher ratings; labels follow the model's
                     own probabilities (the model is still right, but its inputs changed) -> feature drift alerts
    concept_drift    inputs unchanged, but attrition drivers flip and base rate rises (e.g. reorg, competitor
                     poaching) -> performance / calibration alerts
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..config import FEATURE_LIMITS, MODEL_FEATURES
from ..data import load_training_data, split_data
from ..predictor import ModelService

SCENARIOS = ("stable", "covariate_shift", "concept_drift")


def _shift_covariates(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df["TenureYears"] = (df["TenureYears"] * 0.4).round(1)
    df["MonthlySalary"] = df["MonthlySalary"] * 0.88
    df["PerformanceRating"] = np.clip(df["PerformanceRating"] + rng.choice([0, 1], len(df), p=[0.5, 0.5]), 1, 5)
    return df


def simulate(scenario: str = "stable", n: int = 3000, days: int = 7, label_fraction: float = 0.7,
             seed: int = 7, out_dir: Path | None = None, service: ModelService | None = None,
             now: datetime | None = None, source: pd.DataFrame | None = None) -> dict:
    """Write ``n`` scored employees spread over ``days`` days (ending now) plus delayed ground-truth outcomes."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    rng = np.random.default_rng(seed)
    svc = service or ModelService()
    now = now or datetime.now(timezone.utc)
    if source is None:
        _, test_df = split_data(load_training_data())
        source = test_df
    pool = source.sample(n=n, replace=n > len(source), random_state=seed).reset_index(drop=True)
    feats = pool[MODEL_FEATURES].copy()
    if scenario == "covariate_shift":
        feats = _shift_covariates(feats, rng)
    for col, (lo, hi) in FEATURE_LIMITS.items():
        feats[col] = feats[col].clip(lo, hi)
    scored = svc.predict_frame(feats)
    probs = scored["attrition_probability"].round(4).to_numpy()

    if scenario == "stable":
        y = pool["y"].to_numpy()
    elif scenario == "covariate_shift":
        y = (rng.random(n) < probs).astype(int)  # the model's world is still true
    else:  # concept_drift: drivers invert and base rate rises
        p_true = np.clip(0.38 - 2.0 * (probs - probs.mean()), 0.02, 0.95)
        y = (rng.random(n) < p_true).astype(int)

    out_dir = Path(out_dir or config.MONITORING_DIR)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    pred_path, out_path = out_dir / "logs" / "predictions.jsonl", out_dir / "logs" / "outcomes.jsonl"
    ts = [now - timedelta(seconds=float(s)) for s in rng.uniform(60, days * 86400 - 60, n)]
    labelled = rng.random(n) < label_fraction
    with open(pred_path, "a", encoding="utf-8") as fp, open(out_path, "a", encoding="utf-8") as fo:
        for i in range(n):
            rid = uuid.uuid4().hex
            fp.write(json.dumps({"timestamp": ts[i].isoformat(), "request_id": rid, "employee_id": f"SIM-{i}",
                                 "model_version": svc.version, **feats.iloc[i].to_dict(),
                                 "probability": float(probs[i]), "risk_level": scored.iloc[i]["risk_level"]}) + "\n")
            if labelled[i]:
                fo.write(json.dumps({"timestamp": (ts[i] + timedelta(hours=1)).isoformat(), "request_id": rid,
                                     "employee_id": f"SIM-{i}", "left": bool(y[i])}) + "\n")
    return {"scenario": scenario, "n": n, "labelled": int(labelled.sum()), "attrition_rate": float(y.mean()),
            "mean_probability": float(probs.mean()), "out_dir": str(out_dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, default="stable")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None, help="monitoring directory (default: monitoring/)")
    args = ap.parse_args()
    print(json.dumps(simulate(args.scenario, args.n, args.days, out_dir=args.out), indent=2))


if __name__ == "__main__":
    main()
