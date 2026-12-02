"""Model monitoring job: data quality, feature drift, prediction drift, performance, alerts.

    python -m attrition.monitoring.monitor                      # one pass over the last 7 days
    python -m attrition.monitoring.monitor --window-hours 24    # shorter window
    python -m attrition.monitoring.monitor --watch 3600         # run forever, once per hour
    python -m attrition.monitoring.monitor --fail-on critical   # non-zero exit code for schedulers / CI

Each run writes ``monitoring/reports/latest.json`` (+ a timestamped copy and ``latest.md``), appends every
warning/critical finding to ``monitoring/alerts.jsonl`` and, if ``ALERT_WEBHOOK_URL`` is set, posts a
Slack-compatible message.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from scipy import stats

from .. import config
from ..config import FEATURE_LIMITS, MODEL_FEATURES, PARAMS
from ..data import load_labelled_predictions, load_prediction_log
from ..modeling import bootstrap_auc, topk_metrics
from . import drift

SEVERITY = {"ok": 0, "skipped": 0, "info": 0, "warning": 1, "critical": 2}


def _py(o):
    """JSON-safe conversion of numpy / pandas scalars."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    raise TypeError(f"not serialisable: {type(o)}")


def _detail(result: dict) -> dict:
    """Drift result minus the key that clashes with _check()'s own ``status`` parameter."""
    return {k: v for k, v in result.items() if k != "status"}


def _check(name, status, message, value=None, threshold=None, **details) -> dict:
    return {"check": name, "status": status, "message": message, "value": value, "threshold": threshold,
            "details": details}


# ---------------------------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------------------------
def check_model_age(card: dict, now: datetime, p: dict) -> dict:
    age = (now - datetime.fromisoformat(card["trained_at"])).days
    status = "warning" if age > p["max_model_age_days"] else "ok"
    msg = f"Model {card['model_id']} is {age} days old (limit {p['max_model_age_days']})."
    return _check("model_age", status, msg, age, p["max_model_age_days"])


def check_volume(cur: pd.DataFrame, prev: pd.DataFrame, p: dict) -> dict:
    n, n_prev = len(cur), len(prev)
    if n_prev >= p["min_samples"] and n < p["volume_drop_warn"] * n_prev:
        return _check("traffic_volume", "warning",
                      f"Prediction volume fell to {n} from {n_prev} in the previous window (upstream outage?).", n, n_prev)
    return _check("traffic_volume", "ok", f"{n} predictions in window ({n_prev} in previous window).", n, n_prev)


def check_data_quality(cur: pd.DataFrame) -> list[dict]:
    bad = pd.Series(False, index=cur.index)
    for col, (lo, hi) in FEATURE_LIMITS.items():
        bad |= cur[col].isna() | ~cur[col].between(lo, hi)
    rate = float(bad.mean())
    status = "critical" if rate > 0.05 else "warning" if rate > 0.01 else "ok"
    out = [_check("data_quality", status, f"{rate:.2%} of scored records have missing / out-of-range features.",
                  round(rate, 4), 0.01)]
    versions = cur["model_version"].value_counts().to_dict() if "model_version" in cur else {}
    out.append(_check("model_versions_in_window", "info", f"Model versions seen: {versions}", len(versions)))
    return out


def check_feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, p: dict) -> list[dict]:
    checks = []
    for feat in MODEL_FEATURES:
        fn = drift.categorical_drift if feat == "PerformanceRating" else drift.numeric_drift
        r = fn(feat, ref[feat], cur[feat], p)
        msg = (f"{feat}: PSI={r['psi']:.3f}, {r['test']} p={r['p_value']:.2g}, "
               f"mean {r['ref_mean']:.2f} -> {r['cur_mean']:.2f}")
        checks.append(_check(f"feature_drift:{feat}", r["status"], msg, r["psi"], p["psi_warn"], **_detail(r)))
    return checks


def check_prediction_drift(ref: pd.DataFrame, cur: pd.DataFrame, card: dict, p: dict) -> list[dict]:
    exp_high = card["risk_policy"]["high_pct"]
    obs_high = float((cur["risk_level"] == "High").mean())
    pval = drift.binomial_share_test(obs_high, len(cur), exp_high)
    gap = abs(obs_high - exp_high)
    status = ("critical" if gap >= p["high_risk_share_critical"] and pval < p["ks_alpha"] else
              "warning" if gap >= p["high_risk_share_warn"] and pval < p["ks_alpha"] else "ok")
    out = [_check("prediction_drift:high_risk_share", status,
                  f"{obs_high:.1%} of employees scored High risk (expected {exp_high:.0%}, p={pval:.2g}).",
                  round(obs_high, 4), exp_high, expected=exp_high, observed=obs_high, p_value=pval)]
    r = drift.numeric_drift("probability", ref["score"], cur["probability"], p)
    out.append(_check("prediction_drift:score_distribution", r["status"],
                      f"Predicted probability: PSI={r['psi']:.3f}, KS p={r['p_value']:.2g}, "
                      f"mean {r['ref_mean']:.3f} -> {r['cur_mean']:.3f}", r["psi"], p["psi_warn"], **_detail(r)))
    return out


def check_risk_surge(cur: pd.DataFrame, p: dict) -> dict:
    """Sudden increase in predicted risk: last 24 h vs. the rest of the window (Welch t-test)."""
    cutoff = cur["timestamp"].max() - timedelta(hours=24)
    recent, earlier = cur[cur["timestamp"] > cutoff]["probability"], cur[cur["timestamp"] <= cutoff]["probability"]
    if len(recent) < 50 or len(earlier) < 50:
        return _check("prediction_drift:recent_surge", "skipped", "Not enough data to compare last 24 h.")
    t = stats.ttest_ind(recent, earlier, equal_var=False)
    delta = float(recent.mean() - earlier.mean())
    status = "warning" if delta >= 0.02 and t.pvalue < p["ks_alpha"] else "ok"
    return _check("prediction_drift:recent_surge", status,
                  f"Mean predicted risk last 24 h {recent.mean():.3f} vs earlier {earlier.mean():.3f} "
                  f"(delta {delta:+.3f}, p={t.pvalue:.2g}).", round(delta, 4), 0.02)


def check_performance(labelled: pd.DataFrame, card: dict, p: dict, n_boot: int) -> list[dict]:
    if len(labelled) < p["min_labels"] or labelled["y"].nunique() < 2:
        return [_check("performance", "skipped",
                       f"{len(labelled)} labelled outcomes (need {p['min_labels']} with both classes).", len(labelled))]
    auc, lo, hi = bootstrap_auc(labelled["y"], labelled["probability"], n_boot=n_boot)
    base_auc = card["metrics"]["test"]["roc_auc"]
    if hi < p["auc_floor"] or hi < base_auc - p["auc_drop_critical"]:
        status = "critical"
    elif hi < base_auc - p["auc_drop_warn"]:
        status = "warning"
    else:
        status = "ok"
    k = card["risk_policy"]["high_pct"]
    top = topk_metrics(labelled["y"], labelled["probability"], k)
    base_lift = card["metrics"]["test"][f"lift_top{int(k * 100)}"]
    msg = (f"Live ROC-AUC {auc:.3f} (95% CI {lo:.3f}-{hi:.3f}) vs {base_auc:.3f} at training; "
           f"lift in top {k:.0%}: {top['lift']:.2f}x (training {base_lift:.2f}x); n={len(labelled)}.")
    out = [_check("performance:roc_auc", status, msg, round(auc, 4), round(base_auc - p["auc_drop_warn"], 4),
                  auc=auc, ci_low=lo, ci_high=hi, baseline=base_auc, n=len(labelled), **{f"top_{k}": top})]
    # calibration-in-the-large + base-rate shift = "behaviour has changed"
    obs, pred, n = float(labelled["y"].mean()), float(labelled["probability"].mean()), len(labelled)
    pval = drift.binomial_share_test(obs, n, pred)
    gap = obs - pred
    cal = "warning" if abs(gap) >= 0.05 and pval < p["ks_alpha"] else "ok"
    out.append(_check("performance:calibration", cal,
                      f"Observed attrition {obs:.1%} vs mean predicted {pred:.1%} (gap {gap:+.1%}, p={pval:.2g}).",
                      round(gap, 4), 0.05, observed=obs, predicted=pred, p_value=pval))
    return out


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------
def run_monitoring(window_hours: float | None = 168, now: datetime | None = None, notify: bool = True,
                   write: bool = True, card: dict | None = None, reference: pd.DataFrame | None = None) -> dict:
    p = PARAMS["monitoring"]
    now = now or datetime.now(timezone.utc)
    card = card or json.loads(config.MODEL_CARD_PATH.read_text(encoding="utf-8"))
    reference = reference if reference is not None else pd.read_csv(config.REFERENCE_PATH)

    preds = load_prediction_log()
    labelled_all = load_labelled_predictions()
    if window_hours:
        start = now - timedelta(hours=window_hours)
        prev_start = start - timedelta(hours=window_hours)
        cur = preds[(preds["timestamp"] > start) & (preds["timestamp"] <= now)] if len(preds) else preds
        prev = preds[(preds["timestamp"] > prev_start) & (preds["timestamp"] <= start)] if len(preds) else preds
        lab = labelled_all[(labelled_all["timestamp"] > start) & (labelled_all["timestamp"] <= now)] \
            if len(labelled_all) else labelled_all
    else:
        cur, prev, lab = preds, preds.iloc[0:0], labelled_all

    checks = [check_model_age(card, now, p)]
    if len(cur) == 0:
        checks.append(_check("traffic_volume", "warning" if len(preds) else "info",
                             "No predictions in the monitoring window.", 0))
    else:
        checks.append(check_volume(cur, prev, p))
        checks += check_data_quality(cur)
        if len(cur) >= p["min_samples"]:
            checks += check_feature_drift(reference, cur, p)
            checks += check_prediction_drift(reference, cur, card, p)
            checks.append(check_risk_surge(cur, p))
        else:
            checks.append(_check("drift_tests", "skipped",
                                 f"{len(cur)} predictions in window; need {p['min_samples']} for drift tests.", len(cur)))
        checks += check_performance(lab, card, p, PARAMS["retraining"]["bootstrap_iterations"])

    overall = max((c["status"] for c in checks), key=lambda s: SEVERITY[s])
    retrain_reasons = [
        f"{c['check']}: {c['message']}" for c in checks
        if c["status"] == "critical" or (c["check"] == "model_age" and c["status"] == "warning")
        or (c["check"].startswith("performance:roc_auc") and c["status"] == "warning")
    ]
    report = {
        "generated_at": now.isoformat(), "model_id": card["model_id"], "window_hours": window_hours,
        "n_predictions": int(len(cur)), "n_labelled": int(len(lab)), "overall_status": overall,
        "recommend_retraining": bool(retrain_reasons), "retraining_reasons": retrain_reasons,
        "summary": {s: sum(c["status"] == s for c in checks) for s in ("ok", "warning", "critical", "skipped", "info")},
        "checks": checks,
        "daily": _daily_series(cur),
    }
    if write:
        _write_outputs(report, now)
        _emit_alerts(report, notify)
    return report


def _daily_series(cur: pd.DataFrame) -> list[dict]:
    if len(cur) == 0:
        return []
    d = cur.assign(day=cur["timestamp"].dt.strftime("%Y-%m-%d")).groupby("day").agg(
        n=("probability", "size"), mean_probability=("probability", "mean"),
        high_risk_share=("risk_level", lambda s: (s == "High").mean()),
        mean_tenure=("TenureYears", "mean"), mean_salary=("MonthlySalary", "mean")).round(4).reset_index()
    return d.to_dict("records")


def to_markdown(report: dict) -> str:
    icon = {"ok": "OK", "warning": "WARNING", "critical": "CRITICAL", "skipped": "skipped", "info": "info"}
    lines = [f"# Model monitoring report", "",
             f"- Generated: {report['generated_at']}", f"- Model: `{report['model_id']}`",
             f"- Window: last {report['window_hours']} h | predictions: {report['n_predictions']} | "
             f"labelled outcomes: {report['n_labelled']}",
             f"- **Overall status: {icon[report['overall_status']]}**",
             f"- **Retraining recommended: {'YES' if report['recommend_retraining'] else 'no'}**", ""]
    if report["retraining_reasons"]:
        lines += ["## Reasons", *[f"- {r}" for r in report["retraining_reasons"]], ""]
    lines += ["## Checks", "", "| Status | Check | Detail |", "|---|---|---|"]
    for c in report["checks"]:
        lines.append(f"| {icon[c['status']]} | `{c['check']}` | {c['message']} |")
    return "\n".join(lines) + "\n"


def _write_outputs(report: dict, now: datetime) -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, default=_py)
    config.LATEST_REPORT.write_text(text, encoding="utf-8")
    (config.REPORT_DIR / f"report_{now.strftime('%Y%m%d_%H%M%S')}.json").write_text(text, encoding="utf-8")
    (config.REPORT_DIR / "latest.md").write_text(to_markdown(report), encoding="utf-8")


def _emit_alerts(report: dict, notify: bool) -> None:
    findings = [c for c in report["checks"] if c["status"] in ("warning", "critical")]
    if not findings:
        return
    config.ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.ALERT_LOG, "a", encoding="utf-8") as fh:
        for c in findings:
            fh.write(json.dumps({"timestamp": report["generated_at"], "severity": c["status"].upper(),
                                 "check": c["check"], "message": c["message"], "model_id": report["model_id"],
                                 "value": c["value"], "threshold": c["threshold"]}, default=_py) + "\n")
    if notify and config.ALERT_WEBHOOK_URL:
        lines = [f"*Attrition model alert: {report['overall_status'].upper()}* (model `{report['model_id']}`)"]
        lines += [f"- [{c['status'].upper()}] {c['message']}" for c in findings]
        if report["recommend_retraining"]:
            lines.append("Retraining recommended: `python -m attrition.retrain`")
        try:
            requests.post(config.ALERT_WEBHOOK_URL, json={"text": "\n".join(lines)}, timeout=10)
        except requests.RequestException as exc:  # never let alert delivery break the monitor
            print(f"[monitor] webhook delivery failed: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-hours", type=float, default=168, help="0 = all logged predictions")
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS", help="repeat every N seconds")
    ap.add_argument("--fail-on", choices=["warning", "critical"], default=None)
    ap.add_argument("--no-notify", action="store_true")
    args = ap.parse_args()
    while True:
        rep = run_monitoring(window_hours=args.window_hours or None, notify=not args.no_notify)
        print(to_markdown(rep))
        if not args.watch:
            break
        time.sleep(args.watch)
    if args.fail_on and SEVERITY[rep["overall_status"]] >= SEVERITY[args.fail_on]:
        return 2 if rep["overall_status"] == "critical" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
