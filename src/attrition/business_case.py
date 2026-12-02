"""Business case: what is the model worth to HR? (a transparent, parameterised estimate)

    python -m attrition.business_case
    python -m attrition.business_case --employees 5000 --replacement-cost 42000 --intervention-cost 800 --success-rate 0.15

The dataset contains **no cost data**, so replacement cost, intervention cost and intervention success rate are
*assumptions* you must replace with HR/finance numbers. What the data does provide, and what this module uses, is
how well the model concentrates leavers in the flagged group (precision at the flagged share, measured on
out-of-fold scores from the training reference sample).

Model of the programme
    flag the top ``flag_share`` of employees  ->  hold a retention intervention with each (cost per employee)
    an intervention keeps a would-be leaver with probability ``success_rate``
    every employee who stays avoids ``replacement_cost``
    value = leavers_in_flagged * success_rate * replacement_cost  -  flagged * intervention_cost
The *model's* contribution is the difference vs. flagging the same number of employees at random.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config

# --- ASSUMPTIONS (not in the dataset; override on the command line) ---------------------------------
DEFAULT_REPLACEMENT_SALARY_SHARE = 0.50   # replacing an employee costs ~50 % of annual salary (HR rule of thumb: 50-200 %)
DEFAULT_INTERVENTION_COST = 500.0         # cost of one retention conversation / action per flagged employee
DEFAULT_SUCCESS_RATE = 0.20               # share of would-be leavers an intervention actually keeps


@dataclass
class Scenario:
    flag_share: float
    employees: int
    flagged: float
    precision_model: float
    precision_ci95: tuple[float, float]
    precision_random: float
    lift: float
    leavers_caught_model: float
    leavers_caught_random: float
    retained_model: float
    net_value_model: float
    net_value_random: float
    net_value_no_model_gain: float          # model minus random targeting (same programme cost)
    break_even_success_rate: float          # success rate at which the programme just pays for itself


def precision_at(reference: pd.DataFrame, flag_share: float) -> tuple[float, int]:
    """Share of actual leavers among the top ``flag_share`` highest scores (out-of-fold reference sample)."""
    n = max(1, int(round(len(reference) * flag_share)))
    top = reference.sort_values("score", ascending=False).head(n)
    return float(top["y"].mean()), n


def evaluate_scenario(reference: pd.DataFrame, employees: int, flag_share: float, replacement_cost: float,
                      intervention_cost: float, success_rate: float) -> Scenario:
    base = float(reference["y"].mean())
    p, n_ref = precision_at(reference, flag_share)
    half = 1.96 * math.sqrt(p * (1 - p) / n_ref)
    flagged = employees * flag_share
    caught_m, caught_r = flagged * p, flagged * base
    cost = flagged * intervention_cost
    value_m = caught_m * success_rate * replacement_cost - cost
    value_r = caught_r * success_rate * replacement_cost - cost
    return Scenario(
        flag_share=flag_share, employees=employees, flagged=flagged, precision_model=p,
        precision_ci95=(p - half, p + half), precision_random=base, lift=p / base,
        leavers_caught_model=caught_m, leavers_caught_random=caught_r,
        retained_model=caught_m * success_rate, net_value_model=value_m, net_value_random=value_r,
        net_value_no_model_gain=value_m - value_r,
        break_even_success_rate=intervention_cost / (p * replacement_cost),
    )


def run(employees: int = 1000, flag_shares=(0.05, 0.10, 0.20, 0.30), replacement_cost: float | None = None,
        intervention_cost: float = DEFAULT_INTERVENTION_COST, success_rate: float = DEFAULT_SUCCESS_RATE) -> dict:
    ref = pd.read_csv(config.REFERENCE_PATH)
    if replacement_cost is None:
        replacement_cost = ref["MonthlySalary"].mean() * 12 * DEFAULT_REPLACEMENT_SALARY_SHARE
    scenarios = [evaluate_scenario(ref, employees, k, replacement_cost, intervention_cost, success_rate)
                 for k in flag_shares]
    return {
        "assumptions": {"employees": employees, "replacement_cost": round(replacement_cost, 2),
                        "intervention_cost": intervention_cost, "success_rate": success_rate,
                        "note": "replacement_cost / intervention_cost / success_rate are assumptions, "
                                "NOT derived from the data; replace with HR / finance figures."},
        "base_attrition_rate": float(ref["y"].mean()),
        "scenarios": [asdict(s) for s in scenarios],
    }


def sensitivity(employees: int, flag_share: float, replacement_cost: float, intervention_cost: float,
                success_rates=(0.05, 0.10, 0.20, 0.30)) -> pd.DataFrame:
    ref = pd.read_csv(config.REFERENCE_PATH)
    rows = []
    for sr in success_rates:
        s = evaluate_scenario(ref, employees, flag_share, replacement_cost, intervention_cost, sr)
        rows.append({"success_rate": sr, "net_value_model": s.net_value_model,
                     "net_value_random": s.net_value_random, "model_gain": s.net_value_no_model_gain})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--employees", type=int, default=1000)
    ap.add_argument("--replacement-cost", type=float, default=None,
                    help="cost of replacing one leaver (default: 50%% of the average annual salary in the data)")
    ap.add_argument("--intervention-cost", type=float, default=DEFAULT_INTERVENTION_COST)
    ap.add_argument("--success-rate", type=float, default=DEFAULT_SUCCESS_RATE)
    args = ap.parse_args()
    out = run(args.employees, replacement_cost=args.replacement_cost, intervention_cost=args.intervention_cost,
              success_rate=args.success_rate)
    print(json.dumps(out, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else float(o)))


if __name__ == "__main__":
    main()
