"""Chronological evaluation of forecasting models (rolling origin, no leakage).

For each origin t (from ``min_train`` to n - h, every ``step`` periods), every model is
fitted on y[:t] only and forecasts y[t:t+h]. Errors are collected per model and
per horizon step, giving:

* MAE, RMSE over all (origin, step) pairs; MAPE only when every actual share is at
  least ``MAPE_MIN`` percentage points (MAPE explodes for tiny shares);
* MASE-style ratio: model MAE / naive MAE (< 1 means it beats carrying the last
  value forward);
* empirical prediction intervals: quantiles of the signed backtest errors at each
  horizon step, added to the final forecast. They are honest about the accuracy each
  model actually achieved on this series, whatever the model.

Batch evaluation over many skills:
    python -m backend.forecasting.evaluation --top 30
writes backend/evaluation/results/forecasting.json and docs/evaluation/forecasting.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time
from collections import defaultdict
from typing import Any

import numpy as np

from backend.config import PROJECT_ROOT
from backend.forecasting import models as fm

logger = logging.getLogger(__name__)
MAPE_MIN = 0.5  # percentage points


def rolling_origin(y: np.ndarray, factories: list, h: int, min_train: int, step: int = 1) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    n = len(y)
    origins = list(range(min_train, n - h + 1, step))
    errors: dict[str, list[list[float]]] = defaultdict(lambda: [[] for _ in range(h)])
    failed: dict[str, int] = defaultdict(int)
    names: dict[str, str] = {}
    for t in origins:
        train, test = y[:t], y[t:t + h]
        for f in factories:
            m = fm.make(f)
            names[m.name] = m.description
            try:
                pred = m.fit(train).predict(h)
            except Exception:
                failed[m.name] += 1
                continue
            for k in range(h):
                errors[m.name][k].append(float(test[k] - pred[k]))  # signed: actual - predicted
    out: dict[str, Any] = {}
    naive_mae = None
    for name, per_step in errors.items():
        flat = np.array([e for step_errs in per_step for e in step_errs])
        if flat.size == 0:
            continue
        mae = float(np.mean(np.abs(flat)))
        out[name] = {"description": names[name], "mae": mae, "rmse": float(np.sqrt(np.mean(flat ** 2))),
                     "mae_by_step": [float(np.mean(np.abs(s))) if s else None for s in per_step],
                     "errors_by_step": per_step, "folds": len(origins) - failed[name], "failed_folds": failed[name]}
        if name == "naive":
            naive_mae = mae
    actuals_ok = n and float(np.min(y[min_train:])) >= MAPE_MIN
    for name, r in out.items():
        r["relative_mae"] = r["mae"] / naive_mae if naive_mae else None
        if actuals_ok:
            ape = []
            for t_i, t in enumerate(origins):
                for k in range(h):
                    if t_i < len(r["errors_by_step"][k]):
                        ape.append(abs(r["errors_by_step"][k][t_i]) / y[t + k])
            r["mape"] = float(100 * np.mean(ape)) if ape else None
        else:
            r["mape"] = None
    return {"origins": len(origins), "horizon": h, "min_train": min_train, "models": out}


def empirical_interval(point: np.ndarray, errors_by_step: list[list[float]], level: float) -> tuple[list, list]:
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    lower, upper = [], []
    for k, p in enumerate(point):
        errs = errors_by_step[k] if k < len(errors_by_step) and errors_by_step[k] else [0.0]
        lower.append(float(max(p + np.quantile(errs, lo_q), 0.0)))  # a share cannot be negative
        upper.append(float(p + np.quantile(errs, hi_q)))
    return lower, upper


# ---------------------------------------------------------------------------- batch evaluation


def batch(dataset: str = "real", top: int = 30, h: int = 4) -> dict[str, Any]:
    from backend.analytics import queries as q
    from backend.forecasting.series import SOURCES, get_series

    f = q.Filters(source=SOURCES[dataset], skills_listed_only=dataset == "real", it_only=dataset != "real")
    skills = [s["skill"] for s in q.top_skills(f, limit=top)["skills"]]
    factories = fm.available("week" if dataset == "real" else "month")
    per_skill, wins = {}, defaultdict(int)
    rel: dict[str, list[float]] = defaultdict(list)
    t0 = time.monotonic()
    for sk in skills:
        s = get_series(dataset, sk)
        y = s.values
        min_train = max(12, len(y) // 2)
        res = rolling_origin(y, factories, h=h, min_train=min_train, step=1)
        ms = {k: {kk: v[kk] for kk in ("mae", "rmse", "mape", "relative_mae")} for k, v in res["models"].items()}
        best = min(ms, key=lambda k: ms[k]["mae"])
        wins[best] += 1
        for k, v in ms.items():
            if v["relative_mae"] is not None:
                rel[k].append(v["relative_mae"])
        per_skill[sk] = {"points": len(y), "origins": res["origins"], "best": best, "models": ms}
        logger.info("  %s: best %s", sk, best)
    summary = {k: {"wins": wins.get(k, 0), "median_relative_mae": float(np.median(v)),
                   "share_beating_naive": float(np.mean([x < 1 for x in v]))} for k, v in rel.items()}
    return {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "dataset": dataset,
            "skills": len(skills), "horizon": h, "frequency": "week" if dataset == "real" else "month",
            "summary": summary, "per_skill": per_skill, "seconds": round(time.monotonic() - t0, 1)}


def write_report(results: list[dict[str, Any]]) -> None:
    lines = ["# Forecasting evaluation", "",
             f"_Generated {results[0]['generated_at']} by `python -m backend.forecasting.evaluation`. "
             "Measured with rolling-origin backtests; nothing is estimated._", ""]
    for r in results:
        lines += [f"## {r['dataset']} · {r['skills']} most requested skills · {r['frequency']}ly shares · "
                  f"horizon {r['horizon']}", "",
                  "Each model is fitted only on data before each origin. Relative MAE = model MAE / naive MAE, so "
                  "below 1 means it beats carrying the last value forward.", "",
                  "| Model | Best on (skills) | Median relative MAE | Beats naive on |", "|---|---|---|---|"]
        for k, v in sorted(r["summary"].items(), key=lambda kv: kv[1]["median_relative_mae"]):
            lines.append(f"| {k} | {v['wins']} | {v['median_relative_mae']:.3f} | {v['share_beating_naive']:.0%} |")
        lines += ["", "<details><summary>Per skill (MAE in percentage points)</summary>", "",
                  "| Skill | Points | Best | " + " | ".join(sorted(r["summary"])) + " |",
                  "|---|---|---|" + "---|" * len(r["summary"])]
        for sk, v in r["per_skill"].items():
            lines.append(f"| {sk} | {v['points']} | {v['best']} | "
                         + " | ".join(f"{v['models'][m]['mae']:.3f}" if m in v["models"] else "–"
                                      for m in sorted(r["summary"])) + " |")
        lines += ["", "</details>", ""]
    path = PROJECT_ROOT / "docs" / "evaluation" / "forecasting.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--horizon", type=int, default=4)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    results = [batch("real", args.top, args.horizon), batch("original_synthetic", args.top, args.horizon)]
    out = PROJECT_ROOT / "backend" / "evaluation" / "results" / "forecasting.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_report(results)
    for r in results:
        print(r["dataset"], {k: (v["wins"], round(v["median_relative_mae"], 3)) for k, v in r["summary"].items()})


if __name__ == "__main__":
    main()
