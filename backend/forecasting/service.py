"""Forecast a skill's share of postings with every model, backtested, and store the runs.

The response gives each model's backtest metrics, its forecast with empirical 80% and
95% intervals, the history, growth by quarter or year, and plain-language limitations.
The model with the lowest backtest MAE is marked, but every model is shown: on short
series the ranking is fragile.

Results are stored in forecast_runs / forecast_points (one run per dataset, skill and
model, replaced when recomputed) and reused while the series has not changed.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
from typing import Any

import numpy as np
from sqlalchemy import delete, select

from backend.database.connection import session_scope
from backend.database.models import ForecastPoint, ForecastRun, Skill
from backend.forecasting import models as fm
from backend.forecasting.evaluation import empirical_interval, rolling_origin
from backend.forecasting.series import SOURCES, Series, get_series, growth_summary

logger = logging.getLogger(__name__)
DEFAULT_HORIZON = {"real": 8, "original_synthetic": 6}
_lock = threading.Lock()
_memo: dict[tuple, dict[str, Any]] = {}


def _step(s: Series) -> dt.timedelta | None:
    return dt.timedelta(weeks=1) if s.freq == "week" else None


def _future_periods(s: Series, h: int) -> list[dt.date]:
    last = s.periods[-1]
    if s.freq == "week":
        return [last + dt.timedelta(weeks=k) for k in range(1, h + 1)]
    out, y, m = [], last.year, last.month
    for _ in range(h):
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append(dt.date(y, m, 1))
    return out


def limitations(s: Series) -> list[str]:
    out = ["Forecasts are statistical extrapolations of past shares, not predictions of the job market. They "
           "cannot anticipate new technologies, economic shocks or changes in how postings are collected."]
    if s.dataset == "real":
        out.append(f"The real data covers 2023 only ({len(s.frame)} weekly points), so no yearly seasonality can be "
                   "learned and long horizons are not credible. Treat anything beyond a few weeks as illustrative.")
        out.append("Over 2023 the provider listed slightly fewer skills per posting, which affects every share.")
    else:
        out.append("The original dataset is synthetic with no real change over time: any model is fitting noise.")
    return out


def forecast(skill: str, dataset: str = "real", role: str | None = None, horizon: int | None = None,
             store: bool = True) -> dict[str, Any]:
    s = get_series(dataset, skill, role)
    y = s.values
    if len(y) < 16:
        raise ValueError(f"Only {len(y)} periods of data for {skill}; at least 16 are needed to backtest.")
    h = horizon or DEFAULT_HORIZON[dataset]
    key = (dataset, skill, role, h, len(y), round(float(y.sum()), 6))
    with _lock:
        if key in _memo:
            return _memo[key]
    factories = fm.available(s.freq)
    min_train = max(12, len(y) // 2)
    bt = rolling_origin(y, factories, h=h, min_train=min_train)
    future = _future_periods(s, h)
    out_models = {}
    for f in factories:
        m = fm.make(f)
        if m.name not in bt["models"]:
            continue
        try:
            point = m.fit(y).predict(h)
        except Exception:
            logger.exception("Model %s failed on the full series", m.name)
            continue
        point = np.maximum(point, 0.0)
        errs = bt["models"][m.name]["errors_by_step"]
        lo80, hi80 = empirical_interval(point, errs, 0.80)
        lo95, hi95 = empirical_interval(point, errs, 0.95)
        metrics = {k: bt["models"][m.name][k] for k in ("mae", "rmse", "mape", "relative_mae", "mae_by_step",
                                                         "folds")}
        out_models[m.name] = {
            "description": m.description, "params": m.params(), "metrics": metrics,
            "forecast": [{"period": p.isoformat(), "value": float(v), "lower80": a, "upper80": b, "lower95": c,
                          "upper95": d} for p, v, a, b, c, d in zip(future, point, lo80, hi80, lo95, hi95)]}
    best = min(out_models, key=lambda k: out_models[k]["metrics"]["mae"])
    result = {
        "skill": skill, "dataset": dataset, "role": role, "frequency": s.freq, "horizon": h,
        "history": [{"period": p.isoformat(), "value": float(v), "postings": int(n), "total": int(t)}
                    for p, v, n, t in zip(s.periods, y, s.frame["postings"], s.frame["total"])],
        "growth": growth_summary(s),
        "backtest": {"method": "rolling origin, expanding window", "origins": bt["origins"], "min_train": min_train,
                     "horizon": h},
        "models": out_models,
        "lowest_backtest_error": best,
        "beats_naive": out_models[best]["metrics"]["relative_mae"] < 1 if best != "naive" else False,
        "limitations": limitations(s),
        "unit": "percent of postings",
    }
    if store and role is None:
        try:
            _store(result, s)
        except Exception:
            logger.exception("Could not store forecast runs")
    with _lock:
        _memo[key] = result
    return result


def _store(result: dict[str, Any], s: Series) -> None:
    from backend.database.models import DataSource

    with session_scope() as db:
        source_id = db.scalar(select(DataSource.id).where(DataSource.key == SOURCES[s.dataset]))
        skill_id = db.scalar(select(Skill.id).where(Skill.canonical_name == s.skill))
        if source_id is None or skill_id is None:
            return
        db.execute(delete(ForecastRun).where(ForecastRun.source_id == source_id, ForecastRun.skill_id == skill_id))
        bt = result["backtest"]
        for name, m in result["models"].items():
            run = ForecastRun(source_id=source_id, skill_id=skill_id, model_name=name,
                              params={**m["params"], "horizon": bt["horizon"], "origins": bt["origins"],
                                      "frequency": s.freq},
                              train_start=s.periods[0], train_end=s.periods[-1],
                              test_start=s.periods[bt["min_train"]], test_end=s.periods[-1],
                              mae=m["metrics"]["mae"], rmse=m["metrics"]["rmse"], mape=m["metrics"]["mape"])
            run.points = [ForecastPoint(period=dt.date.fromisoformat(p["period"]), is_backtest=False, actual=None,
                                        predicted=p["value"], lower=p["lower95"], upper=p["upper95"])
                          for p in m["forecast"]]
            db.add(run)


def stored_runs(skill: str, dataset: str = "real") -> list[dict[str, Any]]:
    with session_scope() as db:
        rows = db.execute(
            select(ForecastRun).join(Skill, Skill.id == ForecastRun.skill_id)
            .where(Skill.canonical_name == skill)).scalars().all()
        return [{"model": r.model_name, "mae": r.mae, "rmse": r.rmse, "mape": r.mape, "created_at": str(r.created_at),
                 "train_end": str(r.train_end), "points": len(r.points)} for r in rows]
