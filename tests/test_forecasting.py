"""Forecasting (Phase 9): models, leakage-free backtesting, intervals, SQL series and the API."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from backend.forecasting import models as fm
from backend.forecasting.evaluation import empirical_interval, rolling_origin
from backend.forecasting.series import Series, growth_summary
from tests.conftest import requires_db
from tests.test_ingestion import db, jobs_row, write_csv  # noqa: F401  (fixture)


# ----------------------------------------------------------------------------- models


def test_baselines_on_hand_checked_series():
    y = np.array([1.0, 2.0, 4.0, 5.0])
    assert fm.Naive().fit(y).predict(3).tolist() == [5, 5, 5]
    assert fm.Mean().fit(y).predict(2).tolist() == [3, 3]
    assert fm.Drift().fit(y).predict(2).tolist() == pytest.approx([6.333333, 7.666667])  # slope (5-1)/3


def test_statistical_models_fit_and_forecast():
    rng = np.random.default_rng(0)
    y = 10 + rng.normal(0, 0.5, 30)
    for cls in (fm.SES, fm.HoltDamped, fm.ARIMA):
        m = cls().fit(y)
        p = m.predict(4)
        assert p.shape == (4,) and np.all(np.isfinite(p))
        assert abs(p.mean() - 10) < 2
        assert m.params()
    assert set(fm.ARIMA().fit(y).params()) == {"order", "aic"}


# ----------------------------------------------------------------------------- backtesting


def test_rolling_origin_errors_are_exact_on_a_linear_series():
    y = np.arange(20, dtype=float)
    r = rolling_origin(y, [fm.Naive, fm.Drift, fm.Mean], h=3, min_train=10)
    assert r["origins"] == 8  # t = 10..17
    naive = r["models"]["naive"]
    assert naive["mae_by_step"] == pytest.approx([1, 2, 3])  # last value lags by k on y = t
    assert naive["mae"] == pytest.approx(2.0)
    assert r["models"]["drift"]["mae"] == pytest.approx(0.0)  # drift is exact on a line
    assert r["models"]["drift"]["relative_mae"] == pytest.approx(0.0)
    assert naive["relative_mae"] == pytest.approx(1.0)
    assert r["models"]["mean"]["relative_mae"] > 1
    assert all(e > 0 for errs in naive["errors_by_step"] for e in errs)  # signed: actual - predicted


def test_rolling_origin_never_sees_the_future():
    seen: list[int] = []

    class Spy(fm.Naive):
        name = "spy"

        def fit(self, y):
            seen.append(len(y))
            return super().fit(y)

    y = np.arange(30, dtype=float)
    y[24:] = 1e6  # a future spike: any leak would show up in the training data
    r = rolling_origin(y, [Spy], h=4, min_train=12)
    assert seen == list(range(12, 27))
    assert max(seen) <= len(y) - 4
    assert r["models"]["spy"]["folds"] == 15


def test_failed_model_folds_are_counted_not_hidden():
    class Broken(fm.Model):
        name = "broken"

        def predict(self, h):
            raise RuntimeError

    r = rolling_origin(np.ones(20) * 5, [fm.Naive, Broken], h=2, min_train=10)
    assert "broken" not in r["models"]
    assert r["models"]["naive"]["mae"] == 0


def test_mape_only_when_shares_are_large_enough():
    big = rolling_origin(np.linspace(5, 6, 20), [fm.Naive], h=2, min_train=10)
    assert big["models"]["naive"]["mape"] is not None and big["models"]["naive"]["mape"] > 0
    tiny = rolling_origin(np.linspace(0.1, 0.3, 20), [fm.Naive], h=2, min_train=10)
    assert tiny["models"]["naive"]["mape"] is None


def test_empirical_interval_quantiles_and_clipping():
    errs = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0]]
    lo, hi = empirical_interval(np.array([5.0, 5.0]), errs, 0.80)
    assert lo == pytest.approx([4.2, 3.4]) and hi == pytest.approx([5.8, 6.6])
    lo, hi = empirical_interval(np.array([0.5, 0.5]), errs, 0.95)
    assert lo[1] == 0.0  # a share cannot be negative
    lo80, hi80 = empirical_interval(np.array([5.0, 5.0]), errs, 0.80)
    lo95, hi95 = empirical_interval(np.array([5.0, 5.0]), errs, 0.95)
    assert all(a <= b for a, b in zip(lo95, lo80)) and all(a >= b for a, b in zip(hi95, hi80))


def test_growth_summary_pools_postings_not_averages_shares():
    frame = pd.DataFrame({"period": [dt.date(2023, 1, 2), dt.date(2023, 3, 27), dt.date(2023, 4, 3)],
                          "postings": [1, 9, 5], "total": [10, 10, 100]})
    frame["share"] = 100 * frame["postings"] / frame["total"]
    g = growth_summary(Series("real", "Python", None, "week", frame))
    assert g["granularity"] == "quarter"
    q1, q2 = g["periods"]
    assert q1["period"] == "2023-Q1" and q1["share"] == pytest.approx(50.0)  # 10/20, not mean(10%, 90%)
    assert q2["share"] == pytest.approx(5.0)
    assert q2["change_pct_points"] == pytest.approx(-45.0)
    assert q2["relative_change"] == pytest.approx(-0.9)


# ----------------------------------------------------------------------------- SQL series + service + API

MONDAY = dt.date(2023, 1, 2)


def _rows(weeks=20):
    rows = []
    for i in range(weeks):
        day = (MONDAY + dt.timedelta(weeks=i, days=2)).isoformat() + " 10:00:00"  # Wednesdays
        rows.append(jobs_row(skills="['python', 'sql']" if i % 2 == 0 else "['python', 'aws']", date=day,
                             company_name=f"A{i}"))
        rows.append(jobs_row(skills="['python']", date=day, company_name=f"B{i}"))
    return rows


@pytest.fixture
def weekly(db, tmp_path, monkeypatch):  # noqa: F811
    from backend.analytics.aggregations import compute_all
    from backend.forecasting import service
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy

    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", _rows()))
    sync_taxonomy()
    extract_pending()
    compute_all()
    monkeypatch.setattr(fm, "available", lambda freq="week": [fm.Naive, fm.Mean, fm.Drift, fm.SES])
    service._memo.clear()
    yield
    service._memo.clear()


@requires_db
def test_weekly_series_from_sql_drops_partial_weeks(weekly):
    from backend.forecasting.series import UnknownSkill, get_series

    s = get_series("real", "SQL")
    # Data runs Wed 4 Jan to Wed 17 May: the first and last weeks are incomplete and dropped.
    assert len(s.frame) == 18
    assert s.periods[0] == MONDAY + dt.timedelta(weeks=1)
    assert s.frame["total"].tolist() == [2] * 18
    assert s.values.tolist() == [0.0, 50.0] * 9  # weeks 1..18: SQL only in even weeks
    assert get_series("real", "Python").values.tolist() == [100.0] * 18
    with pytest.raises(UnknownSkill):
        get_series("real", "No Such Skill")


@requires_db
def test_forecast_service_backtests_every_model_and_stores_runs(weekly):
    from backend.database.connection import session_scope
    from backend.database.models import ForecastRun
    from backend.forecasting import service

    r = service.forecast("SQL", horizon=4)
    assert set(r["models"]) == {"naive", "mean", "drift", "ses"}
    assert r["backtest"] == {"method": "rolling origin, expanding window", "origins": 3, "min_train": 12,
                             "horizon": 4}
    # An alternating 0/50 series: the mean (25) misses by exactly 25 every time; naive misses by 50 or 0.
    assert r["models"]["mean"]["metrics"]["mae"] == pytest.approx(25.0, abs=1.5)
    for m in r["models"].values():
        assert len(m["forecast"]) == 4
        for p in m["forecast"]:
            assert 0 <= p["lower95"] <= p["lower80"] <= p["upper80"] <= p["upper95"]
    assert r["history"][0]["postings"] == 0 and r["history"][1]["postings"] == 1
    assert r["models"]["naive"]["forecast"][0]["period"] == (MONDAY + dt.timedelta(weeks=19)).isoformat()
    assert r["limitations"]
    with session_scope() as s:
        runs = s.query(ForecastRun).all()
        assert len(runs) == 4 and all(len(run.points) == 4 for run in runs)
    service._memo.clear()
    service.forecast("SQL", horizon=4)
    with session_scope() as s:
        assert s.query(ForecastRun).count() == 4  # replaced, not duplicated


@requires_db
def test_forecast_api(weekly):
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as c:
        ok = c.get("/api/forecast/skill/Python", params={"horizon": 2})
        assert ok.status_code == 200
        body = ok.json()
        assert body["unit"] == "percent of postings" and body["horizon"] == 2
        assert body["models"]["naive"]["forecast"][0]["value"] == pytest.approx(100.0)
        assert c.get("/api/forecast/skill/No Such Skill").status_code == 404
        assert c.get("/api/forecast/skill/Python", params={"horizon": 40}).status_code == 422
        short = c.get("/api/forecast/skill/Python", params={"dataset": "original_synthetic"})
        assert short.status_code == 422  # no synthetic postings in this fixture
        assert c.get("/api/forecast/skill/Python/runs").status_code == 200
