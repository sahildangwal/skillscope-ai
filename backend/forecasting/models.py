"""Forecasting models behind one interface: ``fit(y)`` then ``predict(h)``.

Baselines matter: on short, noisy series a model must beat them to be useful.

  naive         last observed value
  mean          mean of the training series
  drift         last value + average historical change per period
  ses           simple exponential smoothing (statsmodels)
  holt_damped   Holt linear trend with damping (statsmodels): trends flatten out
  arima         ARIMA(p,d,q), order chosen by AIC on the training data only (p,q <= 2, d <= 1)
  prophet       Prophet with piecewise-linear trend, no seasonality (one year of data cannot
                identify yearly seasonality)
"""

from __future__ import annotations

import itertools
import logging
import warnings

import numpy as np

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


class Model:
    name = "base"
    description = ""

    def fit(self, y: np.ndarray) -> "Model":
        self.y = np.asarray(y, dtype=float)
        return self

    def predict(self, h: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def params(self) -> dict:
        return {}


class Naive(Model):
    name, description = "naive", "Last observed value carried forward"

    def predict(self, h):
        return np.repeat(self.y[-1], h)


class Mean(Model):
    name, description = "mean", "Historical mean"

    def predict(self, h):
        return np.repeat(self.y.mean(), h)


class Drift(Model):
    name, description = "drift", "Last value plus the average change per period"

    def predict(self, h):
        slope = (self.y[-1] - self.y[0]) / (len(self.y) - 1) if len(self.y) > 1 else 0.0
        return self.y[-1] + slope * np.arange(1, h + 1)


class SES(Model):
    name, description = "ses", "Simple exponential smoothing"

    def fit(self, y):
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        super().fit(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SimpleExpSmoothing(self.y, initialization_method="estimated").fit()
        return self

    def predict(self, h):
        return np.asarray(self.res.forecast(h))

    def params(self):
        return {"alpha": round(float(self.res.params["smoothing_level"]), 4)}


class HoltDamped(Model):
    name, description = "holt_damped", "Holt's linear trend with damping"

    def fit(self, y):
        from statsmodels.tsa.holtwinters import Holt

        super().fit(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = Holt(self.y, damped_trend=True, initialization_method="estimated").fit()
        return self

    def predict(self, h):
        return np.asarray(self.res.forecast(h))

    def params(self):
        p = self.res.params
        return {"alpha": round(float(p["smoothing_level"]), 4), "beta": round(float(p["smoothing_trend"]), 4),
                "phi": round(float(p["damping_trend"]), 4)}


class ARIMA(Model):
    name, description = "arima", "ARIMA with order selected by AIC on the training data"

    def fit(self, y):
        from statsmodels.tsa.arima.model import ARIMA as _ARIMA

        super().fit(y)
        best = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p, d, q in itertools.product(range(3), range(2), range(3)):
                try:
                    res = _ARIMA(self.y, order=(p, d, q), trend="c" if d == 0 else "n").fit()
                except Exception:
                    continue
                if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
                    best = (res.aic, (p, d, q), res)
        if best is None:
            raise RuntimeError("no ARIMA order could be fitted")
        self.aic, self.order, self.res = best
        return self

    def predict(self, h):
        return np.asarray(self.res.forecast(h))

    def params(self):
        return {"order": list(self.order), "aic": round(float(self.aic), 2)}


class ProphetModel(Model):
    name, description = "prophet", "Prophet (piecewise-linear trend, no seasonality)"

    def __init__(self, freq: str = "W-MON"):
        self.freq = freq

    def fit(self, y):
        import pandas as pd
        from prophet import Prophet

        super().fit(y)
        ds = pd.date_range("2000-01-03", periods=len(self.y), freq=self.freq)  # index-only: no calendar effects
        self.m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                         uncertainty_samples=0)
        self.m.fit(pd.DataFrame({"ds": ds, "y": self.y}))
        return self

    def predict(self, h):
        fut = self.m.make_future_dataframe(h, freq=self.freq, include_history=False)
        return self.m.predict(fut)["yhat"].to_numpy()


def available(freq: str = "week") -> list[type[Model] | object]:
    """Model factories. Prophet is included when it is installed."""
    out: list = [Naive, Mean, Drift, SES, HoltDamped, ARIMA]
    try:
        import prophet  # noqa: F401

        out.append(lambda: ProphetModel("W-MON" if freq == "week" else "MS"))
    except ImportError:
        pass
    return out


def make(factory) -> Model:
    return factory()
