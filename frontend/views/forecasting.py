"""Forecasting Centre (planned, Phase 9)."""

from frontend.components import ui

ui.planned(
    "Forecasting Centre", "Phase 9",
    "Forecast the share of postings asking for a skill, with prediction intervals and measured backtest error.",
    ["Weekly and monthly series per skill (real dataset: 2023 only, about 52 weekly points)",
     "Compare a naive baseline, exponential smoothing, ARIMA and Prophet; no model is chosen by default",
     "Chronological backtesting reporting MAE, RMSE and MAPE",
     "Clear statements of limitations. Forecasts are not guarantees, and one year of data limits the horizon"],
    "the monthly skill statistics and the statistically tested trends already on the Skill Trends page.")
