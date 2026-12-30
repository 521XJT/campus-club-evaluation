# -*- coding: utf-8 -*-
# ARIMA 时间序列预测：预测月度场地预约量与经费需求。
# 流程：ADF 平稳性检验 -> 确定差分阶数 d -> AIC 网格搜索 (p,d,q) -> 拟合 -> 预测 -> 回测评估。
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")


def check_stationarity(series: Sequence[float], alpha: float = 0.05) -> Dict[str, object]:
    """ADF 单位根检验：p 值小于 alpha 视为平稳。"""
    values = pd.Series(series).dropna().astype(float)
    if len(values) < 8:
        return {"adf_stat": None, "p_value": None, "stationary": None,
                "message": "样本量不足（建议至少 24 个月数据）"}
    stat, p_value, used_lag, nobs, critical, _ = adfuller(values, autolag="AIC")
    return {
        "adf_stat": round(float(stat), 4),
        "p_value": round(float(p_value), 4),
        "used_lag": int(used_lag),
        "nobs": int(nobs),
        "critical_values": {k: round(float(v), 4) for k, v in critical.items()},
        "stationary": bool(p_value < alpha),
    }


def choose_d(series: Sequence[float], max_d: int = 2) -> int:
    """依据平稳性检验确定差分阶数 d。"""
    values = pd.Series(series).dropna().astype(float)
    if check_stationarity(values).get("stationary") is True:
        return 0
    for d in range(1, max_d + 1):
        diff = values.diff(d).dropna()
        if check_stationarity(diff).get("stationary") is True:
            return d
    return max_d


def auto_arima_order(series: Sequence[float],
                     max_p: int = 3,
                     max_q: int = 3,
                     max_d: int = 2) -> Dict[str, object]:
    """AIC 网格搜索最优 (p,d,q)。"""
    values = pd.Series(series).dropna().astype(float)
    d = choose_d(values, max_d=max_d)
    best_order: Optional[Tuple[int, int, int]] = None
    best_aic = float("inf")
    trials: List[Dict[str, object]] = []

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            if p == 0 and q == 0 and d == 0:
                continue
            try:
                model = ARIMA(values, order=(p, d, q)).fit()
                aic = float(model.aic)
                trials.append({"order": [p, d, q], "aic": round(aic, 4)})
                if aic < best_aic:
                    best_aic = aic
                    best_order = (p, d, q)
            except Exception:  # noqa: BLE001 - 个别阶数不收敛时跳过
                continue

    if best_order is None:
        best_order = (1, max(d, 1), 1)
        best_aic = float("nan")
    trials.sort(key=lambda t: t["aic"] if t["aic"] == t["aic"] else float("inf"))
    return {"order": list(best_order),
            "aic": round(best_aic, 4) if best_aic == best_aic else None,
            "d_from_adf": d, "trials": trials[:10]}


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100) \
        if mask.any() else float("nan")
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "mape": round(mape, 4)}


def forecast_series(series: Sequence[float],
                    periods: int = 6,
                    order: Optional[Sequence[int]] = None,
                    backtest_steps: int = 3,
                    labels: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """拟合并预测时间序列，返回预测值、置信区间与回测指标。"""
    values = pd.Series(np.asarray(series, dtype=float)).dropna()
    if len(values) < 8:
        raise ValueError("样本量不足，ARIMA 至少需要 8 个观测点（建议 24 个月以上）")

    order_info = {"order": list(order), "aic": None} if order else auto_arima_order(values)
    final_order = tuple(order_info["order"])
    model = ARIMA(values, order=final_order).fit()

    forecast_result = model.get_forecast(steps=periods)
    forecast_values = np.asarray(forecast_result.predicted_mean, dtype=float)
    conf_int = np.asarray(forecast_result.conf_int(alpha=0.05), dtype=float)

    metrics = None
    if backtest_steps > 0 and len(values) > backtest_steps + 6:
        train = values.iloc[:-backtest_steps]
        test = values.iloc[-backtest_steps:]
        try:
            back_model = ARIMA(train, order=final_order).fit()
            predicted = np.asarray(back_model.forecast(steps=backtest_steps), dtype=float)
            metrics = _metrics(test.values, predicted)
        except Exception:  # noqa: BLE001
            metrics = None

    history_labels = list(labels) if labels is not None else [str(i + 1) for i in range(len(values))]
    forecast_labels = ["T+%d" % (i + 1) for i in range(periods)]

    return {
        "order": list(final_order),
        "aic": round(float(model.aic), 4),
        "history": [round(float(v), 2) for v in values.values],
        "history_labels": history_labels,
        "forecast": [round(float(v), 2) for v in forecast_values],
        "forecast_labels": forecast_labels,
        "lower": [round(float(v), 2) for v in conf_int[:, 0]],
        "upper": [round(float(v), 2) for v in conf_int[:, 1]],
        "backtest_metrics": metrics,
    }


def forecast_resource_demand(df: pd.DataFrame,
                             target_column: str,
                             date_column: str = "month",
                             periods: int = 6) -> Dict[str, object]:
    """按资源维度批量预测：df 需包含 date_column、资源名列、target_column。"""
    data = df.copy()
    data[date_column] = pd.to_datetime(data[date_column])
    results: Dict[str, object] = {}
    for name, group in data.groupby(data.columns[1]):
        group = group.sort_values(date_column)
        try:
            results[str(name)] = forecast_series(
                group[target_column].values, periods=periods,
                labels=[d.strftime("%Y-%m") for d in group[date_column]])
        except Exception as exc:  # noqa: BLE001
            results[str(name)] = {"error": str(exc)}
    return results


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    months = pd.period_range("2024-01", periods=24, freq="M")
    base = np.array([42, 45, 50, 55, 58, 62, 70, 68, 60, 55, 48, 44,
                     46, 50, 56, 62, 66, 70, 78, 76, 68, 62, 54, 50], dtype=float)
    series = base + rng.normal(0, 2.0, size=24)
    output = forecast_series(series, periods=6, labels=[str(m) for m in months])
    print("最优阶数：", output["order"], "AIC：", output["aic"])
    print("未来 6 个月预测：", output["forecast"])
    print("回测指标：", output["backtest_metrics"])
