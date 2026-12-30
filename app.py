# -*- coding: utf-8 -*-
# 算法服务：把 Python 算法模块包装成 HTTP 接口，供 Spring Boot 后端调用。
# 启动：python -m uvicorn app:app --host 127.0.0.1 --port 8000
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import ahp_fuzzy
import apriori_rules
import arima_forecast
import deepseek_client
import etl_pipeline
import ga_resource
import kmeans_profile
from config import DEEPSEEK_MODEL

app = FastAPI(title="校园社团活动评估与资源优化算法服务", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # 本服务不使用 Cookie 凭据，关闭跨域凭据以避免“通配来源 + 凭据”组合。
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EvaluateRequest(BaseModel):
    scores: Dict[str, float] = Field(..., description="五维得分 0-100")
    sentiment_avg: Optional[float] = None
    ai_innovation_score: Optional[float] = None


class KMeansRequest(BaseModel):
    records: List[Dict[str, Any]]
    k: Optional[int] = None


class RecommendRequest(BaseModel):
    profile: Dict[str, Any]
    activities: List[Dict[str, Any]]
    top_n: int = 5
    exclude_ids: Optional[List[int]] = None


class AprioriRequest(BaseModel):
    records: List[Dict[str, Any]]
    min_support: float = 0.15
    min_confidence: float = 0.6
    min_lift: float = 1.0
    max_len: int = 3


class ArimaRequest(BaseModel):
    series: List[float]
    periods: int = 6
    order: Optional[List[int]] = None
    labels: Optional[List[str]] = None


class GaRequest(BaseModel):
    activities: List[Dict[str, Any]]
    venues: List[Dict[str, Any]]
    slots: List[Dict[str, Any]]
    equip_total: float = 12
    fund_total: float = 20000
    weights: Optional[List[float]] = None
    generations: int = 120
    population_size: int = 60


class GaInsertRequest(BaseModel):
    activities: List[Dict[str, Any]]
    urgent_activity: Dict[str, Any]
    venues: List[Dict[str, Any]]
    slots: List[Dict[str, Any]]
    equip_total: float = 12
    fund_total: float = 20000


class FeedbackNlpRequest(BaseModel):
    activity_type: str = "未分类"
    score: int = 4
    content: str


class PlanNlpRequest(BaseModel):
    title: str
    activity_type: str = "未分类"
    plan_text: str


def ok(data: Any, message: str = "ok") -> Dict[str, Any]:
    return {"code": 0, "message": message, "data": data}


@app.get("/health")
def health() -> Dict[str, Any]:
    return ok({"status": "UP", "model": DEEPSEEK_MODEL,
               "deepseek_key_configured": bool(deepseek_client.DEEPSEEK_API_KEY)})


@app.get("/api/algo/ahp/weights")
def get_ahp_weights() -> Dict[str, Any]:
    return ok(ahp_fuzzy.ahp_weights())


@app.post("/api/algo/evaluate")
def evaluate(request: EvaluateRequest) -> Dict[str, Any]:
    result = ahp_fuzzy.evaluate_activity(request.scores, request.sentiment_avg,
                                         request.ai_innovation_score)
    return ok(result)


@app.post("/api/algo/kmeans")
def kmeans(request: KMeansRequest) -> Dict[str, Any]:
    records = pd.DataFrame(request.records)
    features = kmeans_profile.build_features(records)
    clustered, diagnostics = kmeans_profile.cluster_students(features, k=request.k)
    payload = clustered.to_dict(orient="records")
    return ok({"profiles": payload, "diagnostics": diagnostics})


@app.post("/api/algo/recommend")
def recommend(request: RecommendRequest) -> Dict[str, Any]:
    activities = pd.DataFrame(request.activities)
    if activities.empty:
        return ok([])
    if "id" not in activities.columns:
        activities = activities.reset_index().rename(columns={"index": "id"})
    result = kmeans_profile.recommend_activities(request.profile, activities,
                                                 top_n=request.top_n,
                                                 exclude_ids=request.exclude_ids)
    return ok(result)


@app.post("/api/algo/apriori")
def apriori(request: AprioriRequest) -> Dict[str, Any]:
    transactions = apriori_rules.build_transactions(request.records)
    result = apriori_rules.apriori(transactions,
                                   min_support=request.min_support,
                                   min_confidence=request.min_confidence,
                                   min_lift=request.min_lift,
                                   max_len=request.max_len)
    result["explanations"] = apriori_rules.explain_rules(result["rules"])
    return ok(result)


@app.post("/api/algo/arima")
def arima(request: ArimaRequest) -> Dict[str, Any]:
    result = arima_forecast.forecast_series(request.series, periods=request.periods,
                                            order=request.order, labels=request.labels)
    return ok(result)


@app.post("/api/algo/ga")
def ga_allocate(request: GaRequest) -> Dict[str, Any]:
    weights = tuple(request.weights) if request.weights else (0.5, 0.5)
    result = ga_resource.run_ga(request.activities, request.venues, request.slots,
                                equip_total=request.equip_total, fund_total=request.fund_total,
                                weights=weights, generations=request.generations,
                                population_size=request.population_size)
    return ok(result)


@app.post("/api/algo/ga/pareto")
def ga_pareto(request: GaRequest) -> Dict[str, Any]:
    solutions = ga_resource.pareto_solutions(request.activities, request.venues, request.slots,
                                             equip_total=request.equip_total,
                                             fund_total=request.fund_total,
                                             generations=request.generations,
                                             population_size=request.population_size)
    return ok(solutions)


@app.post("/api/algo/ga/insert")
def ga_insert(request: GaInsertRequest) -> Dict[str, Any]:
    result = ga_resource.insert_urgent_activity(request.activities, request.urgent_activity,
                                                request.venues, request.slots,
                                                equip_total=request.equip_total,
                                                fund_total=request.fund_total)
    return ok(result)


@app.post("/api/algo/nlp/feedback")
def nlp_feedback(request: FeedbackNlpRequest) -> Dict[str, Any]:
    result = deepseek_client.analyze_feedback_sentiment(request.activity_type,
                                                        request.score, request.content)
    return {"code": 0 if result.get("success") else 500, "message": "ok" if result.get("success") else "分析失败",
            "data": result}


@app.post("/api/algo/nlp/plan")
def nlp_plan(request: PlanNlpRequest) -> Dict[str, Any]:
    result = deepseek_client.evaluate_plan_innovation(request.title, request.activity_type,
                                                      request.plan_text)
    return {"code": 0 if result.get("success") else 500, "message": "ok" if result.get("success") else "分析失败",
            "data": result}


@app.post("/api/algo/etl/run")
def run_etl() -> Dict[str, Any]:
    return ok(etl_pipeline.run_pipeline())


if __name__ == "__main__":
    import uvicorn
    from config import ALGO_HOST, ALGO_PORT

    uvicorn.run(app, host=ALGO_HOST, port=ALGO_PORT)
