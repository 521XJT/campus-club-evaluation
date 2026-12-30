# -*- coding: utf-8 -*-
# 基于 Python 标准库 HTTP 服务器的算法服务（不依赖 FastAPI/uvicorn，但仍需安装 requirements.txt）。
# 启动：python server_stdlib.py
# 接口与 app.py（FastAPI 版）保持一致，二者任选其一运行即可。
from __future__ import annotations

import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pandas as pd

import ahp_fuzzy
import apriori_rules
import arima_forecast
import deepseek_client
import etl_pipeline
import ga_resource
import kmeans_profile
from config import ALGO_HOST, ALGO_PORT, DEEPSEEK_MODEL


def _ok(data, message="ok"):
    return 200, {"code": 0, "message": message, "data": data}


def _fail(message, code=500):
    return code, {"code": code, "message": message, "data": None}


def handle_health():
    return _ok({"status": "UP", "model": DEEPSEEK_MODEL,
                "server": "stdlib", "deepseek_key_configured": bool(deepseek_client.DEEPSEEK_API_KEY)})


def handle_ahp():
    return _ok(ahp_fuzzy.ahp_weights())


def handle_evaluate(body):
    result = ahp_fuzzy.evaluate_activity(body.get("scores", {}), body.get("sentiment_avg"),
                                         body.get("ai_innovation_score"))
    return _ok(result)


def handle_kmeans(body):
    records = pd.DataFrame(body.get("records", []))
    features = kmeans_profile.build_features(records)
    clustered, diagnostics = kmeans_profile.cluster_students(features, k=body.get("k"))
    return _ok({"profiles": clustered.to_dict(orient="records"), "diagnostics": diagnostics})


def handle_recommend(body):
    activities = pd.DataFrame(body.get("activities", []))
    if activities.empty:
        return _ok([])
    if "id" not in activities.columns:
        activities = activities.reset_index().rename(columns={"index": "id"})
    result = kmeans_profile.recommend_activities(body.get("profile", {}), activities,
                                                 top_n=int(body.get("top_n", 5)),
                                                 exclude_ids=body.get("exclude_ids"))
    return _ok(result)


def handle_apriori(body):
    transactions = apriori_rules.build_transactions(body.get("records", []))
    result = apriori_rules.apriori(transactions,
                                   min_support=float(body.get("min_support", 0.15)),
                                   min_confidence=float(body.get("min_confidence", 0.6)),
                                   min_lift=float(body.get("min_lift", 1.0)),
                                   max_len=int(body.get("max_len", 3)))
    result["explanations"] = apriori_rules.explain_rules(result["rules"])
    return _ok(result)


def handle_arima(body):
    result = arima_forecast.forecast_series(body.get("series", []),
                                            periods=int(body.get("periods", 6)),
                                            order=body.get("order"),
                                            labels=body.get("labels"))
    return _ok(result)


def handle_ga(body):
    weights = tuple(body.get("weights") or (0.5, 0.5))
    result = ga_resource.run_ga(body.get("activities", []), body.get("venues", []), body.get("slots", []),
                                equip_total=float(body.get("equip_total", 12)),
                                fund_total=float(body.get("fund_total", 20000)),
                                weights=weights,
                                generations=int(body.get("generations", 120)),
                                population_size=int(body.get("population_size", 60)))
    return _ok(result)


def handle_ga_pareto(body):
    solutions = ga_resource.pareto_solutions(body.get("activities", []), body.get("venues", []),
                                             body.get("slots", []),
                                             equip_total=float(body.get("equip_total", 12)),
                                             fund_total=float(body.get("fund_total", 20000)),
                                             generations=int(body.get("generations", 120)),
                                             population_size=int(body.get("population_size", 60)))
    return _ok(solutions)


def handle_ga_insert(body):
    result = ga_resource.insert_urgent_activity(body.get("activities", []),
                                                body.get("urgent_activity", {}),
                                                body.get("venues", []), body.get("slots", []),
                                                equip_total=float(body.get("equip_total", 12)),
                                                fund_total=float(body.get("fund_total", 20000)))
    return _ok(result)


def handle_nlp_feedback(body):
    result = deepseek_client.analyze_feedback_sentiment(body.get("activity_type", "未分类"),
                                                        int(body.get("score", 4)),
                                                        body.get("content", ""))
    return _ok(result) if result.get("success") else _fail(result.get("error", "分析失败"))


def handle_nlp_plan(body):
    result = deepseek_client.evaluate_plan_innovation(body.get("title", ""),
                                                      body.get("activity_type", "未分类"),
                                                      body.get("plan_text", ""))
    return _ok(result) if result.get("success") else _fail(result.get("error", "分析失败"))


def handle_etl(_body):
    return _ok(etl_pipeline.run_pipeline())


GET_ROUTES = {
    "/health": handle_health,
    "/api/algo/ahp/weights": handle_ahp,
}

POST_ROUTES = {
    "/api/algo/evaluate": handle_evaluate,
    "/api/algo/kmeans": handle_kmeans,
    "/api/algo/recommend": handle_recommend,
    "/api/algo/apriori": handle_apriori,
    "/api/algo/arima": handle_arima,
    "/api/algo/ga": handle_ga,
    "/api/algo/ga/pareto": handle_ga_pareto,
    "/api/algo/ga/insert": handle_ga_insert,
    "/api/algo/nlp/feedback": handle_nlp_feedback,
    "/api/algo/nlp/plan": handle_nlp_plan,
    "/api/algo/etl/run": handle_etl,
}


class AlgoHandler(BaseHTTPRequestHandler):
    server_version = "ClubAlgoStdlib/1.0"

    def _write(self, status, payload):
        raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):  # noqa: N802
        self._write(200, {"code": 0, "message": "ok", "data": None})

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/health"
        handler = GET_ROUTES.get(path)
        if not handler:
            self._write(404, {"code": 404, "message": "接口不存在：" + path, "data": None})
            return
        try:
            status, payload = handler()
            self._write(status, payload)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._write(500, {"code": 500, "message": "请求处理失败，请查看服务端日志", "data": None})

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        handler = POST_ROUTES.get(path)
        if not handler:
            self._write(404, {"code": 404, "message": "接口不存在：" + path, "data": None})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            status, payload = handler(body)
            self._write(status, payload)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._write(500, {"code": 500, "message": "请求处理失败，请查看服务端日志", "data": None})

    def log_message(self, fmt, *args):
        print("[algo] " + fmt % args)


def main():
    server = ThreadingHTTPServer((ALGO_HOST, ALGO_PORT), AlgoHandler)
    print("算法服务已启动（标准库版）：http://%s:%d" % (ALGO_HOST, ALGO_PORT))
    print("健康检查：http://127.0.0.1:%d/health" % ALGO_PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
