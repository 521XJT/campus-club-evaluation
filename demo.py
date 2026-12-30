# -*- coding: utf-8 -*-
# 一键演示全部算法模块：python demo.py
# 未配置 DEEPSEEK_API_KEY 时自动跳过 NLP 模块，其余算法正常输出。
from __future__ import annotations

import json

import pandas as pd

import ahp_fuzzy
import apriori_rules
import arima_forecast
import etl_pipeline
import ga_resource
import kmeans_profile
from config import DATA_DIR, DEEPSEEK_API_KEY


def banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def demo_etl() -> None:
    banner("1. ETL 数据清洗与主题数据仓库")
    summary = etl_pipeline.run_pipeline()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def demo_ahp_fuzzy() -> None:
    banner("2. AHP 权重 + 模糊综合评价")
    print("AHP：", json.dumps(ahp_fuzzy.ahp_weights(), ensure_ascii=False))
    scores = {"participation": 96.7, "education": 90.0, "innovation": 84.0,
              "influence": 92.0, "sustainability": 94.0}
    result = ahp_fuzzy.evaluate_activity(scores, sentiment_avg=0.901, ai_innovation_score=83)
    print("评估结果：", json.dumps(result, ensure_ascii=False, indent=2))


def demo_kmeans() -> None:
    banner("3. K-Means 学生画像与个性化推荐")
    records = pd.read_csv(DATA_DIR / "student_record_raw.csv")
    features = kmeans_profile.build_features(records)
    clustered, diagnostics = kmeans_profile.cluster_students(features, k=3)
    print("聚类诊断：", json.dumps(diagnostics, ensure_ascii=False, default=str))
    print(clustered[["student_user_id", "cluster_id", "cluster_label", "active_score",
                     "preference_types"]].to_string(index=False))

    sample_profile = clustered.iloc[0].to_dict()
    activities = pd.DataFrame([
        {"id": 9, "title": "校园摄影展", "type": "文艺演出", "actual_participants": 120,
         "start_time": "2025-11-05 14:00:00"},
        {"id": 10, "title": "算法进阶训练营", "type": "学术讲座", "actual_participants": 160,
         "start_time": "2025-11-06 19:00:00"},
    ])
    print("推荐结果：", json.dumps(
        kmeans_profile.recommend_activities(sample_profile, activities, top_n=3),
        ensure_ascii=False, indent=2))


def demo_apriori() -> None:
    banner("4. Apriori 活动-资源关联规则")
    raw = pd.read_csv(DATA_DIR / "resource_usage.csv")
    raw["resources"] = raw["resources"].apply(lambda s: [x.strip() for x in str(s).split(",") if x.strip()])
    transactions = apriori_rules.build_transactions(raw.to_dict(orient="records"))
    result = apriori_rules.apriori(transactions, min_support=0.15, min_confidence=0.6, max_len=3)
    for line in apriori_rules.explain_rules(result["rules"]):
        print("-", line)


def demo_arima() -> None:
    banner("5. ARIMA 月度资源需求预测")
    raw = pd.read_csv(DATA_DIR / "monthly_resource.csv")
    series = raw[raw["resource_name"] == "报告厅"].sort_values("month")
    result = arima_forecast.forecast_series(series["booking_count"].values, periods=6,
                                            labels=list(series["month"]))
    print("最优阶数：", result["order"], "AIC：", result["aic"])
    print("未来 6 个月场地预约量预测：", result["forecast"])
    print("回测指标：", result["backtest_metrics"])


def demo_ga() -> None:
    banner("6. 多目标遗传算法资源分配（启发式近似解）")
    activities = [
        {"id": 6, "title": "非遗文化进校园展演", "expected_participants": 300, "score": 89.42,
         "budget": 3000, "priority": 1.2},
        {"id": 8, "title": "开源技术分享沙龙", "expected_participants": 80, "score": 85.60,
         "budget": 800, "priority": 1.0},
        {"id": 9, "title": "校园摄影展", "expected_participants": 150, "score": 82.10,
         "budget": 1500, "priority": 1.0},
    ]
    venues = [
        {"id": 1, "name": "大学生活动中心报告厅", "capacity": 480},
        {"id": 2, "name": "多媒体教室 A101", "capacity": 120},
        {"id": 4, "name": "露天广场", "capacity": 300},
    ]
    slots = [
        {"id": 1, "label": "2025-09-25 13:00-18:30"},
        {"id": 2, "label": "2025-10-15 18:30-21:30"},
        {"id": 3, "label": "2025-11-05 13:00-18:00"},
    ]
    result = ga_resource.run_ga(activities, venues, slots, equip_total=12, fund_total=20000)
    print("适应度：%.4f  资源利用率：%.2f%%  活动效果：%.2f"
          % (result["fitness"], result["utilization_rate"] * 100, result["activity_score"]))
    for row in result["plan"]:
        print("  -", row["activity_title"], "->", row["resource_name"], "@", row["time_slot"])

    urgent = {"id": 10, "title": "临时学术报告会", "expected_participants": 260,
              "score": 91.0, "budget": 2000, "priority": 3.0}
    adjusted = ga_resource.insert_urgent_activity(activities, urgent, venues, slots,
                                                  equip_total=12, fund_total=20000)
    print("插队调整后方案：", adjusted["message"])


def demo_nlp() -> None:
    banner("7. DeepSeek 文本分析")
    if not DEEPSEEK_API_KEY:
        print("未配置 DEEPSEEK_API_KEY，已跳过（在仓库根目录 .env 或环境变量中配置后重跑）。")
        return
    import deepseek_client

    feedback = deepseek_client.analyze_feedback_sentiment(
        "学术讲座", 5, "讲座内容非常前沿，现场演示很实用，希望能增加动手实践环节。")
    print("评价情感分析：", json.dumps(feedback, ensure_ascii=False, indent=2))
    plan = deepseek_client.evaluate_plan_innovation(
        "人工智能前沿技术讲座", "学术讲座",
        "设置主题报告、现场演示与问答三个环节，引入企业真实案例与现场代码演示。")
    print("策划书创新性评估：", json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    demo_etl()
    demo_ahp_fuzzy()
    demo_kmeans()
    demo_apriori()
    demo_arima()
    demo_ga()
    demo_nlp()
    print("\n全部算法演示完成。")
