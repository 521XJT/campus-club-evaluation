# -*- coding: utf-8 -*-
# 学生画像与个性化推荐模块：
#   1. 基于学生参与行为做特征工程（参与频次、时长、满意度、类型多样性、活跃度）；
#   2. StandardScaler + K-Means 聚类，肘部法/轮廓系数自动选 K；
#   3. 聚类结果映射为可读画像标签，并输出活动推荐列表。
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["total_activities", "avg_duration_minutes", "avg_satisfaction",
                   "type_diversity", "active_score"]

# 活动类型 -> 画像标签
TYPE_TO_LABEL = {
    "学术讲座": "学术钻研型",
    "文体竞赛": "学术钻研型",
    "志愿服务": "公益实践型",
    "社会实践": "公益实践型",
    "文艺演出": "文化艺术型",
    "创新创业": "创新创业型",
}


def _min_max(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if span == 0 or pd.isna(span):
        return pd.Series(np.full(len(series), 0.5), index=series.index)
    return (series - series.min()) / span


def build_features(records: pd.DataFrame) -> pd.DataFrame:
    """由参与记录构建学生画像特征表。

    records 需要包含列：
        student_user_id, activity_id, activity_type, duration_minutes, satisfaction, start_time(可选)
    """
    if records.empty:
        raise ValueError("参与记录为空，无法构建画像")

    data = records.copy()
    data["satisfaction"] = pd.to_numeric(data["satisfaction"] if "satisfaction" in data.columns else pd.Series(3, index=data.index), errors="coerce").fillna(3)
    data["duration_minutes"] = pd.to_numeric(data["duration_minutes"] if "duration_minutes" in data.columns else pd.Series(0, index=data.index), errors="coerce").fillna(0)

    grouped = data.groupby("student_user_id").agg(
        total_activities=("activity_id", "nunique"),
        avg_duration_minutes=("duration_minutes", "mean"),
        avg_satisfaction=("satisfaction", "mean"),
    )
    grouped["type_diversity"] = data.groupby("student_user_id")["activity_type"].nunique()

    # 活跃度得分：频次 45% + 时长 30% + 满意度 25%
    grouped["active_score"] = (
        0.45 * _min_max(grouped["total_activities"])
        + 0.30 * _min_max(grouped["avg_duration_minutes"])
        + 0.25 * _min_max(grouped["avg_satisfaction"])
    ) * 100

    # 偏好活动类型与偏好时间段
    preference = (data.groupby(["student_user_id", "activity_type"]).size()
                  .reset_index(name="cnt")
                  .sort_values(["student_user_id", "cnt"], ascending=[True, False]))
    top_type = preference.groupby("student_user_id").head(3)
    grouped["preference_types"] = top_type.groupby("student_user_id")["activity_type"].apply(list)

    if "start_time" in data.columns:
        hours = pd.to_datetime(data["start_time"], errors="coerce").dt.hour
        slot = pd.cut(hours, bins=[-1, 11, 17, 24], labels=["上午", "下午", "晚间"])
        slot_df = pd.DataFrame({"student_user_id": data["student_user_id"], "slot": slot}).dropna()
        if not slot_df.empty:
            slot_pref = (slot_df.groupby(["student_user_id", "slot"], observed=True).size()
                         .reset_index(name="cnt").sort_values(["student_user_id", "cnt"], ascending=[True, False]))
            grouped["preferred_time_slots"] = slot_pref.groupby("student_user_id")["slot"].apply(
                lambda s: [str(x) for x in s.head(2)])

    grouped = grouped.reset_index()
    if "preference_types" not in grouped.columns:
        grouped["preference_types"] = grouped["student_user_id"].apply(lambda _: [])
    if "preferred_time_slots" not in grouped.columns:
        grouped["preferred_time_slots"] = grouped["student_user_id"].apply(lambda _: [])
    return grouped


def choose_k(x_scaled: np.ndarray, k_min: int = 2, k_max: int = 6) -> Dict[str, object]:
    """肘部法 + 轮廓系数选 K，返回诊断信息与推荐 K。"""
    n_samples = x_scaled.shape[0]
    k_max = max(2, min(k_max, n_samples - 1))
    diagnostics = []
    best_k, best_score = k_min, -1.0
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(x_scaled)
        inertia = float(model.inertia_)
        try:
            score = float(silhouette_score(x_scaled, labels)) if len(set(labels)) > 1 else -1.0
        except ValueError:
            score = -1.0
        diagnostics.append({"k": k, "inertia": round(inertia, 4), "silhouette": round(score, 4)})
        if score > best_score:
            best_k, best_score = k, score
    return {"diagnostics": diagnostics, "recommended_k": best_k, "best_silhouette": round(best_score, 4)}


def cluster_students(features: pd.DataFrame,
                     k: Optional[int] = None,
                     k_max: int = 6) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """对学生特征做 K-Means 聚类，返回带画像标签的表与聚类诊断信息。"""
    df = features.copy()
    x = df[FEATURE_COLUMNS].astype(float).values
    x_scaled = StandardScaler().fit_transform(x)

    diagnostics = choose_k(x_scaled, k_max=k_max)
    final_k = int(k or diagnostics["recommended_k"])
    final_k = max(2, min(final_k, len(df) - 1)) if len(df) > 2 else 2

    model = KMeans(n_clusters=final_k, n_init=10, random_state=42)
    df["cluster_id"] = model.fit_predict(x_scaled)
    df["feature_vector"] = [list(np.round(row, 4)) for row in x_scaled]

    # 画像标签：簇内主导活动类型 + 活跃度梯队
    labels: Dict[int, str] = {}
    for cluster_id, group in df.groupby("cluster_id"):
        counter: Dict[str, int] = {}
        for types in group["preference_types"]:
            if not types:
                continue
            counter[str(types[0])] = counter.get(str(types[0]), 0) + 1
        dominant = max(counter, key=counter.get) if counter else ""
        base_label = TYPE_TO_LABEL.get(dominant, "综合参与型")
        mean_score = float(group["active_score"].mean())
        if mean_score >= 75:
            labels[int(cluster_id)] = base_label.replace("型", "高活跃型")
        elif mean_score < 50:
            labels[int(cluster_id)] = base_label.replace("型", "潜力型")
        else:
            labels[int(cluster_id)] = base_label
    df["cluster_label"] = df["cluster_id"].map(labels)

    diagnostics["final_k"] = final_k
    diagnostics["cluster_labels"] = labels
    return df, diagnostics


def recommend_activities(profile: Dict[str, object],
                         activities: pd.DataFrame,
                         top_n: int = 5,
                         exclude_ids: Optional[List[int]] = None) -> List[Dict[str, object]]:
    """基于画像的个性化活动推荐。

    打分 = 类型匹配(0.5) + 热度分(0.3) + 时间偏好匹配(0.2)
    """
    exclude_ids = set(exclude_ids or [])
    prefer_types = profile.get("preference_types") or []
    prefer_slots = {str(s) for s in (profile.get("preferred_time_slots") or [])}

    candidates = activities.copy()
    candidates = candidates[~candidates["id"].isin(exclude_ids)]
    if candidates.empty:
        return []

    max_pop = float(max(candidates.get("actual_participants", pd.Series([1])).max(), 1))

    def _slot_of(value: object) -> str:
        try:
            hour = pd.to_datetime(value).hour
        except Exception:  # noqa: BLE001
            return ""
        if hour < 12:
            return "上午"
        if hour < 18:
            return "下午"
        return "晚间"

    results = []
    for _, row in candidates.iterrows():
        pop_score = float(row.get("actual_participants", 0)) / max_pop
        type_score = 1.0 if str(row.get("type")) in prefer_types else 0.0
        slot_score = 1.0 if _slot_of(row.get("start_time")) in prefer_slots else 0.0
        total = 0.5 * type_score + 0.3 * pop_score + 0.2 * slot_score
        results.append({
            "activity_id": int(row["id"]),
            "title": str(row.get("title", "")),
            "type": str(row.get("type", "")),
            "start_time": str(row.get("start_time", "")),
            "score": round(total, 4),
            "reason": "类型匹配" if type_score else ("时间合适" if slot_score else "热门活动"),
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_n]


if __name__ == "__main__":
    sample = pd.DataFrame([
        {"student_user_id": 1, "activity_id": 1, "activity_type": "学术讲座", "duration_minutes": 175, "satisfaction": 5, "start_time": "2025-03-12 14:00:00"},
        {"student_user_id": 1, "activity_id": 4, "activity_type": "文体竞赛", "duration_minutes": 300, "satisfaction": 5, "start_time": "2025-05-10 09:00:00"},
        {"student_user_id": 2, "activity_id": 2, "activity_type": "志愿服务", "duration_minutes": 460, "satisfaction": 5, "start_time": "2025-03-20 09:00:00"},
        {"student_user_id": 2, "activity_id": 7, "activity_type": "社会实践", "duration_minutes": 5000, "satisfaction": 5, "start_time": "2025-07-10 08:00:00"},
        {"student_user_id": 3, "activity_id": 3, "activity_type": "文艺演出", "duration_minutes": 190, "satisfaction": 5, "start_time": "2025-04-18 19:00:00"},
        {"student_user_id": 4, "activity_id": 5, "activity_type": "创新创业", "duration_minutes": 900, "satisfaction": 4, "start_time": "2025-06-07 09:00:00"},
    ])
    feature_df = build_features(sample)
    clustered, diag = cluster_students(feature_df, k=3)
    print(diag)
    print(clustered[["student_user_id", "cluster_id", "cluster_label", "active_score"]])
