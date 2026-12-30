# -*- coding: utf-8 -*-
# 活动效果评估模块：
#   1. AHP 层次分析法确定五维指标权重（含一致性检验 CR）；
#   2. 模糊综合评价法输出活动综合得分与等级；
#   3. 自动生成改进建议，支撑「评估 → 改进」闭环。
# 五维指标：参与度、教育性、创新性、影响力、可持续性
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import INDICATOR_NAMES_CN, INDICATORS

# 平均随机一致性指标 RI（Saaty 表）
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
            6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}

# 默认判断矩阵（专家打分构造），对应权重约 0.28/0.24/0.20/0.16/0.12
DEFAULT_MATRIX = np.array([
    [1.0, 1.15, 1.4, 1.8, 2.4],
    [1 / 1.15, 1.0, 1.2, 1.5, 2.0],
    [1 / 1.4, 1 / 1.2, 1.0, 1.25, 1.6],
    [1 / 1.8, 1 / 1.5, 1 / 1.25, 1.0, 1.35],
    [1 / 2.4, 1 / 2.0, 1 / 1.6, 1 / 1.35, 1.0],
])

# 评价等级中心值：优秀 / 良好 / 中等 / 合格 / 待改进
GRADE_CENTERS: Tuple[float, ...] = (95.0, 85.0, 75.0, 65.0, 55.0)
GRADE_NAMES = ("优秀", "良好", "中等", "合格", "待改进")


def ahp_weights(matrix: Optional[np.ndarray] = None,
                indicators: Optional[List[str]] = None) -> Dict[str, object]:
    """计算 AHP 权重并进行一致性检验（几何平均法）。"""
    indicators = indicators or INDICATORS
    matrix = DEFAULT_MATRIX if matrix is None else np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    if matrix.shape[0] != matrix.shape[1] or n != len(indicators):
        raise ValueError("判断矩阵必须为与指标数量一致的方阵")

    geo_mean = np.prod(matrix, axis=1) ** (1.0 / n)
    weights = geo_mean / geo_mean.sum()

    weighted_sum = matrix @ weights
    lambda_max = float(np.mean(weighted_sum / weights))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE.get(n, 1.45)
    cr = ci / ri if ri > 0 else 0.0

    return {
        "weights": {k: round(float(v), 4) for k, v in zip(indicators, weights)},
        "weight_vector": [round(float(v), 4) for v in weights],
        "lambda_max": round(lambda_max, 4),
        "ci": round(ci, 4),
        "cr": round(cr, 4),
        "consistent": bool(cr < 0.10),
    }


def fuzzy_membership(score: float,
                     centers: Tuple[float, ...] = GRADE_CENTERS,
                     sigma: float = 8.0) -> np.ndarray:
    """把 0-100 的单项得分转成对各评价等级的隶属度向量（高斯型并归一化）。"""
    score = float(np.clip(score, 0.0, 100.0))
    diff = np.array([score - c for c in centers], dtype=float)
    membership = np.exp(-(diff ** 2) / (2.0 * sigma ** 2))
    total = membership.sum()
    if total <= 0:
        return np.full(len(centers), 1.0 / len(centers))
    return membership / total


def grade_level(score: float) -> str:
    """综合得分转等级。"""
    if score >= 90:
        return "优秀"
    if score >= 80:
        return "良好"
    if score >= 70:
        return "合格"
    return "待改进"


def fuzzy_evaluate(scores: Dict[str, float],
                   weights: Optional[Dict[str, float]] = None,
                   sigma: float = 8.0) -> Dict[str, object]:
    """模糊综合评价：B = W ∘ R，综合得分 = B · V。"""
    weight_info = ahp_weights()
    weight_dict = weights or weight_info["weights"]

    w = np.array([float(weight_dict[i]) for i in INDICATORS], dtype=float)
    if w.sum() <= 0:
        raise ValueError("权重之和必须大于 0")
    w = w / w.sum()

    rows = [fuzzy_membership(float(scores.get(k, 0.0)), sigma=sigma) for k in INDICATORS]
    r_matrix = np.vstack(rows)

    b_vector = w @ r_matrix
    v_vector = np.array(GRADE_CENTERS, dtype=float)
    comprehensive = float(b_vector @ v_vector)

    return {
        "indicators": INDICATORS,
        "indicator_names_cn": [INDICATOR_NAMES_CN[k] for k in INDICATORS],
        "scores": {k: round(float(scores.get(k, 0.0)), 2) for k in INDICATORS},
        "weights": {k: round(float(v), 4) for k, v in zip(INDICATORS, w)},
        "membership": {name: round(float(v), 4) for name, v in zip(GRADE_NAMES, b_vector)},
        "comprehensive_score": round(comprehensive, 2),
        "grade_level": grade_level(comprehensive),
        "consistent": weight_info["consistent"],
        "cr": weight_info["cr"],
        "suggestions": build_suggestions(scores),
    }


def build_suggestions(scores: Dict[str, float], threshold: float = 80.0) -> List[str]:
    """闭环核心：按最薄弱维度自动生成可执行改进建议。"""
    suggestion_pool = {
        "participation": "参与度偏低：建议调整活动时间避开课程高峰，并通过班级群、社团联合宣传扩大覆盖。",
        "education": "教育性不足：建议增加专业知识讲解、实操环节或邀请指导教师深度参与内容设计。",
        "innovation": "创新性不足：建议引入新的活动形式或跨社团联合，形成差异化亮点。",
        "influence": "影响力不足：建议加强新媒体传播与成果展示，争取校级平台报道和二次传播。",
        "sustainability": "可持续性不足：建议沉淀活动资料与流程模板，形成可连续举办的系列品牌活动。",
    }
    weak = sorted(INDICATORS, key=lambda k: float(scores.get(k, 0.0)))
    picked = [suggestion_pool[k] for k in weak if float(scores.get(k, 0.0)) < threshold]
    return picked[:3] or ["各维度表现均衡，建议保持现有组织方式并沉淀标准化流程，冲击校级品牌活动。"]


def evaluate_activity(scores: Dict[str, float],
                      sentiment_avg: Optional[float] = None,
                      ai_innovation_score: Optional[float] = None) -> Dict[str, object]:
    """对外主入口：融合 NLP 结果后输出最终评估结果（对应 activity_evaluation 表）。"""
    merged: Dict[str, float] = dict(scores)
    if ai_innovation_score is not None:
        merged["innovation"] = round(float(merged.get("innovation", 0)) * 0.6
                                     + float(ai_innovation_score) * 0.4, 2)
    if sentiment_avg is not None:
        merged["influence"] = round(min(100.0, max(0.0,
                                    float(merged.get("influence", 0))
                                    + (float(sentiment_avg) - 0.5) * 6)), 2)

    result = fuzzy_evaluate(merged)
    result["sentiment_avg"] = None if sentiment_avg is None else round(float(sentiment_avg), 4)
    result["ai_innovation_score"] = None if ai_innovation_score is None else round(float(ai_innovation_score), 2)
    return result


if __name__ == "__main__":
    demo_scores = {"participation": 95.33, "education": 90, "innovation": 88,
                   "influence": 86.5, "sustainability": 82}
    print("AHP 权重：", ahp_weights())
    print("评估结果：", evaluate_activity(demo_scores, sentiment_avg=0.7975, ai_innovation_score=86))
