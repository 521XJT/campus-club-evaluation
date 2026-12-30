# -*- coding: utf-8 -*-
# 资源优化配置：多目标遗传算法（GA）启发式演示。
# 目标：最大化资源利用率 + 最大化活动效果得分。
# 约束：场地容量、同一场地同一时段冲突、设备总量和经费通过软惩罚计入适应度，
#       不保证每个输出方案都严格满足约束或达到全局最优。
# 输出：种群历史最优近似方案；并支持临时活动插队的重新求解（is_adjusted=True）。
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _normalize(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    span = arr.max() - arr.min()
    if span <= 0:
        return np.full(len(arr), 0.5)
    return (arr - arr.min()) / span


def evaluate_individual(genes: np.ndarray, ctx: Dict[str, object]) -> Dict[str, float]:
    """计算单个个体的目标值与惩罚项。"""
    activities: List[Dict[str, object]] = ctx["activities"]          # type: ignore[assignment]
    venues: List[Dict[str, object]] = ctx["venues"]                  # type: ignore[assignment]
    slots: List[Dict[str, object]] = ctx["slots"]                    # type: ignore[assignment]
    equip_total = float(ctx["equip_total"])
    fund_total = float(ctx["fund_total"])
    w1, w2 = ctx["weights"]                                          # type: ignore[misc]

    venue_load = np.zeros(len(venues))
    slot_equip = np.zeros(len(slots))
    used_venue_slot: Dict[Tuple[int, int], int] = {}
    penalty = 0.0
    fund_used = 0.0
    weighted_score = 0.0
    weight_sum = 0.0

    for index, (venue_idx, slot_idx, equip_qty) in enumerate(genes):
        activity = activities[index]
        venue = venues[int(venue_idx)]
        participants = float(activity.get("expected_participants", 0))
        capacity = max(float(venue.get("capacity", 1)), 1.0)

        # 约束 1：场地容量必须满足活动规模
        if capacity < participants:
            penalty += 0.30 * (participants - capacity) / capacity

        # 约束 2：同一场地同一时间段不能冲突
        key = (int(venue_idx), int(slot_idx))
        if key in used_venue_slot:
            penalty += 0.20
        else:
            used_venue_slot[key] = index

        venue_load[int(venue_idx)] = min(1.0, venue_load[int(venue_idx)] + participants / capacity)
        slot_equip[int(slot_idx)] += float(equip_qty)

        budget = float(activity.get("budget", 0))
        fund_used += min(budget, max(0.0, fund_total - fund_used))

        priority = float(activity.get("priority", 1.0))
        weighted_score += float(activity.get("score", 60.0)) * priority
        weight_sum += priority

    # 约束 3：设备总量上限
    if equip_total > 0:
        over_equip = float(np.sum(np.maximum(0.0, slot_equip - equip_total)))
        penalty += 0.25 * over_equip / equip_total

    # 约束 4：经费总量上限
    fund_over = max(0.0, fund_used - fund_total)
    if fund_total > 0:
        penalty += 0.35 * fund_over / fund_total

    utilization = 0.45 * float(venue_load.mean()) \
        + 0.30 * (float(np.sum(slot_equip)) / max(equip_total * len(slots), 1.0)) \
        + 0.25 * (fund_used / max(fund_total, 1.0))
    utilization = float(np.clip(utilization, 0.0, 1.0))
    effect_score = weighted_score / weight_sum / 100.0 if weight_sum else 0.0

    fitness = w1 * utilization + w2 * effect_score - penalty
    return {
        "fitness": round(float(fitness), 6),
        "utilization": round(utilization, 4),
        "effect_score": round(float(effect_score), 4),
        "penalty": round(penalty, 4),
        "fund_used": round(fund_used, 2),
    }


def _tournament_select(population: np.ndarray, scores: np.ndarray, k: int = 3) -> np.ndarray:
    idx = np.random.choice(len(population), size=k, replace=False)
    best = idx[int(np.argmax(scores[idx]))]
    return population[best].copy()


def _crossover(parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
    """均匀交叉。"""
    mask = np.random.rand(*parent_a.shape) < 0.5
    return np.where(mask, parent_a, parent_b)


def _mutate(genes: np.ndarray, ctx: Dict[str, object], rate: float) -> np.ndarray:
    mutated = genes.copy()
    n_venues = len(ctx["venues"])        # type: ignore[arg-type]
    n_slots = len(ctx["slots"])          # type: ignore[arg-type]
    max_equip = int(ctx["max_equip"])    # type: ignore[arg-type]
    for i in range(mutated.shape[0]):
        if random.random() < rate:
            mutated[i, 0] = random.randrange(n_venues)
        if random.random() < rate:
            mutated[i, 1] = random.randrange(n_slots)
        if random.random() < rate:
            mutated[i, 2] = random.randint(0, max_equip)
    return mutated


def run_ga(activities: List[Dict[str, object]],
           venues: List[Dict[str, object]],
           slots: List[Dict[str, object]],
           equip_total: float,
           fund_total: float,
           weights: Tuple[float, float] = (0.5, 0.5),
           population_size: int = 60,
           generations: int = 120,
           mutation_rate: float = 0.15,
           elite_size: int = 4,
           seed: int = 42,
           is_adjusted: bool = False) -> Dict[str, object]:
    """执行启发式遗传算法，返回种群历史最优近似方案（软约束，不保证可行或全局最优）。"""
    if not activities or not venues or not slots:
        raise ValueError("活动、场地、时间段均不能为空")

    random.seed(seed)
    np.random.seed(seed)

    max_equip = max(int(equip_total), 1)
    ctx: Dict[str, object] = {
        "activities": activities,
        "venues": venues,
        "slots": slots,
        "equip_total": float(equip_total),
        "fund_total": float(fund_total),
        "max_equip": min(max_equip, 4),
        "weights": weights,
    }

    n_activities = len(activities)
    population = np.zeros((population_size, n_activities, 3), dtype=int)
    for i in range(population_size):
        for j, activity in enumerate(activities):
            # 初始化时优先选择容量足够的场地
            candidates = [v for v, venue in enumerate(venues)
                          if float(venue.get("capacity", 0)) >= float(activity.get("expected_participants", 0))]
            population[i, j, 0] = random.choice(candidates) if candidates else random.randrange(len(venues))
            population[i, j, 1] = random.randrange(len(slots))
            population[i, j, 2] = random.randint(1, max(1, int(ctx["max_equip"]) // 2))

    best_overall: Optional[Dict[str, object]] = None
    history: List[float] = []

    for _ in range(generations):
        evaluations = [evaluate_individual(ind, ctx) for ind in population]
        scores = np.array([item["fitness"] for item in evaluations], dtype=float)
        order = np.argsort(-scores)

        if best_overall is None or float(scores[order[0]]) > float(best_overall["fitness"]):  # type: ignore[arg-type]
            best_overall = {
                "genes": population[order[0]].tolist(),
                "fitness": float(scores[order[0]]),
                "utilization": evaluations[order[0]]["utilization"],
                "effect_score": evaluations[order[0]]["effect_score"],
                "penalty": evaluations[order[0]]["penalty"],
                "fund_used": evaluations[order[0]]["fund_used"],
                "weights": list(weights),
            }
        history.append(round(float(scores[order[0]]), 6))

        new_population = [population[order[i]].copy() for i in range(elite_size)]
        while len(new_population) < population_size:
            parent_a = _tournament_select(population, scores)
            parent_b = _tournament_select(population, scores)
            child = _crossover(parent_a, parent_b)
            child = _mutate(child, ctx, mutation_rate)
            new_population.append(child)
        population = np.array(new_population, dtype=int)

    genes = np.array(best_overall["genes"], dtype=int)  # type: ignore[index]
    plan: List[Dict[str, object]] = []
    for index, (venue_idx, slot_idx, equip_qty) in enumerate(genes):
        activity = activities[index]
        venue = venues[int(venue_idx)]
        slot = slots[int(slot_idx)]
        plan.append({
            "activity_id": activity.get("id"),
            "activity_title": activity.get("title"),
            "resource_id": venue.get("id"),
            "resource_name": venue.get("name"),
            "resource_type": "VENUE",
            "allocated_quantity": 1,
            "allocated_amount": round(min(float(activity.get("budget", 0)),
                                          float(activity.get("budget", 0))), 2),
            "equipment_quantity": int(equip_qty),
            "time_slot": slot.get("label"),
            "slot_id": slot.get("id"),
            "activity_score": activity.get("score"),
            "is_adjusted": 1 if is_adjusted else 0,
        })

    return {
        "plan": plan,
        "fitness": round(float(best_overall["fitness"]), 6),          # type: ignore[index]
        "utilization_rate": float(best_overall["utilization"]),       # type: ignore[index]
        "activity_score": round(float(best_overall["effect_score"]) * 100, 2),  # type: ignore[index]
        "penalty": float(best_overall["penalty"]),                    # type: ignore[index]
        "fund_used": float(best_overall["fund_used"]),                # type: ignore[index]
        "weights": list(weights),
        "generations": generations,
        "fitness_history": history[:: max(1, generations // 20)],
    }


def pareto_solutions(activities: List[Dict[str, object]],
                     venues: List[Dict[str, object]],
                     slots: List[Dict[str, object]],
                     equip_total: float,
                     fund_total: float,
                     weight_options: Sequence[Tuple[float, float]] = ((0.2, 0.8), (0.4, 0.6),
                                                                      (0.5, 0.5), (0.6, 0.4), (0.8, 0.2)),
                     **kwargs) -> List[Dict[str, object]]:
    """用多组权重分别求解，得到近似 Pareto 解集（利用率与效果得分的权衡）。"""
    solutions = []
    for weights in weight_options:
        result = run_ga(activities, venues, slots, equip_total, fund_total, weights=weights, **kwargs)
        solutions.append(result)
    solutions.sort(key=lambda item: item["fitness"], reverse=True)
    return solutions


def insert_urgent_activity(existing_activities: List[Dict[str, object]],
                           urgent_activity: Dict[str, object],
                           venues: List[Dict[str, object]],
                           slots: List[Dict[str, object]],
                           equip_total: float,
                           fund_total: float,
                           **kwargs) -> Dict[str, object]:
    """临时活动插队：提高紧急活动优先级后重新求解，并标记为动态调整方案。

    优先级仅提高加权效果分，并不硬性保证低优先级活动一定让位或新方案满足全部约束。
    """
    urgent = dict(urgent_activity)
    urgent["priority"] = float(urgent.get("priority", 1.0)) * 2.5
    merged = [dict(item) for item in existing_activities] + [urgent]
    result = run_ga(merged, venues, slots, equip_total, fund_total, is_adjusted=True, **kwargs)
    result["inserted_activity_id"] = urgent.get("id")
    result["message"] = "已提高紧急活动优先级并重新求解；结果为启发式调整方案，不保证低优先级活动让位。"
    return result


if __name__ == "__main__":
    demo_activities = [
        {"id": 6, "title": "非遗文化进校园展演", "expected_participants": 300, "score": 89.42, "budget": 3000, "priority": 1.2},
        {"id": 8, "title": "开源技术分享沙龙", "expected_participants": 80, "score": 85.60, "budget": 800, "priority": 1.0},
        {"id": 9, "title": "校园摄影展", "expected_participants": 150, "score": 82.10, "budget": 1500, "priority": 1.0},
        {"id": 10, "title": "紧急学术报告会", "expected_participants": 260, "score": 91.00, "budget": 2000, "priority": 3.0},
    ]
    demo_venues = [
        {"id": 1, "name": "大学生活动中心报告厅", "capacity": 480},
        {"id": 2, "name": "多媒体教室 A101", "capacity": 120},
        {"id": 4, "name": "露天广场", "capacity": 300},
    ]
    demo_slots = [
        {"id": 1, "label": "2025-09-25 13:00-18:30"},
        {"id": 2, "label": "2025-10-15 18:30-21:30"},
        {"id": 3, "label": "2025-11-05 13:00-18:00"},
    ]
    best = run_ga(demo_activities, demo_venues, demo_slots, equip_total=12, fund_total=20000)
    print("最优适应度：", best["fitness"], "资源利用率：", best["utilization_rate"])
    for row in best["plan"]:
        print(row)
