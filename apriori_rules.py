# -*- coding: utf-8 -*-
# Apriori 关联规则挖掘：发现「活动类型 到 资源消耗」之间的关联。
# 自实现 Apriori（不依赖 mlxtend），输出频繁项集与关联规则（支持度/置信度/提升度）。
# 典型结论：学术讲座倾向于需要投影仪和多媒体教室，可支撑资源需求预测与预约建议。
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Set


def _support_count(transactions: Sequence[Set[str]], itemset) -> int:
    target = set(itemset)
    return sum(1 for basket in transactions if target <= basket)


def _candidate_gen(prev_level: List[frozenset], k: int) -> Set[frozenset]:
    candidates: Set[frozenset] = set()
    for i in range(len(prev_level)):
        for j in range(i + 1, len(prev_level)):
            union = prev_level[i] | prev_level[j]
            if len(union) == k:
                candidates.add(union)
    return candidates


def apriori(transactions: Sequence[Set[str]],
            min_support: float = 0.2,
            min_confidence: float = 0.6,
            min_lift: float = 1.0,
            max_len: int = 3) -> Dict[str, object]:
    """挖掘频繁项集并生成关联规则。

    transactions 为事务集合列表，每个事务是一组项，例如
    {"活动类型:学术讲座", "资源:投影仪"}。
    """
    total = len(transactions)
    if total == 0:
        raise ValueError("事务集合为空，无法挖掘关联规则")

    min_count = max(1, int(min_support * total))

    item_counter: Dict[str, int] = {}
    for basket in transactions:
        for item in basket:
            item_counter[item] = item_counter.get(item, 0) + 1
    current_level = [frozenset([item]) for item, cnt in item_counter.items() if cnt >= min_count]

    frequent_itemsets: List[Dict[str, object]] = []
    for item in current_level:
        key = next(iter(item))
        frequent_itemsets.append({"items": sorted(item),
                                  "support_count": item_counter[key],
                                  "support": round(item_counter[key] / total, 4)})

    k = 2
    while current_level and k <= max_len:
        candidates = _candidate_gen(current_level, k)
        next_level: List[frozenset] = []
        for candidate in candidates:
            count = _support_count(transactions, candidate)
            if count >= min_count:
                next_level.append(candidate)
                frequent_itemsets.append({
                    "items": sorted(candidate),
                    "support_count": count,
                    "support": round(count / total, 4),
                })
        current_level = next_level
        k += 1

    rules: List[Dict[str, object]] = []
    for itemset in frequent_itemsets:
        items = sorted(itemset["items"])
        if len(items) < 2:
            continue
        support = float(itemset["support"])
        for size in range(1, len(items)):
            for antecedent in combinations(items, size):
                consequent = tuple(item for item in items if item not in antecedent)
                ant_support = _support_count(transactions, antecedent) / total
                con_support = _support_count(transactions, consequent) / total
                if ant_support <= 0 or con_support <= 0:
                    continue
                confidence = min(1.0, support / ant_support)
                lift = confidence / con_support
                if confidence >= min_confidence and lift >= min_lift:
                    rules.append({
                        "antecedent": list(antecedent),
                        "consequent": list(consequent),
                        "support": round(support, 4),
                        "confidence": round(confidence, 4),
                        "lift": round(lift, 4),
                        "text": "%s -> %s" % ("、".join(antecedent), "、".join(consequent)),
                    })

    rules.sort(key=lambda r: (r["confidence"], r["lift"]), reverse=True)
    return {
        "transaction_count": total,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "frequent_itemsets": sorted(frequent_itemsets, key=lambda x: (len(x["items"]), -x["support"])),
        "rules": rules,
    }


def build_transactions(records: Sequence[Dict[str, object]],
                       resource_field: str = "resources") -> List[Set[str]]:
    """把「活动 以及 消耗资源」记录转成事务集合。"""
    transactions: List[Set[str]] = []
    for row in records:
        basket: Set[str] = set()
        activity_type = row.get("activity_type")
        if activity_type:
            basket.add("活动类型:" + str(activity_type))
        club = row.get("club")
        if club:
            basket.add("社团:" + str(club))
        resources = row.get(resource_field) or []
        if isinstance(resources, str):
            resources = [r.strip() for r in resources.split(",") if r.strip()]
        for res in resources:
            basket.add("资源:" + str(res))
        if basket:
            transactions.append(basket)
    return transactions


def explain_rules(rules: List[Dict[str, object]], top_n: int = 5) -> List[str]:
    """把规则翻译成中文业务解读，便于写进报告与答辩材料。"""
    explanations = []
    for rule in rules[:top_n]:
        explanations.append(
            "当出现【%s】时，有 %.1f%% 的概率同时需要【%s】（支持度 %.1f%%，提升度 %.2f）。"
            % ("、".join(rule["antecedent"]), rule["confidence"] * 100,
               "、".join(rule["consequent"]), rule["support"] * 100, rule["lift"])
        )
    return explanations


if __name__ == "__main__":
    sample_records = [
        {"activity_type": "学术讲座", "club": "计算机协会", "resources": ["投影仪", "多媒体教室", "麦克风"]},
        {"activity_type": "学术讲座", "club": "计算机协会", "resources": ["投影仪", "多媒体教室"]},
        {"activity_type": "学术讲座", "club": "电子信息协会", "resources": ["投影仪", "多媒体教室", "音响"]},
        {"activity_type": "文体竞赛", "club": "计算机协会", "resources": ["多媒体教室", "桌椅"]},
        {"activity_type": "文体竞赛", "club": "体育协会", "resources": ["羽毛球场地", "桌椅"]},
        {"activity_type": "文艺演出", "club": "大学生艺术团", "resources": ["报告厅", "音响", "麦克风"]},
        {"activity_type": "文艺演出", "club": "大学生艺术团", "resources": ["报告厅", "音响"]},
        {"activity_type": "志愿服务", "club": "青年志愿者协会", "resources": ["桌椅", "宣传物料"]},
        {"activity_type": "创新创业", "club": "创新创业俱乐部", "resources": ["多媒体教室", "投影仪"]},
        {"activity_type": "社会实践", "club": "青年志愿者协会", "resources": ["经费", "宣传物料"]},
    ]
    result = apriori(build_transactions(sample_records),
                     min_support=0.15, min_confidence=0.6, min_lift=1.0, max_len=3)
    print("频繁项集数量：", len(result["frequent_itemsets"]))
    for line in explain_rules(result["rules"]):
        print(line)
