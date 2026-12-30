#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成明确标注的合成演示数据（不来自任何真实学生、社团、活动或业务系统）。

用法（在仓库根目录）：
    python scripts/generate_demo_data.py
    python scripts/generate_demo_data.py --output-dir data

所有记录均由固定随机种子生成，可完全复现。姓名、手机号、学号、社团名、
活动标题均带“合成/示例”字样或位于专门保留的演示号段，仅用于脱敏演示。
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

SEED = 20260101

STUDENTS = [
    {
        "student_user_id": i,
        "real_name": f"合成学生{i:02d}",
        "student_no": f"2026{i:06d}",
        "phone": f"130000000{i:02d}",
        "college": ("示例学院甲", "示例学院乙", "示例学院丙")[(i - 1) % 3],
        "major": ("示例专业A", "示例专业B", "示例专业C")[(i - 1) % 3],
        "grade": "2026",
    }
    for i in range(1, 13)
]

# 12 个合成活动，覆盖六种活动类型。第 1 条的 description/plan_text 故意包含
# 合成演示号段，用于验证 ETL 的文本清洗与脱敏；不要替换成任何真实信息。
ACTIVITY_ROWS = [
    (1, "学术讲座", "【合成】示例学术讲座一", "示例社团A", "2025-03-12 14:00:00", "2025-03-12 16:00:00", 120, 108, 1200, 1100),
    (2, "学术讲座", "【合成】示例学术讲座二", "示例社团A", "2025-04-16 19:00:00", "2025-04-16 21:00:00", 100, 92, 1000, 950),
    (3, "文体竞赛", "【合成】示例文体竞赛一", "示例社团B", "2025-04-26 09:00:00", "2025-04-26 12:00:00", 180, 165, 3200, 3050),
    (4, "志愿服务", "【合成】示例志愿服务一", "示例社团D", "2025-05-10 09:00:00", "2025-05-10 11:30:00", 60, 54, 700, 650),
    (5, "文艺演出", "【合成】示例文艺演出一", "示例社团C", "2025-05-24 19:00:00", "2025-05-24 21:00:00", 260, 240, 4200, 3980),
    (6, "创新创业", "【合成】示例创新创业工作坊一", "示例社团E", "2025-06-07 09:00:00", "2025-06-07 12:00:00", 80, 74, 1400, 1250),
    (7, "社会实践", "【合成】示例社会实践一", "示例社团D", "2025-07-12 08:00:00", "2025-07-12 12:00:00", 45, 41, 1800, 1650),
    (8, "文艺演出", "【合成】示例文艺演出二", "示例社团C", "2025-09-20 19:00:00", "2025-09-20 21:00:00", 220, 210, 3500, 3300),
    (9, "学术讲座", "【合成】示例学术讲座三", "示例社团A", "2025-10-15 14:00:00", "2025-10-15 16:00:00", 130, 120, 1300, 1180),
    (10, "志愿服务", "【合成】示例志愿服务二", "示例社团D", "2025-11-08 09:00:00", "2025-11-08 11:30:00", 70, 62, 800, 720),
    (11, "创新创业", "【合成】示例创新创业工作坊二", "示例社团E", "2025-11-22 14:00:00", "2025-11-22 17:00:00", 90, 80, 1600, 1480),
    (12, "文体竞赛", "【合成】示例文体竞赛二", "示例社团B", "2025-12-06 09:00:00", "2025-12-06 12:00:00", 160, 150, 2900, 2700),
]
CLUB_IDS = {"示例社团A": 1, "示例社团B": 2, "示例社团C": 3, "示例社团D": 4, "示例社团E": 5}

FEEDBACK_TEMPLATES = [
    "【合成评价】安排有序，内容有收获。",
    "【合成评价】互动充分，希望增加实操环节。",
    "【合成评价】时间略紧，整体体验良好。",
    "【合成评价】宣传到位，现场氛围不错。",
]
FEEDBACK_SENTIMENTS = [0.86, 0.68, 0.58, 0.91]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_activity_rows() -> list[dict]:
    rows = []
    for (aid, activity_type, title, club, start, end, expected, actual, budget, cost) in ACTIVITY_ROWS:
        description = "合成演示活动说明（非真实活动）。"
        plan_text = "合成演示方案：主题分享、互动环节与总结反馈。"
        if aid == 1:
            description = "<p>合成演示活动说明，示例联系方式 13000000001。</p>"
            plan_text = "合成演示方案：含示例学号 2026000001，仅用于脱敏测试。"
        rows.append({
            "activity_id": aid,
            "activity_no": f"SYN-ACT-{aid:03d}",
            "club_id": CLUB_IDS[club],
            "title": title,
            "type": activity_type,
            "description": description,
            "plan_text": plan_text,
            "start_time": start,
            "end_time": end,
            "expected_participants": expected,
            "actual_participants": actual,
            "budget": budget,
            "actual_cost": cost,
        })
    # 故意写入一条重复活动编号，供 ETL 去重演示使用（原始 13 行 -> 清洗后 12 行）。
    rows.append(dict(rows[-1]))
    return rows


def build_feedback_rows() -> list[dict]:
    rows = []
    for aid, *_rest in ACTIVITY_ROWS:
        count = 2 + (aid % 2)
        for j in range(count):
            student_id = (aid + j * 3) % 12 + 1
            content = FEEDBACK_TEMPLATES[(aid + j) % len(FEEDBACK_TEMPLATES)]
            if aid == 1 and j == 0:
                content += "（示例联系电话 13000000099）"
            rows.append({
                "activity_id": aid,
                "student_user_id": student_id,
                "score_overall": 4 if (aid + j) % 3 else 5,
                "score_content": 4 if (aid + j) % 2 else 5,
                "score_organize": 5 if (aid + j) % 2 else 4,
                "content": content,
                "sentiment_score": FEEDBACK_SENTIMENTS[(aid + j) % len(FEEDBACK_SENTIMENTS)],
            })
    return rows


def build_record_rows(rng: random.Random) -> list[dict]:
    activity_by_id = {row[0]: row for row in ACTIVITY_ROWS}
    # 三类参与偏好：学术钻研、文艺公益、创新实践；每类 4 个合成学生。
    profiles = [
        [1, 2, 9, 6, 11, 3],
        [4, 5, 8, 10, 1, 7],
        [6, 11, 7, 3, 12, 4],
    ]
    rows = []
    for student in STUDENTS:
        sid = student["student_user_id"]
        profile = profiles[(sid - 1) // 4]
        take = 3 + (sid - 1) % 4
        for aid in profile[:take]:
            _aid, activity_type, _title, _club, start, end, *_rest = activity_by_id[aid]
            real_minutes = int((datetime.strptime(end, "%Y-%m-%d %H:%M:%S")
                                - datetime.strptime(start, "%Y-%m-%d %H:%M:%S")).total_seconds() // 60)
            duration = max(60, min(300, real_minutes + rng.randint(-10, 15)))
            rows.append({
                "student_user_id": sid,
                "activity_id": aid,
                "activity_type": activity_type,
                "duration_minutes": duration,
                "satisfaction": rng.choice([3, 4, 4, 5, 5]),
                "start_time": start,
            })
    return rows


def build_resource_usage_rows() -> list[dict]:
    rows = []
    patterns = [
        ("学术讲座", "示例社团A", "投影仪,多媒体教室,麦克风", 3),
        ("学术讲座", "示例社团A", "投影仪,多媒体教室,宣传物料", 1),
        ("文体竞赛", "示例社团B", "桌椅,音响,宣传物料", 3),
        ("文艺演出", "示例社团C", "报告厅,音响,麦克风", 3),
        ("文艺演出", "示例社团C", "报告厅,音响,宣传物料", 1),
        ("志愿服务", "示例社团D", "桌椅,宣传物料", 3),
        ("创新创业", "示例社团E", "多媒体教室,投影仪,宣传物料", 3),
        ("社会实践", "示例社团D", "经费,宣传物料,桌椅", 3),
    ]
    for activity_type, club, resources, count in patterns:
        for _ in range(count):
            rows.append({"activity_type": activity_type, "club": club, "resources": resources})
    return rows


def build_monthly_resource_rows(rng: random.Random) -> list[dict]:
    months = []
    for year, month in [(2024, m) for m in range(1, 13)] + [(2025, m) for m in range(1, 13)]:
        months.append(f"{year}-{month:02d}")
    hall_base = [38, 41, 45, 49, 54, 60, 68, 66, 58, 51, 44, 40,
                 42, 46, 51, 56, 61, 67, 74, 72, 64, 57, 50, 45]
    classroom_base = [22, 24, 27, 30, 34, 40, 45, 44, 38, 33, 28, 25,
                      26, 29, 32, 36, 40, 46, 51, 50, 44, 38, 32, 29]
    rows = []
    for idx, month in enumerate(months):
        hall = max(1, round(hall_base[idx] + rng.uniform(-3.0, 3.0)))
        classroom = max(1, round(classroom_base[idx] + rng.uniform(-2.0, 2.0)))
        rows.append({"month": month, "resource_name": "报告厅", "booking_count": hall,
                     "booking_amount": hall * 120})
        rows.append({"month": month, "resource_name": "多媒体教室", "booking_count": classroom,
                     "booking_amount": classroom * 60})
    return rows


def generate(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    _write_csv(
        output_dir / "activity_raw.csv",
        ["activity_id", "activity_no", "club_id", "title", "type", "description", "plan_text",
         "start_time", "end_time", "expected_participants", "actual_participants", "budget", "actual_cost"],
        build_activity_rows(),
    )
    _write_csv(
        output_dir / "student_raw.csv",
        ["student_user_id", "real_name", "student_no", "phone", "college", "major", "grade"],
        STUDENTS,
    )
    _write_csv(
        output_dir / "feedback_raw.csv",
        ["activity_id", "student_user_id", "score_overall", "score_content", "score_organize",
         "content", "sentiment_score"],
        build_feedback_rows(),
    )
    _write_csv(
        output_dir / "student_record_raw.csv",
        ["student_user_id", "activity_id", "activity_type", "duration_minutes", "satisfaction", "start_time"],
        build_record_rows(rng),
    )
    _write_csv(
        output_dir / "resource_usage.csv",
        ["activity_type", "club", "resources"],
        build_resource_usage_rows(),
    )
    _write_csv(
        output_dir / "monthly_resource.csv",
        ["month", "resource_name", "booking_count", "booking_amount"],
        build_monthly_resource_rows(rng),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成演示 CSV 数据（固定随机种子）。")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data",
                        help="输出目录，默认为仓库根目录下的 data/")
    args = parser.parse_args()
    generate(args.output_dir)
    print(f"合成演示数据已写入：{args.output_dir}")


if __name__ == "__main__":
    main()
