# 演示数据说明

本目录下的 6 个原始 CSV **全部由** [`scripts/generate_demo_data.py`](../scripts/generate_demo_data.py) 使用固定随机种子 `20260101` 生成，属于**合成演示数据**，不来自任何真实学生、社团、活动或学校业务系统。姓名、学号、手机号、学院、专业、社团与活动名称均带“合成/示例”标记或使用专用于演示的号段；请勿将这些文件替换为真实个人数据后公开。

## 文件清单

| 文件 | 行数（不含表头） | 用途 |
| --- | ---: | --- |
| `activity_raw.csv` | 13（含 1 条故意重复的编号，ETL 后为 12 条） | 活动基础数据、预算、参与人数 |
| `student_raw.csv` | 12 | 合成学生信息，用于 ETL 脱敏与参与记录关联 |
| `feedback_raw.csv` | 30 | 活动评价与情感值 |
| `student_record_raw.csv` | 54 | 学生参与记录，用于 KMeans 聚类与推荐 |
| `resource_usage.csv` | 20 | 活动类型、社团与使用资源的关联事务，用于 Apriori |
| `monthly_resource.csv` | 48（24 个月 × 2 种场地） | 月度预约量与金额，用于 ARIMA 示例 |

## 字段说明

- `activity_raw.csv`：`activity_id, activity_no, club_id, title, type, description, plan_text, start_time, end_time, expected_participants, actual_participants, budget, actual_cost`。第一条合成活动的 `description` 和 `plan_text` 故意包含 HTML 与示例手机号/学号，用于验证清洗与脱敏。
- `student_raw.csv`：`student_user_id, real_name, student_no, phone, college, major, grade`。所有姓名为“合成学生01…”等，学院/专业/社团均为“示例…”。
- `feedback_raw.csv`：`activity_id, student_user_id, score_overall, score_content, score_organize, content, sentiment_score`。评价内容带“【合成评价】”前缀。
- `student_record_raw.csv`：`student_user_id, activity_id, activity_type, duration_minutes, satisfaction, start_time`。
- `resource_usage.csv`：`activity_type, club, resources`，其中 `resources` 为逗号分隔的通用资源名称。
- `monthly_resource.csv`：`month, resource_name, booking_count, booking_amount`；资源名为“报告厅”“多媒体教室”。

## 生成与清洗输出

```bash
# 在仓库根目录执行，重新生成以上 6 个原始 CSV
python scripts/generate_demo_data.py
```

`python demo.py` 或 ETL 会把清洗结果写入 `data/clean/`（`activity_clean.csv`、`student_clean.csv`、`feedback_clean.csv`、`record_clean.csv`、`activity_warehouse.csv`）。该目录为运行产物，已由 `.gitignore` 忽略，不应提交；仓库只保留生成器与 6 个原始合成 CSV。
