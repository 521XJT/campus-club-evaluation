# -*- coding: utf-8 -*-
# ETL 数据清洗与主题数据仓库构建。
# 处理：缺失值填充、IQR 异常值修正、重复数据删除、文本清洗、隐私脱敏、多源融合。
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import DATA_DIR

_PHONE_RE = re.compile(r"1[3-9]\d{9}")
_STUDENT_NO_RE = re.compile(r"\b\d{8,12}\b")
_SPACE_RE = re.compile(r"\s+")


def mask_name(name: object) -> str:
    """姓名脱敏：合成学生01 -> 合*****。"""
    text = str(name or "").strip()
    if not text:
        return ""
    if len(text) == 1:
        return text
    return text[0] + "*" * (len(text) - 1)


def mask_phone(phone: object) -> str:
    text = str(phone or "").strip()
    return _PHONE_RE.sub(lambda m: m.group(0)[:3] + "****" + m.group(0)[-4:], text)


def mask_student_no(student_no: object) -> str:
    text = str(student_no or "").strip()
    if len(text) >= 6:
        return text[:4] + "****" + text[-2:]
    return text


def clean_text(text: object) -> str:
    """文本清洗：去 HTML 标签、去多余空白、脱敏。"""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    value = str(text)
    value = re.sub(r"<[^>]+>", "", value)
    value = _PHONE_RE.sub(lambda m: m.group(0)[:3] + "****" + m.group(0)[-4:], value)
    value = _STUDENT_NO_RE.sub(lambda m: m.group(0)[:4] + "****", value)
    return _SPACE_RE.sub(" ", value).strip()


def fill_missing(df: pd.DataFrame,
                 numeric_strategy: str = "median",
                 fill_values: Optional[Dict[str, object]] = None) -> pd.DataFrame:
    """缺失值处理：数值列用中位数/均值，文本列用众数或指定值填充。"""
    result = df.copy()
    for column in result.columns:
        if result[column].isna().sum() == 0:
            continue
        if fill_values and column in fill_values:
            result[column] = result[column].fillna(fill_values[column])
        elif pd.api.types.is_numeric_dtype(result[column]):
            value = result[column].mean() if numeric_strategy == "mean" else result[column].median()
            result[column] = result[column].fillna(round(float(value), 2) if pd.notna(value) else 0)
        else:
            modes = result[column].mode()
            result[column] = result[column].fillna(modes.iloc[0] if not modes.empty else "未知")
    return result


def fix_outliers_iqr(df: pd.DataFrame,
                     columns: List[str],
                     factor: float = 1.5,
                     action: str = "clip") -> pd.DataFrame:
    """基于 IQR 的异常值处理：clip 截断到边界，drop 删除整行。"""
    result = df.copy()
    for column in columns:
        if column not in result.columns or not pd.api.types.is_numeric_dtype(result[column]):
            continue
        q1, q3 = result[column].quantile(0.25), result[column].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        if action == "drop":
            result = result[(result[column] >= lower) & (result[column] <= upper)]
        else:
            result[column] = result[column].clip(lower=lower, upper=upper)
    return result.reset_index(drop=True)


def deduplicate(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    """重复数据删除：默认按整行去重。"""
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def load_raw(filename: str) -> pd.DataFrame:
    """读取 data 目录下的原始 CSV。"""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError("未找到原始数据文件：%s" % path)
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_activity_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗活动数据：去重、补缺、异常修正、类型标准化、脱敏。"""
    result = deduplicate(df, subset=["activity_no"])
    result = fill_missing(result, numeric_strategy="median",
                          fill_values={"title": "未命名活动", "type": "其他"})
    result = fix_outliers_iqr(result, ["budget", "actual_cost", "actual_participants"], action="clip")
    if "type" in result.columns:
        result["type"] = result["type"].astype(str).str.strip()
    if "title" in result.columns:
        result["title"] = result["title"].apply(clean_text)
    for column in ["plan_text", "description"]:
        if column in result.columns:
            result[column] = result[column].apply(clean_text)
    result["actual_participants"] = result["actual_participants"].astype(int)
    return result


def clean_student_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗学生数据并脱敏。"""
    result = deduplicate(df, subset=["student_user_id"])
    result = fill_missing(result, numeric_strategy="median")
    for column, func in (("real_name", mask_name),
                         ("phone", mask_phone),
                         ("student_no", mask_student_no)):
        if column in result.columns:
            result[column] = result[column].apply(func)
    return result


def build_activity_warehouse(activity_df: pd.DataFrame,
                             feedback_df: pd.DataFrame,
                             record_df: pd.DataFrame) -> pd.DataFrame:
    """融合多源数据，构建「活动主题宽表」作为数据仓库核心事实表。"""
    feedback_agg = pd.DataFrame()
    if not feedback_df.empty:
        feedback_df = feedback_df.copy()
        if "sentiment_score" in feedback_df.columns:
            feedback_df["sentiment_score"] = pd.to_numeric(feedback_df["sentiment_score"], errors="coerce")
        feedback_agg = feedback_df.groupby("activity_id").agg(
            feedback_count=("student_user_id", "nunique"),
            avg_score=("score_overall", "mean"),
            sentiment_avg=("sentiment_score", "mean"),
        ).reset_index()

    record_agg = pd.DataFrame()
    if not record_df.empty:
        record_agg = record_df.groupby("activity_id").agg(
            attendance_count=("student_user_id", "nunique"),
            avg_duration=("duration_minutes", "mean"),
            avg_satisfaction=("satisfaction", "mean"),
        ).reset_index()

    warehouse = activity_df.copy()
    if not feedback_agg.empty:
        warehouse = warehouse.merge(feedback_agg, on="activity_id", how="left")
    if not record_agg.empty:
        warehouse = warehouse.merge(record_agg, on="activity_id", how="left")

    if "expected_participants" in warehouse.columns and "actual_participants" in warehouse.columns:
        warehouse["attendance_rate"] = (
            warehouse["actual_participants"] / warehouse["expected_participants"].replace(0, np.nan)
        ).round(4)
    return warehouse


def run_pipeline(output_dir: Optional[Path] = None) -> Dict[str, object]:
    """一键执行 ETL：raw -> clean -> warehouse。"""
    output_dir = output_dir or (DATA_DIR / "clean")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    activity_raw = load_raw("activity_raw.csv")
    student_raw = load_raw("student_raw.csv")
    feedback_raw = load_raw("feedback_raw.csv")
    record_raw = load_raw("student_record_raw.csv")

    activity_clean = clean_activity_data(activity_raw)
    student_clean = clean_student_data(student_raw)
    feedback_clean = feedback_raw.copy()
    if "content" in feedback_clean.columns:
        feedback_clean["content"] = feedback_clean["content"].apply(clean_text)
    feedback_clean = deduplicate(feedback_clean)
    record_clean = fix_outliers_iqr(deduplicate(record_raw), ["duration_minutes"], action="clip")

    warehouse = build_activity_warehouse(activity_clean, feedback_clean, record_clean)

    activity_clean.to_csv(output_dir / "activity_clean.csv", index=False, encoding="utf-8-sig")
    student_clean.to_csv(output_dir / "student_clean.csv", index=False, encoding="utf-8-sig")
    feedback_clean.to_csv(output_dir / "feedback_clean.csv", index=False, encoding="utf-8-sig")
    record_clean.to_csv(output_dir / "record_clean.csv", index=False, encoding="utf-8-sig")
    warehouse.to_csv(output_dir / "activity_warehouse.csv", index=False, encoding="utf-8-sig")

    return {
        "raw_rows": {
            "activity": len(activity_raw), "student": len(student_raw),
            "feedback": len(feedback_raw), "record": len(record_raw),
        },
        "clean_rows": {
            "activity": len(activity_clean), "student": len(student_clean),
            "feedback": len(feedback_clean), "record": len(record_clean),
        },
        "warehouse_rows": len(warehouse),
        "output_dir": str(output_dir),
        "warehouse_columns": list(warehouse.columns),
    }


if __name__ == "__main__":
    summary = run_pipeline()
    print("ETL 完成：", summary)
