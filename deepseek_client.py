# -*- coding: utf-8 -*-
# DeepSeek API 调用封装（OpenAI 兼容协议）。
# 能力一：analyze_feedback_sentiment() 用户评价文本情感分析
# 能力二：evaluate_plan_innovation()  活动策划书创新性评估
# 设计：超时+重试、强制 JSON 输出并容错解析、发送前脱敏、失败降级不打断主流程。
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

import requests

from config import (DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MAX_RETRY,
                    DEEPSEEK_MODEL, DEEPSEEK_TIMEOUT)

# 隐私脱敏正则：手机号 / 学号
_PHONE_RE = re.compile(r"1[3-9]\d{9}")
_STUDENT_NO_RE = re.compile(r"\b(20\d{2})\d{4,10}\b")


def desensitize(text: str) -> str:
    """调用外部大模型前的脱敏处理。"""
    if not text:
        return ""
    text = _PHONE_RE.sub(lambda m: m.group(0)[:3] + "****" + m.group(0)[-4:], text)
    text = _STUDENT_NO_RE.sub(lambda m: m.group(1) + "****", text)
    return text


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    """从模型输出中提取 JSON，兼容 ```json 包裹与前后缀解释文字。"""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def chat(messages: List[Dict[str, str]],
         temperature: float = 0.2,
         max_tokens: int = 1024,
         response_format_json: bool = True) -> Dict[str, Any]:
    """调用 /chat/completions，返回 {success, content, usage, latency_ms, error}。"""
    if not DEEPSEEK_API_KEY:
        return {"success": False, "error": "未配置 DEEPSEEK_API_KEY", "content": "", "usage": {}}

    url = DEEPSEEK_BASE_URL.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if response_format_json:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Authorization": "Bearer " + DEEPSEEK_API_KEY,
        "Content-Type": "application/json",
    }

    last_error = ""
    for attempt in range(DEEPSEEK_MAX_RETRY + 1):
        start = time.time()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=DEEPSEEK_TIMEOUT)
            latency_ms = int((time.time() - start) * 1000)
            if resp.status_code >= 400:
                last_error = "API %s: %s" % (resp.status_code, resp.text[:300])
                if resp.status_code == 400 and "response_format" in payload:
                    # 部分兼容端点不支持 response_format，降级重试
                    payload.pop("response_format", None)
                    continue
                raise RuntimeError(last_error)
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            return {
                "success": True,
                "content": content,
                "usage": data.get("usage", {}),
                "model": data.get("model", DEEPSEEK_MODEL),
                "latency_ms": latency_ms,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001 - 统一降级处理
            last_error = str(exc)
            if attempt < DEEPSEEK_MAX_RETRY:
                time.sleep(1.5 * (2 ** attempt))
    return {"success": False, "error": last_error, "content": "", "usage": {}}


FEEDBACK_PROMPT = (
    "你是校园社团活动评价分析专家。请分析下面这条学生对活动的评价。\n\n"
    "活动类型：{activity_type}\n"
    "学生评分：{score}/5\n"
    "评价内容：{content}\n\n"
    "请只输出 JSON，不要输出任何解释文字，格式如下：\n"
    "{{\n"
    '  "sentiment_score": 0到1之间的小数，越大越正面,\n'
    '  "sentiment_label": "POSITIVE 或 NEUTRAL 或 NEGATIVE",\n'
    '  "keywords": ["关键词1", "关键词2", "关键词3"],\n'
    '  "suggestion": "给社团的一条具体可执行的改进建议，40字以内"\n'
    "}}"
)

PLAN_PROMPT = (
    "你是高校社团活动策划评审专家。请依据五维标准评估这份策划书："
    "参与度、教育性、创新性、影响力、可持续性。\n\n"
    "活动名称：{title}\n"
    "活动类型：{activity_type}\n"
    "策划书正文：\n{plan_text}\n\n"
    "请只输出 JSON，不要输出任何解释文字，格式如下：\n"
    "{{\n"
    '  "innovation_score": 0到100的创新性得分,\n'
    '  "dimension_scores": {{"participation": 0到100, "education": 0到100, '
    '"innovation": 0到100, "influence": 0到100, "sustainability": 0到100}},\n'
    '  "reason": "评分理由，150字以内",\n'
    '  "suggestions": ["改进建议1", "改进建议2", "改进建议3"]\n'
    "}}"
)


def analyze_feedback_sentiment(activity_type: str, score: int, content: str) -> Dict[str, Any]:
    """场景一：评价文本情感分析，返回可直接落库 activity_feedback 的字典。"""
    prompt = FEEDBACK_PROMPT.format(
        activity_type=activity_type or "未分类",
        score=score,
        content=desensitize(content)[:1500],
    )
    result = chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=512)
    if not result["success"]:
        return {"success": False, "error": result["error"], "raw": ""}

    parsed = _extract_json(result["content"])
    if not parsed:
        return {"success": False, "error": "模型返回内容无法解析为 JSON", "raw": result["content"]}

    label = str(parsed.get("sentiment_label", "NEUTRAL")).upper()
    if label not in {"POSITIVE", "NEUTRAL", "NEGATIVE"}:
        label = "NEUTRAL"
    try:
        sentiment_score = max(0.0, min(1.0, float(parsed.get("sentiment_score", 0.5))))
    except (TypeError, ValueError):
        sentiment_score = 0.5

    keywords = parsed.get("keywords") or []
    if not isinstance(keywords, list):
        keywords = [str(keywords)]

    return {
        "success": True,
        "sentiment_score": round(sentiment_score, 4),
        "sentiment_label": label,
        "keywords": [str(k)[:20] for k in keywords[:8]],
        "suggestion": str(parsed.get("suggestion", ""))[:200],
        "usage": result.get("usage", {}),
        "latency_ms": result.get("latency_ms", 0),
    }


def evaluate_plan_innovation(title: str, activity_type: str, plan_text: str) -> Dict[str, Any]:
    """场景二：策划书创新性评估，返回五维 AI 参考分与改进建议。"""
    prompt = PLAN_PROMPT.format(
        title=title or "未命名活动",
        activity_type=activity_type or "未分类",
        plan_text=desensitize(plan_text)[:6000],
    )
    result = chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=1024)
    if not result["success"]:
        return {"success": False, "error": result["error"], "raw": ""}

    parsed = _extract_json(result["content"])
    if not parsed:
        return {"success": False, "error": "模型返回内容无法解析为 JSON", "raw": result["content"]}

    def _score(value: Any, default: float = 75.0) -> float:
        try:
            return round(max(0.0, min(100.0, float(value))), 2)
        except (TypeError, ValueError):
            return default

    dims = parsed.get("dimension_scores") or {}
    suggestions = parsed.get("suggestions") or []
    if not isinstance(suggestions, list):
        suggestions = [str(suggestions)]

    return {
        "success": True,
        "innovation_score": _score(parsed.get("innovation_score")),
        "dimension_scores": {
            "participation": _score(dims.get("participation")),
            "education": _score(dims.get("education")),
            "innovation": _score(dims.get("innovation")),
            "influence": _score(dims.get("influence")),
            "sustainability": _score(dims.get("sustainability")),
        },
        "reason": str(parsed.get("reason", ""))[:600],
        "suggestions": [str(s)[:200] for s in suggestions[:5]],
        "usage": result.get("usage", {}),
        "latency_ms": result.get("latency_ms", 0),
    }


if __name__ == "__main__":
    print(analyze_feedback_sentiment("学术讲座", 5, "内容很前沿，收获很大，希望能增加实操环节。"))
    print(evaluate_plan_innovation("人工智能前沿技术讲座", "学术讲座",
                                   "设置主题报告、现场演示与问答三个环节，引入企业真实案例。"))
