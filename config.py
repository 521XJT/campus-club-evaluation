# -*- coding: utf-8 -*-
# 全局配置：优先读取环境变量，其次读取同目录 .env 文件。
# 环境变量：DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL / ALGO_HOST / ALGO_PORT
from __future__ import annotations

import os
from pathlib import Path

# Windows 新版本已移除 wmic，joblib 探测物理核心数时会打印告警，这里显式指定以避免干扰
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_dotenv_file() -> None:
    # 极简 .env 解析，避免强依赖 python-dotenv
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv_file()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v3")
DEEPSEEK_TIMEOUT = float(os.getenv("DEEPSEEK_TIMEOUT", "60"))
DEEPSEEK_MAX_RETRY = int(os.getenv("DEEPSEEK_MAX_RETRY", "2"))

# 默认只监听本机回环地址；服务当前没有鉴权，不应直接暴露到公网。
ALGO_HOST = os.getenv("ALGO_HOST", "127.0.0.1")
ALGO_PORT = int(os.getenv("ALGO_PORT", "8000"))

# 五维评估指标（固定顺序，前端雷达图依赖该顺序）
INDICATORS = ["participation", "education", "innovation", "influence", "sustainability"]
INDICATOR_NAMES_CN = {
    "participation": "参与度",
    "education": "教育性",
    "innovation": "创新性",
    "influence": "影响力",
    "sustainability": "可持续性",
}
