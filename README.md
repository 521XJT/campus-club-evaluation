# 校园社团活动评估与资源优化算法服务（独立算法模块）

这是从「校园社团活动系统」统合版中拆分出的 Python 算法服务模块，便于独立阅读、运行和二次开发。它包含 AHP-模糊综合评价、学生画像与活动推荐、关联规则、ARIMA 需求预测、启发式遗传算法资源分配、ETL 清洗和可选的大模型文本分析接口。

> **范围声明**：本仓库只包含统合版中的算法服务，不包含原 Spring Boot 主系统、用户/社团/活动/审批/数据库业务、Vue 管理端与社团端、uni-app 学生端，也没有 MySQL、Redis、智能体工具调用或审批回写集成。原统合系统全链路、前端界面与主系统功能不在本次可验证范围内，请勿把本模块当作完整三端系统。

## 技术栈

- Python 3.12（本次验证版本 3.12.14）
- NumPy、pandas、scikit-learn、statsmodels、SciPy、requests
- FastAPI + Uvicorn；另提供一个基于 Python 标准库 HTTP 服务器的兼容入口（仍依赖 NumPy/pandas 等算法包）
- 单元测试使用 Python 标准库 `unittest`

## 已实现模块

| 模块 | 文件 | 实现内容 |
| --- | --- | --- |
| ETL | `etl_pipeline.py` | 读取原始 CSV，按活动编号/学生编号去重、数值缺失填充、IQR 截断异常值、去除 HTML/多余空白、对姓名/手机号/学号脱敏，并融合活动、评价、参与记录形成活动宽表 |
| 综合评价 | `ahp_fuzzy.py` | 几何平均法计算 5 维 AHP 权重与一致性比率 CR；高斯隶属度模糊综合评价；可选融合情感值、AI 创新性分数并按薄弱维度给出改进建议 |
| 画像与推荐 | `kmeans_profile.py` | 从参与记录构造活跃度等 5 维特征；StandardScaler + KMeans 聚类，按轮廓系数选择 K；按“类型匹配 0.5 + 热度 0.3 + 时间偏好 0.2”的规则打分推荐 |
| 关联规则 | `apriori_rules.py` | 纯 Python 自实现 Apriori，对活动类型/社团/资源事务挖掘频繁项集和规则，输出支持度、置信度、提升度与中文解释 |
| 需求预测 | `arima_forecast.py` | ADF 平稳性检验、差分阶数选择、AIC 网格搜索 ARIMA 阶数、区间预测与回测指标（MAE/RMSE/MAPE） |
| 资源分配 | `ga_resource.py` | 多目标启发式遗传算法，输出场地/时段/设备数量和近似方案；多权重求解近似 Pareto 集；临时活动提高优先级后重新求解 |
| 大模型客户端 | `deepseek_client.py` | OpenAI 兼容 `/chat/completions` 调用，可选进行评价情感分析与策划书创新性评估；调用前脱敏手机号及部分学号格式并截断文本；失败返回错误而不抛出 |
| HTTP 接口 | `app.py`、`server_stdlib.py` | FastAPI 入口与标准库 HTTP 入口，暴露下面的接口；`config.py` 读取环境变量和同目录 `.env` |

### 算法实现边界

- **GA 是启发式近似算法**：容量、场地时段冲突、设备数量、经费约束通过适应度中的软惩罚体现，并不保证每个输出方案都严格满足全部约束或达到全局最优。当前实现的经费累计使用 `min(预算, 剩余额度)` 累加，`fund_over` 实际近乎恒为 0，经费超支惩罚未真正发挥作用；`allocated_amount` 直接等于活动预算，未做真实金额扣减。`insert_urgent_activity` 只提高加权评分中的优先级，**不保证**低优先级活动让位。
- KMeans 聚类结果依赖输入样本与随机种子（实现固定 `random_state=42`），小样本仅用于演示画像流程；推荐是规则打分，不是学习排序模型。
- ARIMA 默认在 p,q ∈ [0,3] 网格中按 AIC 选阶，运行时间随数据与版本变化，预测值和回测数值仅为合成序列上的演示结果，不构成预测效果保证。
- Apriori 为频繁项集与关联规则演示，支持度/置信度高不代表因果关系；实现按候选集计数，不是大规模数据挖掘引擎。
- NLP 接口需要使用者自备兼容 API Key 且会产生外部网络请求，本次没有执行在线调用。脱敏只覆盖手机号和以 20 开头的部分学号格式，不代表完整匿名化或合规保证。

## 合成演示数据

`data/` 下的 6 个原始 CSV 全部由 [`scripts/generate_demo_data.py`](scripts/generate_demo_data.py) 以固定种子生成，属于**明确标注的合成演示数据**：学生统称“合成学生01…”等，手机号段为 `13000000001` 起，学号为 `2026000001` 起，活动标题带“【合成】”，评价带“【合成评价】”。字段说明和行数见 [`data/README.md`](data/README.md)。原始项目中的学生/社团 CSV、上传文件、数据库、日志均未复制。

生成器同时故意写入重复活动编号、HTML 标签及合成示例手机号/学号，用于验证 ETL 的去重与脱敏。重新生成：

```bash
python scripts/generate_demo_data.py
```

`demo.py` 与 `/api/algo/etl/run` 默认会把清洗结果写到 `data/clean/`，该目录是运行产物，已被 `.gitignore` 忽略，不应提交。

## 快速开始

在仓库根目录执行（PowerShell 示例）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# 可选：需要在线大模型能力时复制环境模板并填写自己的密钥（切勿提交 .env）
Copy-Item .env.example .env
python demo.py
python -m unittest discover -s tests -v
```

本次验证在 Windows 上使用 Python 3.12.14，实际安装到临时虚拟环境（不在仓库内）的版本包括：numpy 2.6.0、pandas 3.1.2、scikit-learn 1.10.0、statsmodels 0.15.0、scipy 1.18.1、requests 2.34.2、fastapi 0.170.5、uvicorn 0.58.0。`requirements.txt` 保留原项目的版本下限；其他 Python 版本或依赖组合尚未验证。

### 启动 HTTP 服务

```powershell
# 方式一：FastAPI 版（默认仅监听本机回环地址）
python -m uvicorn app:app --host 127.0.0.1 --port 8000
# 或 python app.py（读取 ALGO_HOST / ALGO_PORT，默认 127.0.0.1:8000）

# 方式二：标准库 HTTP 版（不使用 FastAPI/uvicorn，但仍需 requirements.txt 中的算法依赖）
python server_stdlib.py
```

健康检查：`GET http://127.0.0.1:8000/health`。配置示例见 [`.env.example`](.env.example)：`DEEPSEEK_API_KEY` 留空，`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`、`DEEPSEEK_TIMEOUT`、`DEEPSEEK_MAX_RETRY`、`ALGO_HOST`、`ALGO_PORT`。系统环境变量优先于 `.env`；`.env` 已忽略，不包含真实密钥。

## 接口概览

响应统一为 `{code, message, data}`（`code=0` 表示成功的接口约定；NLP 失败时 FastAPI 版可能仍返回 HTTP 200 但 `code=500`，标准库版返回 HTTP 500）。

| 方法与路径 | 作用 | 主要请求字段 |
| --- | --- | --- |
| `GET /health` | 健康检查 | 无 |
| `GET /api/algo/ahp/weights` | AHP 权重与一致性 | 无 |
| `POST /api/algo/evaluate` | 五维评价融合 | `scores`（含 5 个指标键），可选 `sentiment_avg`、`ai_innovation_score` |
| `POST /api/algo/kmeans` | 学生聚类画像 | `records`、可选 `k` |
| `POST /api/algo/recommend` | 活动推荐 | `profile`、`activities`、可选 `top_n`、`exclude_ids` |
| `POST /api/algo/apriori` | 资源关联规则 | `records`、可选 `min_support`、`min_confidence`、`min_lift`、`max_len` |
| `POST /api/algo/arima` | 序列预测 | `series`、可选 `periods`、`order`、`labels` |
| `POST /api/algo/ga` | GA 近似资源方案 | `activities`、`venues`、`slots`，可选 `equip_total`、`fund_total`、`weights`、`generations`、`population_size` |
| `POST /api/algo/ga/pareto` | 多权重近似方案集 | 同 `/ga` |
| `POST /api/algo/ga/insert` | 紧急活动重解 | `activities`、`urgent_activity`、`venues`、`slots` 等 |
| `POST /api/algo/nlp/feedback` | 可选评价情感分析 | `content`、可选 `activity_type`、`score` |
| `POST /api/algo/nlp/plan` | 可选策划书创新性评估 | `title`、`plan_text`、可选 `activity_type` |
| `POST /api/algo/etl/run` | 重跑 ETL（写入 `data/clean/`） | 无 |

模块可直接作为 Python 函数导入使用；请求字段的完整结构以 `app.py` 中的 Pydantic 模型和各模块函数签名为准。

## 本次验证记录（2026-12-30）

- `python -m unittest discover -s tests -v`：`Ran 26 tests in 7.665s`，`OK`。覆盖 AHP、ETL、KMeans/推荐、Apriori、ARIMA、GA、NLP 脱敏与解析、合成数据可复现、FastAPI 路由及真实 HTTP 冒烟、标准库 HTTP 服务。
- `python demo.py`：退出码 0，完整输出 7 段演示。实际观测：ETL 原始行 `activity=13, student=12, feedback=30, record=54`，清洗后活动 12 行、宽表 12 行；AHP 权重 `0.2821 / 0.2405 / 0.1982 / 0.1593 / 0.1199`，CR `0.0001`；合成序列 ARIMA 自动选阶 `[3,2,2]`，6 个月预测 `[48.1, 52.76, 59.72, 66.11, 70.89, 72.58]`，回测 MAE `4.4`；GA 演示适应度 `0.6613`；未配置 `DEEPSEEK_API_KEY`，NLP 段按设计跳过。
- FastAPI 服务以 Uvicorn 临时端口启动后，`GET /health` 与 `POST /api/algo/evaluate` 返回 200、`code=0`，未知路径返回 404；标准库版通过测试线程验证了健康检查、权重、评价、ARIMA、404 与 OPTIONS。测试中的真实 HTTP 和 demo 均由本次实际执行，未使用在线大模型。

## 未验证事项与安全提示

- 未验证原统合版 Spring Boot 后端、Vue 管理端/社团端、uni-app 学生端、MySQL/Redis、Flyway 迁移、智能体工具、资金/场地审批及 GA 方案回写；这些内容没有包含在本仓库。
- 未执行在线大模型请求：无真实 API Key 的联网调用、模型可用性、响应格式差异与限流均未验证。NLP 路径只验证了离线失败返回、脱敏函数、JSON 解析（mock）和路由注册。
- 未做生产级安全、并发、性能、压力、跨平台与其他依赖版本验证。HTTP 服务当前**没有身份认证、授权、限流或 TLS**，CORS 默认允许任意来源（FastAPI 版已关闭跨域凭据）；默认只监听 `127.0.0.1`。`/api/algo/etl/run` 会写本地文件，请只在隔离的本地演示环境使用，不要直接暴露到公网；对外提供服务前应增加鉴权、请求限制、TLS、输入校验与合适的 CORS 白名单。
- `server_stdlib.py` 名字里的“标准库”只指 HTTP 层，不表示零依赖；两个服务入口在异常返回语义上略有差异，调用方应以 `code`/`data` 为准。

## 本次整理与排除项

- 白名单复制原统合版 `campus-algo` 的 11 个 Python 文件与 `requirements.txt`；新增 `.env.example`、`.gitignore`、合成数据生成器、合成 CSV、`data/README.md`、测试、本 README、许可证与第三方声明。
- 排除：原 `.env`、真实密钥/连接信息、原 `data/`（含原始/清洗学生 CSV）、`__pycache__`、前后端 Node 产物、Java 后端、数据库脚本/迁移、上传文件、日志、证书、原始文档/截图/答辩材料与私有交付脚本。
- 优化：默认监听地址改为 `127.0.0.1`；FastAPI CORS 关闭跨域凭据；标准库服务 500 响应不再回显底层异常字符串；修正 GA/演示文案中对“最优/自动让位”的过度表述。ETL 与各算法核心计算逻辑未改动。

## 许可证

- 本项目原创部分采用 [MIT License](LICENSE)，Copyright 2026 Xiaoxie。
- 第三方依赖保留各自许可证，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
