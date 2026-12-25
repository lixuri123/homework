# 企业智能数据分析平台（数据科学与工程 · 第14章期末项目）

统一自然语言入口，按意图路由到三条可核查链路：

- **SQL**：审核模板 + 参数绑定（`src/safe_query.py`），未注册问题拒绝，绝不执行任意生成 SQL；
- **RAG**：12 篇知识库文档的字符 n-gram TF-IDF 检索 + 标题加权混合排序（`src/rag.py`），无证据拒答；
- **Agent**：Planner → 白名单工具 Executor → Reporter（`src/agent.py`），输出证据表、图表与结论边界。

数据层做 Raw → Cleaned（异常隔离到 `data/quarantine/` 并标注原因）→ Curated 主题表 + SQLite 仓库；
进阶项完成两项：**销售预测**（时间切分 + 朴素 Lag-1 基线对照）和 **Docker Compose + CI 配置（docs/ci-workflow.yml，移入 .github/workflows/ 后启用）**，
另附混合检索与纯 TF-IDF 的对照评测。

## LLM 智能层

配置大模型后，意图路由、Text-to-SQL、RAG 生成回答、Agent 工具规划由 LLM 完成
（`src/llm.py`，OpenAI 兼容接口，DeepSeek/通义/OpenAI/本地 vLLM 均可）：

```bash
cp .env.example .env   # 填入 LLM_API_KEY
docker compose up --build
```

安全约束：LLM 生成的 SQL 执行前校验（仅单条 SELECT、白名单表、强制 LIMIT、
只读连接），不合规直接拒绝；RAG 只根据检索片段生成并标注来源，证据不足在
调用 LLM 前就拒答；Agent 只能从白名单工具中规划，不执行生成代码。每次调用的
token 用量与延迟记录在响应 evidence 中，相同问题走缓存。不配置 key 时自动
降级为规则基线（模板 SQL + 检索原文 + 规则 Agent），接口不变，
`evidence.llm` 标明实际走了哪条路径，`GET /health` 可查看 LLM 状态与用量。

## Docker 一键部署（推荐）

```bash
git clone https://github.com/lixuri123/homework.git
cd homework
docker compose up --build
```

- 前端界面：http://localhost:8501
- 后端接口文档：http://localhost:8000/docs
- 停止：`Ctrl+C` 后执行 `docker compose down`

镜像构建时会自动跑完数据清洗、指标、评测与图表生成（`run_all.py`），无需手动准备数据。

## 本地运行（不用 Docker）

```bash
python -m pip install -r requirements.txt
python run_all.py          # 清洗→数仓→指标→图表→SQL/RAG/路由评测→Agent→预测
python -m pytest -q        # 13 项端到端测试
python scripts/build_deliverables.py   # 生成Word报告与答辩PPT
uvicorn src.api:app --port 8000        # 统一 /chat 接口
streamlit run src/frontend.py          # 可选前端（需后端已启动）
```

## 实测结果（合成教学数据，`results/` 下可逐项复核）

| 项目 | 结果 |
|---|---|
| 清洗 | customers 483→480，orders 4824→4791，order_items 7476→7423，returns 472→458；规则命中 104 行次，隔离记录保留原因 |
| 2025 KPI | 销售额 1,935,893.37 元，净销售额 1,837,994.91 元，毛利率 34.31%，客单价 623.68 元，退货订单率 9.79%（完成订单 3,104） |
| RAG（16 问） | Top-1 87.5%，Recall@3 93.75%，MRR@3 0.906；2 条误检已记录在 `results/rag_summary.json` |
| 意图路由（28 问） | 准确率 100%（人工设计问题集，不代表开放域） |
| 销售预测 | Ridge MAPE 18.07% vs 朴素 Lag-1 21.34%（测试期 2025-10~12） |
| 测试 | 13 passed，含三条链路、空输入 422、未注册 SQL 与无证据 RAG 拒答 |

## 目录

```
data/raw/          原始多源数据（9 个文件，含 CRM JSON）
data/documents/    12 篇知识库文档
data/evaluation/   RAG 与意图评测问题集
data/cleaned|curated|quarantine/   运行后生成
src/               pipeline / safe_query / rag / router / agent / forecast / api / frontend
results/           指标、评测、图表、Agent 报告
docs/              数据字典、实验报告(.md/.docx)、答辩提纲与答辩.pptx
tests/             端到端测试
```

## 边界声明

全部数据为可复现的合成教学材料，不代表真实企业；相关关系不等于因果关系；
小样本评测（RAG 16 问、路由 28 问、预测 18 个测试点）不得外推到开放域或生产环境。
本地轻量基线（CSV+SQLite、TF-IDF、规则 Agent）与教材生产架构（MinIO/Iceberg/Spark/Milvus/LangGraph）
的对应关系和迁移代价见 `docs/实验报告.md`。
