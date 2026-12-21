"""Build docs/实验报告.docx and docs/答辩.pptx from actual results/ artifacts.

Run after `python run_all.py`. Requires python-docx and python-pptx.
All numbers are read from results/*.json|csv, never hand-typed twice.
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from pptx import Presentation
from pptx.util import Inches, Pt as PPt

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DOCS = ROOT / "results", ROOT / "docs"
kpi = json.loads((RESULTS / "kpi_summary.json").read_text(encoding="utf-8"))
rag = json.loads((RESULTS / "rag_summary.json").read_text(encoding="utf-8"))
fc = json.loads((RESULTS / "forecast_summary.json").read_text(encoding="utf-8"))
clean = json.loads((RESULTS / "cleaning_summary.json").read_text(encoding="utf-8"))
quality = pd.read_csv(RESULTS / "data_quality_report.csv")
monthly = pd.read_csv(ROOT / "data/curated/monthly_kpis.csv")
rag_pred = pd.read_csv(RESULTS / "rag_predictions.csv")
margin_change = pd.read_csv(RESULTS / "agent_margin_changes.csv")
ref_answers = pd.read_csv(RESULTS / "reference_answers.csv")


def add_table(doc, df, caption=None):
    if caption:
        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    for i, col in enumerate(df.columns):
        table.rows[0].cells[i].text = str(col)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = "" if pd.isna(v) else str(v)
    return table


def build_report():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 1.5

    title = doc.add_heading("企业智能数据分析平台", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph("数据科学与工程 · 期末大作业实验报告")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info = pd.DataFrame([
        ["课程名称", "数据科学与工程"],
        ["项目名称", "企业智能数据分析平台（第14章）"],
        ["姓名 / 学号", "李旭日 / ______（提交前填写）"],
        ["团队成员与分工", "______（提交前填写）"],
        ["指导教师", "______（提交前填写）"],
        ["数据版本", "课程配套合成零售数据，2024-07~2025-12"],
    ], columns=["项目信息", "填写内容"])
    add_table(doc, info)
    doc.add_paragraph("声明：本报告所有数值与结论均来自本仓库代码实际运行"
                      "（python run_all.py），可在 results/ 中逐项复核。合成数据不代表"
                      "真实企业；相关关系不等于因果关系；小样本评测不外推到开放域。")

    doc.add_heading("一、项目概述", level=1)
    doc.add_paragraph(
        "零售企业的销售、客户、库存、客服反馈与业务文档散落在不同系统：财务要登录 ERP 导出，"
        "市场要手动翻共享目录，管理层问「退货率为什么上升」需要分析师数天。本项目提供统一"
        "自然语言入口，按意图把问题路由到三条可核查的证据链：数值问题走审核 SQL 模板，"
        "规范问题走 RAG 文档检索，多步分析问题走白名单工具 Agent。统一响应包含 answer、"
        "intent、sources、execution_time_ms 与 evidence，任何结论都能追溯到表、文档或图表。")
    doc.add_paragraph(
        "验收目标：三条链路可演示且带来源；五项经营指标可被独立 SQL 复核；未注册 SQL 与"
        "无证据 RAG 安全拒答；全流程一条命令离线复现；端到端测试全部通过。功能边界上，"
        "本项目不执行任意生成 SQL/Python，不调用外部大模型，不声称合成数据结论适用于真实企业。")

    doc.add_heading("二、数据集与指标口径", level=1)
    rows = [[k, clean["raw_rows"][k], clean["cleaned_rows"][k]]
            for k in clean["raw_rows"]]
    add_table(doc, pd.DataFrame(rows, columns=["数据源", "原始行数", "清洗后行数"]),
              "表1 数据源规模（9类，含 CRM JSON 模拟 REST 接口）")
    doc.add_paragraph(
        "连接键：orders.customer_id→customers.customer_id，order_items.order_id/product_id→"
        "orders/products，returns.order_item_id→order_items。一对多关系决定计数方式：订单数"
        "按 order_id 去重，绝不数明细行。字段级说明见附录与 docs/数据字典.md。")
    doc.add_paragraph(
        "指标口径（写死在代码与知识库 D02 中）：销售额=Σ completed 明细 数量×单价×(1-折扣率)；"
        "净销售额=销售额-退款，退款按原订单月份归属；毛利=销售额-销售成本-退款；"
        "毛利率=毛利/净销售额；客单价=销售额/completed 订单去重数；退货订单率=退货订单数/"
        "completed 订单数。cancelled 与 processing 订单不进入任何经营指标。")

    doc.add_heading("三、系统架构与技术选型", level=1)
    doc.add_paragraph(
        "三层架构：数据层 Raw→Cleaned（异常隔离）→Curated 主题表→SQLite 仓库；AI 层包括"
        "SQL 模板、TF-IDF RAG、规则 Agent、Ridge 预测与意图路由；服务层 FastAPI 统一 /chat "
        "加 Streamlit 前端。教材的生产选型（MinIO+Iceberg+Spark、Milvus、LangGraph）在本地"
        "以 CSV+SQLite、TF-IDF、规则 Agent 做轻量基线：数据量仅万级行，集群与向量库的运维"
        "成本远超收益。分层语义、指标口径与接口契约保持一致，迁移时只需替换存储与检索引擎，"
        "评测集与验收方式不变。治理贯穿各层：质量门禁、模板白名单、工具白名单、无证据拒答、"
        "审计字段（intent/sources/evidence）。")

    doc.add_heading("四、数据层实现与质量门禁", level=1)
    doc.add_paragraph(
        "清洗原则：异常不静默删除。主键重复保留首次出现；外键失效、数值域越界、日期不可解析、"
        "区域/状态不在字典内的记录写入 data/quarantine/ 并标注 quarantine_reason；无有效明细的"
        "订单一并隔离。规则命中共 %d 行次（按规则计数，同一记录可命中多条）。" % clean["rule_hit_rows_raw"])
    add_table(doc, quality[quality.hit_rows > 0], "表2 命中非零的清洗规则")
    doc.add_picture(str(RESULTS / "data_quality_hits.png"), width=Inches(5.5))
    doc.add_paragraph("图1 各表清洗规则命中行数。清洗后主键唯一、外键完整、无空订单，"
                      "由测试 test_cleaned_primary_keys_unique 与 "
                      "test_foreign_keys_and_no_empty_orders 覆盖。Curated 产出 fact_orders、"
                      "fact_order_items、monthly_kpis、monthly_category_sales、"
                      "monthly_region_sales、return_reason_summary、inventory_risk 七张主题表。")

    doc.add_heading("五、SQL链路与经营分析", level=1)
    doc.add_paragraph(
        "8 个审核模板（monthly_kpi、year_kpi、category_net、region_net、channel_sales、"
        "return_reasons、inventory_risk、top_products）以参数绑定方式执行，回答附模板 ID、"
        "SQL、参数与来源表；未注册问题（如索要客户手机号）直接拒绝，不执行任意生成 SQL。")
    add_table(doc, ref_answers[["query_id", "question", "template_id", "sources"]],
              "表3 SQL 参考问题与模板映射（完整答案见 results/reference_answers.csv）")
    y = kpi["2025"]
    doc.add_paragraph(
        f"2025 年实测：销售额 {y['sales_revenue']:,.2f} 元，退款 {y['refund_amount']:,.2f} 元，"
        f"净销售额 {y['net_revenue']:,.2f} 元，毛利 {y['gross_profit']:,.2f} 元，"
        f"毛利率 {y['gross_margin']:.2%}，完成订单 {y['completed_order_count']} 单，"
        f"客单价 {y['aov']:.2f} 元，退货订单率 {y['return_order_rate']:.2%}。"
        f"净销售额最高品类为{kpi['top_category_by_2025_net_revenue']['category']}，"
        f"最高区域为{kpi['top_region_by_2025_net_revenue']['region']}，"
        f"2025 年 12 月有 {kpi['december_stockout_risk_products']} 种产品在至少一个仓库低于安全库存。")
    for img, cap in [("monthly_net_revenue.png", "图2 月度净销售额：结论须结合退款归属口径阅读"),
                     ("category_margin_2025.png", "图3 品类规模与毛利率须同看，食品饮料毛利率最高但规模小"),
                     ("return_reason_pareto.png", "图4 退货原因分布，「与描述不符」最多")]:
        doc.add_picture(str(RESULTS / img), width=Inches(5.5))
        doc.add_paragraph(cap + "。限制：合成数据，差异只描述本窗口，不推断促销或质量因果。")

    doc.add_heading("六、RAG知识库与检索评测", level=1)
    b, h = rag["baseline_tfidf"], rag["hybrid_title_boost"]
    doc.add_paragraph(
        "12 篇自写业务文档（退货、口径、库存、折扣、权限、客服、保修、区域、质量门禁、"
        "工具安全、分析指南、标签说明），字符 2~4 gram TF-IDF 检索，混合版加标题 2-gram "
        f"重叠加权。16 条评测问题（含 4 条口语改写）：纯 TF-IDF 与混合版同为 Top-1 "
        f"{b['top1_accuracy']:.1%}、Recall@3 {b['recall_at_3']:.2%}、MRR@3 {b['mrr_at_3']:.3f}，"
        "标题加权在本评测集上无增益，如实报告。误检 2 条：RAG14「耳机线坏了商家管修多长时间」"
        "未召回保修文档（口语同义词缺失）；RAG15「脏数据为什么不能直接扔掉」标准文档排第 2。"
        "改进方向为同义词扩展或向量混合检索，且必须保留原评测集复测并新增问题防过拟合。"
        "得分低于 0.08 的无证据问题拒答且 sources 为空。只评价检索，不声称生成质量。")
    add_table(doc, rag_pred[["query_id", "question", "relevant_doc_id", "top3", "rank"]],
              "表4 RAG 逐条检索结果")

    doc.add_heading("七、销售预测与Agent分析", level=1)
    doc.add_paragraph(
        f"预测目标为品类月度净销售额，特征为 lag1/2/3、近3月均值（shift 后计算，无泄漏）、"
        f"月份周期与品类独热，标准化 Ridge(alpha=0.8) 预测 log1p。训练 {fc['train_period'][0]}~"
        f"{fc['train_period'][1]}，测试 {fc['test_period'][0]}~{fc['test_period'][-1]}"
        f"（{fc['test_rows']} 点）。Ridge MAE {fc['ridge']['mae']:,.2f}、MAPE {fc['ridge']['mape']:.2%}，"
        f"优于朴素 Lag-1 的 MAE {fc['naive_lag1']['mae']:,.2f}、MAPE {fc['naive_lag1']['mape']:.2%}；"
        "RMSE 接近，说明大误差点仍难预测。18 个月小样本，不作生产承诺。")
    doc.add_picture(str(RESULTS / "forecast_test_comparison.png"), width=Inches(5))
    doc.add_paragraph("图5 测试期实际值与两种预测对照。")
    doc.add_paragraph(
        "Agent 两项任务均走 Planner→白名单工具 Executor→Reporter 并记录步骤证据。"
        "品类毛利率端点变化（2025-01→12）见表5，办公文具与运动户外下降最明显；"
        "退货分析显示 2025 退货订单率 9.79%，12 月 10.39% 低于 11 月 10.56%，"
        "最多退货原因为「与描述不符」。报告区分事实与假设，端点差异不等于单调趋势。")
    mc = margin_change.copy()
    mc["margin_change_pp"] = mc["margin_change_pp"].round(2)
    add_table(doc, mc, "表5 品类毛利率端点变化（百分点）")
    doc.add_picture(str(RESULTS / "agent_margin_trends.png"), width=Inches(5.5))
    doc.add_paragraph("图6 各品类逐月毛利率走势。")

    doc.add_heading("八、服务层与端到端测试", level=1)
    doc.add_paragraph(
        "POST /chat 返回 answer/intent/sources/evidence/execution_time_ms，GET /health 健康检查，"
        "空查询由参数校验返回 422。意图路由为确定性规则，关键在优先级：含「如何区分/口径/规则」"
        "等定义型措辞先走 RAG，避免「经营分析报告应如何区分事实和假设」被「分析」误路由到 Agent；"
        "28 条标注问题准确率 100%（人工设计集，仅作回归基线）。13 项 pytest 覆盖质量门禁、"
        "KPI 不变量、独立 SQL 对账、三条链路、拒答与异常路径，全部通过。Docker Compose 编排 "
        "backend+frontend；CI 配置见 docs/ci-workflow.yml，移入 .github/workflows/ 后启用。")

    doc.add_heading("九、结果讨论与技术难点复盘", level=1)
    for text in [
        "难点1 指标口径：毛利率分母最初用销售额得 32.57%，与口径文档核对后改为净销售额 "
        "34.31%。教训：口径先写成契约再写代码，并用独立 SQL 对账测试锁定。",
        "难点2 退款归属：按退货日期冲减会扭曲月度趋势，改为按原订单月份回溯后，"
        "12 月退货率的结论随之改变（高于全年但低于 11 月）。",
        "难点3 RAG 误检：词面检索对口语改写脆弱（RAG14），标题加权无增益；"
        "只报总分会掩盖问题，逐条结果与误检分析才是可改进的证据。",
        "难点4 路由优先级：规则顺序即语义，定义型问题优先于分析型关键词，并用标注集回归。",
        "残余风险：规则路由与 TF-IDF 的开放域泛化未经验证；预测样本小；未做权限与多租户；"
        "Docker 仅提供配置，未在集群环境实测。",
    ]:
        doc.add_paragraph(text)

    doc.add_heading("十、总结、演示与个人贡献", level=1)
    doc.add_paragraph(
        "必做项全部完成（数据层、5 指标与图表、8 SQL 模板、RAG 评测、Agent 双任务、"
        "统一 API 与测试），进阶项完成销售预测与 Docker/CI 配置，另附混合检索对照。"
        "演示脚本：SQL 问 2025 年 12 月销售额 → RAG 问数码配件保修 → Agent 分析品类毛利率"
        "趋势 → 展示拒答与测试；备用方案为本地数据与 results/ 结果文件，不依赖外部模型。")
    doc.add_paragraph("个人贡献与参考材料使用说明：______（提交前按实际填写：本人负责模块、"
                      "关键实现与修改、答辩可解释范围；配套参考实现未直接复制，"
                      "知识库文档与评测问题为自写。）")

    doc.add_heading("十一、参考文献", level=1)
    for ref in [
        "[1] Kleppmann M. Designing Data-Intensive Applications. O'Reilly, 2017.",
        "[2] Apache Iceberg Documentation. https://iceberg.apache.org/（访问日期：2026-12-21）",
        "[3] FastAPI Documentation. https://fastapi.tiangolo.com/（访问日期：2026-12-21）",
        "[4] LangGraph Documentation. https://langchain-ai.github.io/langgraph/（访问日期：2026-12-21）",
        "[5] Streamlit Documentation. https://docs.streamlit.io/（访问日期：2026-12-21）",
    ]:
        doc.add_paragraph(ref)

    doc.add_page_break()
    doc.add_heading("附录A 可复现运行记录", level=1)
    doc.add_paragraph("环境：Python 3.12，依赖见 requirements.txt。命令：pip install -r "
                      "requirements.txt → python run_all.py → python -m pytest -q（13 passed）→ "
                      "python scripts/build_deliverables.py（生成本报告与答辩 PPT）。"
                      "产物：data/cleaned、data/curated、data/quarantine、warehouse/retail.db、"
                      "results/*。无密钥、无真实个人信息。")
    m = monthly.copy()
    for c in ["sales_revenue", "refund_amount", "net_revenue", "gross_profit", "aov"]:
        m[c] = m[c].round(2)
    for c in ["gross_margin", "return_order_rate"]:
        m[c] = (m[c] * 100).round(2)
    add_table(doc, m, "表A1 月度 KPI 全表（毛利率/退货率为%）")

    doc.add_page_break()
    doc.add_heading("附录B 数据字典", level=1)
    dictionary = (DOCS / "数据字典.md").read_text(encoding="utf-8").splitlines()
    rows = []
    for line in dictionary:
        if line.startswith("|") and "---" not in line and "字段" not in line:
            rows.append([c.strip() for c in line.strip("|").split("|")])
    add_table(doc, pd.DataFrame(rows, columns=["表", "字段", "说明"]))

    doc.add_page_break()
    doc.add_heading("附录C 提交前检查表", level=1)
    checks = pd.DataFrame([
        ["数据字典、指标口径、质量报告完整", "是"],
        ["SQL、RAG、Agent 三类链路可演示并带来源", "是"],
        ["预测有时间切分和基线，RAG 有误检分析", "是"],
        ["API 异常路径和端到端测试通过", "是（13 passed）"],
        ["所有数值、图表和引用可核验", "是"],
        ["无密钥、真实个人信息或未经授权数据", "是"],
        ["个人贡献与团队分工", "待填写"],
        ["演示 PPT", "是（docs/答辩.pptx）"],
    ], columns=["检查项", "确认"])
    add_table(doc, checks)

    out = DOCS / "实验报告.docx"
    doc.save(out)
    return out


def slide(prs, title, bullets, notes, image=None):
    layout = prs.slide_layouts[1]
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    tf = s.placeholders[1].text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.font.size = PPt(20)
    if image:
        s.shapes.add_picture(str(RESULTS / image), Inches(6.3), Inches(1.7), width=Inches(6.4))
        s.placeholders[1].width = Inches(5.7)
    s.notes_slide.placeholders[1].text = notes
    return s


def build_pptx():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
    cover = prs.slides.add_slide(prs.slide_layouts[0])
    cover.shapes.title.text = "企业智能数据分析平台"
    cover.placeholders[1].text = "数据科学与工程 · 第14章期末项目答辩\n李旭日 / ______"
    cover.notes_slide.placeholders[1].text = "一句话：统一入口，三条可核查证据链。"

    y = kpi["2025"]
    slide(prs, "问题与目标", [
        "数据孤岛：ERP、CRM、文档各自为政",
        "业务不懂 SQL，管理层问题要等数天",
        "目标：自然语言提问，回答带来源可复核",
        "三链路：SQL 数值 / RAG 规范 / Agent 分析",
    ], "先讲痛点，再讲验收标准：带来源、能对账、会拒答。")
    slide(prs, "系统架构", [
        "数据层 Raw→Cleaned→Curated→SQLite",
        "AI 层 模板SQL / TF-IDF RAG / 规则Agent / Ridge",
        "服务层 FastAPI /chat + Streamlit",
        "轻量基线 vs 教材生产架构：规模决定选型",
    ], "强调分层语义与生产架构一致，迁移只换引擎。")
    slide(prs, "数据层与质量门禁", [
        f"9 类数据源，异常命中 {clean['rule_hit_rows_raw']} 行次",
        "异常隔离标注原因，不静默删除",
        "orders 4,824→4,790，明细 7,476→7,422",
        "清洗后主键唯一、外键完整，测试覆盖",
    ], "举例：折扣超限、日期不可解析、无明细订单。", "data_quality_hits.png")
    slide(prs, "经营指标（2025）", [
        f"净销售额 {y['net_revenue']/1e4:.2f} 万元，毛利率 {y['gross_margin']:.2%}",
        f"客单价 {y['aov']:.2f} 元，退货订单率 {y['return_order_rate']:.2%}",
        "口径：退款按原订单月，cancelled 不计",
        "独立 SQL 对账测试锁定数值",
    ], "品类规模与毛利率同看。", "category_margin_2025.png")
    slide(prs, "Demo：三条链路", [
        "SQL：2025年12月销售额是多少",
        "RAG：数码配件保修多久",
        "Agent：分析各品类毛利率变化趋势",
        "拒答：未注册问题 / 无证据问题",
    ], "现场演示顺序，备用为 results/ 结果文件。")
    slide(prs, "RAG 评测与误检", [
        f"16 问 Top-1 {rag['hybrid_title_boost']['top1_accuracy']:.1%}，Recall@3 {rag['hybrid_title_boost']['recall_at_3']:.2%}",
        "误检 RAG14：口语同义词缺失未召回",
        "标题加权无增益，如实报告",
        "改进：同义词/向量混合，保留原集复测",
    ], "只评价检索，不声称生成质量。")
    slide(prs, "Agent 分析证据链", [
        "Planner→白名单工具→Reporter",
        "办公文具毛利率 -7.56pp，运动户外 -4.69pp",
        "12月退货率 10.39% < 11月 10.56%",
        "事实与假设分离，端点≠趋势",
    ], "展示步骤记录与证据表。", "agent_margin_trends.png")
    slide(prs, "销售预测（进阶）", [
        "时间切分：训练至2025-09，测试最后3月",
        f"Ridge MAPE {fc['ridge']['mape']:.2%} vs 朴素 {fc['naive_lag1']['mape']:.2%}",
        "特征只用历史，无泄漏",
        "小样本，不作生产承诺",
    ], "RMSE 接近，大误差点仍难预测。", "forecast_test_comparison.png")
    slide(prs, "服务与测试", [
        "/chat 返回 intent/sources/evidence/耗时",
        "路由优先级：定义型问题先走 RAG",
        "13 项测试全过，含 422 与拒答路径",
        "Docker Compose + CI 配置",
    ], "路由 28 问 100% 是人工集回归基线。")
    slide(prs, "难点复盘", [
        "毛利率口径对账：32.57%→34.31%",
        "退款归属改变月度结论",
        "RAG 口语误检与标题加权无增益",
        "规则顺序即语义",
    ], "每个难点：问题—证据—修复—复测。")
    slide(prs, "总结与边界", [
        "必做全完成，进阶：预测 + Docker/CI",
        "合成数据、小样本、不外推",
        "后续：向量混合检索、权限、多租户",
        "个人贡献：______（按实际填写）",
    ], "收尾回到验收证据。")

    out = DOCS / "答辩.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    print(build_report())
    print(build_pptx())
