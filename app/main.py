# -*- coding: utf-8 -*-
"""HepatoResearch-AI Web 界面（Streamlit）。

启动：
    streamlit run app/main.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import settings  # noqa: E402
from tools import kb_tools  # noqa: F401,E402  注册工具

st.set_page_config(page_title="HepatoResearch-AI", page_icon="🧬", layout="wide")

CSS = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px; }
.hr-header {
    background: #064A9B; color: #fff; padding: 14px 22px; border-radius: 4px;
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;
}
.hr-header .title { font-size: 22px; font-weight: 700; letter-spacing: .5px; }
.hr-header .sub { font-size: 13px; opacity: .85; }
.hr-card {
    background: #F2F4F7; border: 1px solid #DCEBFA; border-left: 4px solid #1268C4;
    border-radius: 4px; padding: 14px 18px; margin-bottom: 12px;
}
.hr-card h4 { margin: 0 0 6px 0; color: #064A9B; font-size: 15px; }
.hr-card p { margin: 0; color: #252525; font-size: 13.5px; line-height: 1.7; }
.hr-foot {
    background: #064A9B; color: #fff; padding: 10px 18px; border-radius: 4px;
    font-size: 13px; margin-top: 18px;
}
.hr-key { color: #C82026; font-weight: 700; }
.hr-tag {
    display: inline-block; background: #DCEBFA; color: #064A9B; padding: 2px 8px;
    border-radius: 3px; font-size: 12px; margin-right: 6px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def header(section: str, title: str) -> None:
    st.markdown(
        f'<div class="hr-header"><div class="title">{section}　{title}</div>'
        f'<div class="sub">肝肿瘤精准手术导航 · 科研知识增强与智能分析</div></div>',
        unsafe_allow_html=True,
    )


def footer(text: str) -> None:
    st.markdown(f'<div class="hr-foot">{text}</div>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="hr-card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载知识库索引…")
def load_services():
    from rag.embedding import OllamaEmbedder
    from rag.qa import QAService
    from rag.retriever import HybridRetriever

    retriever = HybridRetriever(settings.index_dir, embedder=OllamaEmbedder(model=settings.embed_model))
    qa = QAService(retriever=retriever)
    return retriever, qa


@st.cache_data
def load_build_info() -> dict:
    p = settings.index_dir / "build_info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data
def load_corpus_stats() -> dict:
    p = ROOT / "data" / "processed" / "corpus_stats.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data
def load_docs() -> list[dict]:
    chunks_file = settings.index_dir / "chunks.jsonl"
    if not chunks_file.exists():
        return []
    seen: dict[str, dict] = {}
    for line in chunks_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        seen.setdefault(c["doc_id"], {"doc_id": c["doc_id"], "title": c["title"], "year": c.get("year", "")})
    return sorted(seen.values(), key=lambda d: d["doc_id"])


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.markdown("### HepatoResearch-AI")
    st.caption("浙江树人学院《人工智能及其应用》研究生课程期末大作业")
    page = st.radio(
        "功能导航",
        ["首页", "科研问答", "文献对比", "智能体任务", "评测可视化"],
        label_visibility="collapsed",
    )
    st.divider()
    info = load_build_info()
    if info:
        st.metric("知识库文献", info.get("num_docs", 0))
        st.metric("文本块", info.get("num_chunks", 0))
        st.caption(f"Embedding：{info.get('embed_model')}（{info.get('dim')} 维）")
    st.caption(f"模型后端：`{settings.llm_backend}`")
    st.caption(f"生成模型：`{settings.local_llm_model if settings.llm_backend == 'local' else settings.cloud_llm_model}`")

# ---------------- 首页 ----------------
if page == "首页":
    header("0", "系统总览")
    card(
        "面向问题",
        "肝肿瘤精准手术导航研究需要同时掌握分割、配准、多模态融合、三维重建与混合现实导航。"
        "科研人员的困难不是找不到论文，而是<span class='hr-key'>结论难以回溯到原文页码</span>、"
        "跨论文的数据集与指标口径不一致、通用大模型的回答没有出处。",
    )
    info = load_build_info()
    stats = load_corpus_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("知识库文献", f"{info.get('num_docs', 0)} 篇")
    c2.metric("文本块", f"{info.get('num_chunks', 0)} 个")
    c3.metric("解析字符", f"{stats.get('total_chars', 0):,}")
    c4.metric("平均块长", f"{stats.get('avg_chunk_chars', 0)} 字")

    st.markdown("#### 四个核心模块")
    m1, m2 = st.columns(2)
    with m1:
        card("模块一　可溯源 RAG 问答", "PDF 解析 → 分块 → 向量化 → 混合检索 → 带编号引用的回答。资料不足时明确拒答，不编造。")
        card("模块二　文献智能阅读与对比", "抽取研究问题、方法、数据集、指标、结论，生成结构化对比表，并标注哪些结果不可直接比较。")
    with m2:
        card("模块三　科研智能体", "任务拆解 → 调用检索/抽取/对比/计算工具 → 汇总为分析报告，全程可回放工具轨迹。")
        card("模块四　评测可视化", "展示真实评测集上的指标结果、对照实验与失败案例。")

    st.markdown("#### 技术要点")
    st.markdown(
        "<span class='hr-tag'>RAG 检索增强</span><span class='hr-tag'>提示工程</span>"
        "<span class='hr-tag'>智能体与工具调用</span><span class='hr-tag'>数值级归因校验</span>"
        "<span class='hr-tag'>三层拒答</span>",
        unsafe_allow_html=True,
    )
    footer("所有统计来自知识库构建脚本的真实输出；系统不虚构文献、数值与运行结果。")

# ---------------- 科研问答 ----------------
elif page == "科研问答":
    header("1", "科研问答")
    retriever, qa = load_services()

    with st.expander("检索与生成参数", expanded=False):
        col1, col2, col3 = st.columns(3)
        top_k = col1.slider("引用片段数 top_k", 3, 8, settings.top_k)
        threshold = col2.slider("拒答阈值（稠密相似度）", 0.30, 0.70, settings.dense_threshold, 0.01)
        version = col3.selectbox("提示词版本", ["P2 约束版（系统默认）", "P1 基础版（对照）"])
        use_retrieval = st.checkbox("启用知识库检索（取消勾选即为无 RAG 基线）", value=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.text_input("请输入科研问题", placeholder="例如：肝肿瘤 CT 分割中常用的评价指标有哪些？")
    c1, c2 = st.columns([1, 5])
    ask = c1.button("提交提问", type="primary")
    if c2.button("清空对话"):
        st.session_state.chat_history = []
        st.rerun()

    if ask and question.strip():
        qa.threshold = threshold
        with st.spinner("检索并生成中……"):
            result = qa.answer(
                question,
                top_k=top_k,
                prompt_version="P1" if version.startswith("P1") else "P2",
                use_retrieval=use_retrieval,
                history=st.session_state.chat_history,
            )
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": result.answer})
        st.session_state.last_result = result

    result = st.session_state.get("last_result")
    if result:
        if result.refused:
            st.warning(f"已拒答：{result.refusal_reason or '模型判定资料不足'}")
        elif result.unsupported:
            st.error("回答未包含任何有效引用编号，已标记为未溯源。")
        else:
            st.success(f"已回答，引用 {len(result.citations)} 处")

        st.markdown("##### 回答")
        st.markdown(result.answer)

        m1, m2, m3 = st.columns(3)
        m1.metric("耗时", f"{result.latency_s} s")
        m2.metric("输入 tokens", result.prompt_tokens)
        m3.metric("输出 tokens", result.completion_tokens)

        if result.citations:
            st.markdown("##### 引用原文")
            for c in result.citations:
                chunk = next((x for x in result.retrieved if x["chunk_id"] == c["chunk_id"]), None)
                with st.expander(f"[{c['index']}] {c['doc_id']}　第 {c['page']} 页　{c['section']}"):
                    st.caption(c["title"])
                    if chunk:
                        st.write(chunk["text"][:900])

        if result.retrieved:
            st.markdown("##### 检索轨迹")
            st.dataframe(
                [
                    {
                        "chunk_id": h["chunk_id"],
                        "文献": h["doc_id"],
                        "页": h["page_start"],
                        "章节": h["section"],
                        "稠密得分": h["dense_score"],
                        "RRF": h["rrf_score"],
                    }
                    for h in result.retrieved
                ],
                width="stretch",
                hide_index=True,
            )
    footer("回答只依据检索到的原文片段；无依据时回答“资料不足，无法回答”。")

# ---------------- 文献对比 ----------------
elif page == "文献对比":
    header("2", "文献智能阅读与对比")
    docs = load_docs()
    if not docs:
        st.error("未找到索引，请先运行 scripts/build_index.py")
    else:
        options = {f"{d['doc_id']}　{d['title'][:70]}": d["doc_id"] for d in docs}
        picked = st.multiselect("选择 2–3 篇文献", list(options.keys()), max_selections=3)
        if st.button("抽取并对比", type="primary", disabled=len(picked) < 2):
            doc_ids = [options[p] for p in picked]
            with st.spinner("正在抽取结构化字段……"):
                from rag.compare import PaperProfile, build_comparison_table, extract_profile, summarize_comparison
                from core.llm_client import get_llm

                llm = get_llm()
                retriever, _ = load_services()
                profiles = [extract_profile(llm, retriever.chunks, d) for d in doc_ids]
            st.session_state.compare = {
                "rows": build_comparison_table(profiles),
                "summary": summarize_comparison(llm, profiles),
                "verification": {p.doc_id: p.verification for p in profiles},
            }

        data = st.session_state.get("compare")
        if data:
            st.markdown("##### 结构化对比表")
            st.dataframe(data["rows"], width="stretch", hide_index=True)

            st.markdown("##### 差异说明")
            st.write(data["summary"]["summary"])

            st.markdown("##### 归因校验")
            for doc_id, v in data["verification"].items():
                with st.expander(f"{doc_id}　未通过校验的条目"):
                    if v["unverified_results"] or v["unverified_datasets"] or v["unverified_metrics"]:
                        st.error("以下内容在原文中未找到，已从正式字段剔除：")
                        st.json(
                            {
                                "结果数值": v["unverified_results"],
                                "数据集": v["unverified_datasets"],
                                "指标": v["unverified_metrics"],
                            }
                        )
                    else:
                        st.success("全部条目均可在原文中找到")
    footer("对比表由结构化字段确定性拼装；数值必须通过原文归因校验才进入正式字段。")

# ---------------- 智能体 ----------------
elif page == "智能体任务":
    header("3", "科研智能体")
    task = st.text_area(
        "任务描述",
        value="2412.20418 这篇论文用了哪些数据集和评价指标？",
        height=90,
    )
    max_steps = st.slider("最大步数", 3, 10, 6)
    if st.button("执行任务", type="primary"):
        from agents.planner import ResearchAgent

        with st.spinner("智能体执行中……"):
            res = ResearchAgent(max_steps=max_steps).run(task)
        st.session_state.agent = res

    res = st.session_state.get("agent")
    if res:
        c1, c2, c3 = st.columns(3)
        c1.metric("结束原因", res.stop_reason)
        c2.metric("LLM 调用", res.llm_calls)
        c3.metric("总耗时", f"{res.total_latency_s:.1f} s")

        st.markdown("##### 工具调用轨迹")
        if res.steps:
            st.dataframe(
                [
                    {
                        "步": s.step,
                        "工具": s.tool,
                        "参数": json.dumps(s.args, ensure_ascii=False),
                        "成功": s.ok,
                        "耗时(s)": s.elapsed_s,
                        "思考": s.thought[:60],
                    }
                    for s in res.steps
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("本次未调用工具")

        st.markdown("##### 最终回答")
        st.write(res.answer)
    footer("智能体一次只调用一个工具，最多 6 步；重复调用会被拦截并转入汇总。")

# ---------------- 评测可视化 ----------------
else:
    header("4", "评测可视化")
    summary_path = ROOT / "evaluation" / "results" / "eval_summary.json"
    if not summary_path.exists():
        st.info(
            "评测尚未运行。阶段六将在此展示：\n\n"
            "- 32 条自建评测样本的分类统计\n"
            "- A（无 RAG）/ B（RAG+基础提示）/ C（完整系统）三组对照\n"
            "- Recall@K、Answer Accuracy、Faithfulness、拒答准确率、响应时间、Token 成本\n"
            "- 失败案例与归因"
        )
        st.caption("本页不展示任何预置或模拟数据，只呈现真实评测脚本的输出。")
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        st.markdown("##### 指标汇总")
        st.dataframe(summary.get("table", []), width="stretch", hide_index=True)
    footer("评测数据由 evaluation/run_eval.py 生成，可用同一评测集复算。")
