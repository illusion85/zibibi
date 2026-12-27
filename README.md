# HepatoResearch-AI

面向肝肿瘤精准手术导航研究的科研知识增强与智能分析系统。

> 本项目为浙江树人学院《人工智能及其应用》研究生课程期末大作业。

## 项目简介

肝肿瘤精准手术导航研究涉及肝脏/肿瘤分割、医学图像配准、多模态影像融合、三维重建与混合现实导航等方向。研究者需要定位论文结论的原文证据、比较不同论文的实验设置，并避免无来源的模型回答。

本项目以可溯源为目标，提供基于论文语料的问答、结构化论文比较、科研任务工具调用和评测结果展示。系统的回答会显示检索到的文献编号、页码和片段；引用编号校验不等同于对每条陈述进行完整的语义事实验证。

## 发布包与复现状态

**克隆仓库后不能直接使用完整 RAG 功能。**当前项目目录不包含原始论文 PDF 和 FAISS 索引；`data/processed/chunks.jsonl` 为空，当前 `corpus_stats.json` 也记录了 PDF 缺失导致的解析失败。因此问答、论文比较和智能体的完整知识库流程需要先准备语料并构建索引。

README 和评测文档中的评测数字、截图及图表是既有运行记录，不表示新环境已成功复现。重新评测需要具备对应版本的文献语料、索引、Ollama 模型及运行环境。不要将历史结果解释为本次克隆后的实测结果，也不要为追求一致而修改历史指标。

## 系统架构

```text
Streamlit 界面
  ├─ 科研问答 ── 文献编号路由 / 混合检索 / 拒答 / 引用编号校验
  ├─ 文献对比 ── 结构化字段抽取 / 原文字符串归因校验 / 对比总结
  ├─ 科研智能体 ── JSON 动作协议 / 工具注册 / 逐步观察与汇总
  └─ 评测可视化 ── A/B/C 结果和失败案例
                 │
核心服务：QA、论文比较、Agent、评测
                 │
数据流水线：arXiv 元数据与 PDF → PyMuPDF 解析/分块
           → Ollama bge-m3 向量化 → FAISS + BM25 / RRF
                 │
运行后端：Ollama 本地生成（默认）或 OpenAI 兼容云端生成
```

### 核心功能

- **可溯源 RAG 问答：**FAISS 稠密召回与 BM25 稀疏召回，使用 RRF 融合；支持文献编号路由、相似度阈值拒答和引用编号检查。
- **论文结构化比较：**抽取研究问题、方法、数据集、指标和结果，并将结果数值、数据集和指标与输入原文做字符串归因检查。
- **科研智能体：**以 JSON 动作协议调用知识库检索、论文详情、字段抽取、论文对比和数值计算工具。
- **评测：**提供评测集校验、A/B/C 对照评测和图表生成脚本。

### 技术栈

Python、Streamlit、PyMuPDF、Ollama、bge-m3、FAISS、jieba、rank-bm25、NumPy、Matplotlib。

## 项目目录

```text
HepatoResearch-AI/
├─ app/                  # Streamlit 五页面界面
├─ core/                 # 配置、LLM 客户端、提示词和 JSON 工具
├─ rag/                  # PDF 解析、分块、Embedding、检索、问答和论文比较
├─ agents/               # 科研智能体规划与执行
├─ tools/                # 工具实现与注册表
├─ scripts/              # 文献采集、分块和建索引脚本
├─ data/
│  ├─ manifest/          # 文献元数据清单（论文许可需逐篇确认）
│  ├─ raw_pdfs/          # 本地准备的 PDF；不应未经许可上传
│  ├─ processed/         # 本地生成的分块数据和统计；已加入忽略规则
│  └─ index/             # 本地生成的 FAISS 索引；已加入忽略规则
├─ evaluation/           # 评测集、脚本、历史运行结果和图表
├─ docs/                 # 设计文档、记录、架构图和界面截图
├─ requirements.txt
├─ .env.example
├─ .gitignore
└─ run_app.bat            # Windows 启动脚本
```

`data/raw_pdfs/`、`data/processed/` 和 `data/index/` 是本地构建时使用的目录，当前发布包不包含完整语料或索引。`evaluation/results/` 中的历史汇总文件和图表不应被 `.gitignore` 排除。

## 环境要求与安装

建议使用 **CPython 3.11 或更高版本**。项目没有声明完整的 Python/操作系统兼容矩阵；FAISS 等原生依赖的可用性可能受 Python 版本和平台影响。`requirements.txt` 固定了本项目记录的依赖版本，但这不代表所有环境均已验证。

### Conda

```bash
conda create -n hepato-research python=3.11
conda activate hepato-research
python -m pip install -r requirements.txt
```

### venv

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Ollama 与模型

默认配置使用本地 Ollama。请按 Ollama 官方说明安装并启动服务，然后准备文本生成模型和 Embedding 模型：

```bash
ollama pull qwen3.5:4b
ollama pull bge-m3
```

默认服务地址为 `http://127.0.0.1:11434`。即使将文本生成切换到云端，RAG 向量检索仍通过 Ollama 调用 `bge-m3`，所以完整 RAG 功能仍需要可访问的 Ollama Embedding 服务。

## 配置

复制模板后，在本机编辑 `.env`：

```powershell
copy .env.example .env
```

程序读取的环境变量：

| 变量 | 用途 | 默认值/示例 |
|---|---|---|
| `LLM_BACKEND` | 文本生成后端：`local` 或 `cloud` | `local` |
| `OLLAMA_HOST` | Ollama 服务地址 | `http://127.0.0.1:11434` |
| `LOCAL_LLM_MODEL` | 本地生成模型 | `qwen3.5:4b` |
| `CLOUD_BASE_URL` | OpenAI 兼容 API 根地址 | 示例为 DeepSeek 兼容地址 |
| `CLOUD_API_KEY` | 云端 API 密钥 | 空值；仅在本机 `.env` 中填写 |
| `CLOUD_LLM_MODEL` | 云端生成模型名称 | `deepseek-chat` |
| `EMBED_MODEL` | Ollama Embedding 模型 | `bge-m3` |
| `RETRIEVE_RECALL_K` | 检索候选数 | `20` |
| `RETRIEVE_TOP_K` | 返回片段数 | `5` |
| `DENSE_SCORE_THRESHOLD` | 问答拒答相似度阈值 | `0.55` |

切换到云端生成时，将 `LLM_BACKEND` 设为 `cloud`，填写服务商的 `CLOUD_BASE_URL`、`CLOUD_LLM_MODEL` 和 `CLOUD_API_KEY`。不要将含真实密钥的 `.env`、终端输出或截图提交到仓库。云端后端只替换文本生成接口，不会替换当前的 Ollama Embedding。

## 构建知识库

在确认论文来源和许可状态、并自行准备有权处理的 PDF 后，依次运行：

```bash
python scripts/collect_corpus.py --per-topic 6 --max-papers 32
python scripts/build_chunks.py
python scripts/build_index.py
```

第一条命令会访问 arXiv 并下载论文 PDF，后两条会生成分块文件和 FAISS 索引。本次整理**没有**运行这些下载、解析、向量化或索引构建命令。

`data/manifest/papers.json` 中的许可字段目前均为 `unknown`。请逐篇核实论文及 PDF 的许可和分发条件；不得将未知许可自行改写为开放许可，也不要上传未经确认有公开分发权限的 PDF。公开项目可保留经核实可公开的文献元数据，但摘要和其他元数据的使用也应遵守来源条款。

## 启动界面

```bash
streamlit run app/main.py
```

浏览器打开 `http://localhost:8501`。Windows 用户也可运行 `run_app.bat`；该脚本检查默认 Ollama 地址后启动 Streamlit。启动脚本不会替你下载模型或构建缺失的知识库索引。

## 评测

```bash
python evaluation/verify_eval_set.py
python evaluation/run_eval.py
python evaluation/make_figures.py
```

`evaluation/eval_set.jsonl` 随项目提供。证据校验需要 `data/processed/chunks.jsonl`；完整 A/B/C 评测需要可用的索引、模型服务和配置。评测脚本会写入或覆盖 `evaluation/results/` 下的运行结果；绘图脚本会重绘图表。运行前请备份或另行保存需要保留的历史结果。

## 历史评测记录

以下结果来自文档记录的 **2026-12-25** 历史运行，32 条样本；没有在本次发布整理中重跑：

| 指标 | A 无 RAG | B RAG + P1 | C 完整系统 |
|---|---:|---:|---:|
| Retrieval Recall@5 | — | 0.950 | 0.950 |
| 作答覆盖（字面，固定分母 20） | 0.213 | 0.571 | 0.363 |
| 拒答准确率（n=11） | 0.000 | 0.455 | 0.818 |
| 引用覆盖句占比 | 0.000 | 0.101 | 0.798 |
| 数值归因率 | — | 0.919 | 0.957 |
| 未溯源回答数（n=32） | 32 | 12 | 0 |
| p50 端到端耗时 / s | 5.71 | 5.66 | 2.17 |

字面覆盖指标会低估中文改写型回答。完整指标口径、人工复核、分类型结果和失败案例见 [evaluation/RESULTS.md](evaluation/RESULTS.md)。历史结果不代表克隆后的环境已完成复现。

## 数据与隐私说明

- 当前清单包含 31 条论文元数据，但许可字段尚待逐篇核实；元数据中记录的历史下载状态不代表本发布包包含 PDF。
- 当前发布目录没有完整原始 PDF 或 FAISS 索引；`data/processed/chunks.jsonl` 为空，当前 `corpus_stats.json` 记录 PDF 缺失。
- 项目说明和本次文件检查未发现患者影像、DICOM 或可识别患者记录。使用者仍应在公开前审核后来加入的数据、评测输出和截图。
- 原始论文 PDF、分块语料和索引由 `.gitignore` 排除；评测汇总、结果文件和图表保留为可审查的项目材料。

## 文档

- 系统设计与技术选型：[docs/system_design.md](docs/system_design.md)
- RAG 实测记录：[docs/rag_notes.md](docs/rag_notes.md)
- 报告与 PPT 格式规范：[docs/format_spec.md](docs/format_spec.md)
