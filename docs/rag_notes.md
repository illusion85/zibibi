# RAG 实测记录（阶段三）

本文件记录知识库构建与检索环节的真实运行结果与已修复问题，供实验报告“评测与结果分析”和答辩引用。
所有数字均来自本机实际运行，对应脚本见 `scripts/`。

## 1. 语料来源与规模

| 项 | 实测值 | 说明 |
|---|---|---|
| 文献来源 | arXiv 开放获取 | 通过官方 API 检索，元数据含 abs_url、pdf_url、license |
| 清单文献数 | 31 篇 | `data/manifest/papers.json` |
| PDF 下载成功 | 31 篇 | 全部以 `%PDF` 魔数校验通过 |
| 解析成功 | 31 篇 | 失败 0 篇 |
| chunk 总数 | 1898 | 平均 680.3 字符 |
| 总字符数 | 1,291,189 | 已剔除参考文献区之后的正文 |
| 检出参考文献区 | 29 篇 | 另 2 篇未检出，可能残留部分参考文献文本 |

主题检索式与命中量（`scripts/collect_corpus.py` 中 `TOPICS`）：

| 主题 | 检索式 | 收录 |
|---|---|---|
| liver_tumor_segmentation | `all:"liver tumor" AND all:segmentation AND all:CT` | 6 |
| liver_ct_registration | `all:liver AND all:registration AND all:CT` | 6 |
| multimodal_liver | `all:liver AND all:segmentation AND all:multimodal` | 5 |
| mixed_reality_navigation | `all:"mixed reality" AND all:"surgical navigation"` | 4 |
| liver_3d_reconstruction | `all:liver AND all:"3D reconstruction" AND all:CT` | 5 |
| ai_liver_diagnosis | `all:"liver tumor" AND all:"deep learning"` | 5 |

## 2. 索引构建

| 项 | 实测值 |
|---|---|
| Embedding 模型 | `bge-m3`（Ollama 本地） |
| 向量维度 | 1024 |
| 索引类型 | FAISS `IndexFlatIP`（向量已 L2 归一化，等价余弦） |
| 向量化耗时 | 101.0 s（1898 条，约 18.8 chunks/s） |
| 索引文件 | `data/index/faiss.index`、`vectors.npy`、`chunks.jsonl`、`build_info.json` |

## 3. 检索延迟

| 场景 | 耗时 |
|---|---|
| 首次查询（含 embedding 模型加载） | 1413–5854 ms |
| 预热后查询 | 34–69 ms |

## 4. 已发现并修复的三个真实问题

### 4.1 目录页导致正文提前截断

- 现象：`2205.13199`（29 页）仅提取 3675 字符、6 个 chunk。
- 原因：第 3 页为目录，目录条目 `References ... 28` 被识别为参考文献起点，解析在此终止。
- 修复：跳过目录内容（`TOC_RE` 匹配引导点或 `Contents`）；参考文献截断仅允许发生在页面进度 ≥ 40% 之后；章节标题正则补充罗马数字编号（`I.`、`II.A.`）。
- 结果：该文献恢复为 49,786 字符、95 个 chunk。

### 4.2 BM25 单词命中污染融合排序

- 现象：查询“肝脏CT图像配准的误差是怎么衡量的？”时，BM25 仅因命中 `CT` 就把一个 `dense_score=0.0000` 的无关段落推进前三。
- 原因：中文查询对英文语料的稀疏检索词汇不匹配，仅剩少量通用缩写可匹配，权重却被 RRF 放大。
- 修复：BM25 增加相对得分阈值（丢弃低于最高分 25% 的命中）；RRF 中加入稀疏权重；查询语言门控——仅当查询含 ≥2 个英文词（长度 ≥3）或以英文为主时启用稀疏通道。
- 结果：该查询首位变为真正做肝 CT 配准的论文 `2501.14483`（`dense=0.5991`）。
- 说明：这不是“调参凑结果”，而是跨语言稀疏检索失效的必然表现，参数仍将在开发集上统一调优。

### 4.3 同一文献相邻块重复占位

- 现象：Top-3 中出现同一文献的 2 个高度相似块。
- 修复：`per_doc_cap=2` 限制单篇文献最多占 2 个位置。

## 5. 关键发现：检索相似 ≠ 能够回答

查询“LiTS 2017 挑战赛冠军团队获得了多少奖金？”属于知识库外问题，但检索仍返回 `dense≈0.549` 的片段（内容确为 LiTS 相关，但不含奖金信息）。

据此得到两个设计结论：

1. **不能只靠相似度阈值拒答**。库内问题与库外问题的 dense 得分区间存在重叠（库外最高 0.549，库内最低约 0.57），单一阈值会误杀或漏放。
2. **必须保留“LLM 判定 + 引用校验”两层拒答**，与设计文档 4.4 节的三层防护一致。

该案例将作为实验报告“失败案例”之一。

## 6. 复现命令

```bash
python scripts/collect_corpus.py --per-topic 6 --max-papers 32
python scripts/build_chunks.py
python scripts/build_index.py
```

前置条件：Ollama 已运行，且已执行 `ollama pull bge-m3`。
