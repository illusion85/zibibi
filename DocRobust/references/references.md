# 参考文献清单（已核验，17 篇）

以下文献全部经过核验（arXiv 编号 / DOI / 会议出处确凿），报告参考文献按 GB/T 7714 格式引用。
**禁止混引**：arXiv:2402.05131（Financial Report Chunking）≠ FinDER（arXiv:2504.15800）。

## A. 主线文献（鲁棒性 / 蒸馏 / 分割，本次新核验 6 篇）

1. **RoDLA**：Benchmarking the Robustness of Document Layout Analysis Models
   - Yufan Chen, Jiaming Zhang, Kunyu Peng, Junwei Zheng, Ruiping Liu, Philip Torr, Rainer Stiefelhagen
   - CVPR 2024, pp.15556–15566；arXiv:2403.14442
   - 用途：DR-Bench 的直接参照，本课题"复现并扩展"其鲁棒性协议

2. **DocLayNet**：A Large Human-Annotated Dataset for Document-Layout Analysis
   - Birgit Pfitzmann 等
   - KDD 2022；arXiv:2206.01062
   - 用途：主数据集来源 + 文档级划分陷阱

3. **DistilDoc**：Knowledge Distillation for Visually-Rich Document Applications
   - Van Landeghem, Maity, Banerjee, Blaschko, Moens, Lladós, Biswas
   - ICDAR 2024, LNCS 14807, pp.195–217；arXiv:2406.08226
   - 用途：BKD 蒸馏的直接参照

4. **SlimDoc**：Lightweight Distillation of Document Transformer Models
   - Lamott, Shakir, Ulges, Weweler, Shafait
   - IJDAR 2025, DOI:10.1007/s10032-025-00542-w
   - 用途：文档模型轻量蒸馏（次要）

5. **PP-StructureV2**：A Stronger Baseline for Document Analysis System
   - PaddleOCR 团队
   - arXiv:2210.05391
   - 用途：FGD 蒸馏 + PicoDet 轻量化工程实践（次要）

6. **DocLayout-YOLO**：Enhancing Document Layout Analysis through Diverse Synthetic Data and Global-to-Local Adaptive Perception
   - Zhiyuan Zhao, Hengrui Kang, Bin Wang, Conghui He
   - arXiv:2410.12628
   - 用途：模型 5 + BKD 教师模型

## B. 应用验证背景文献（11 篇，已核验）

7. LumberChunker — Findings of EMNLP 2024
8. Dense X Retrieval — EMNLP 2024
9. Is Semantic Chunking Worth the Computational Cost? — arXiv:2410.13070
10. Knowledge-Oriented RAG Survey — arXiv:2503.10677
11. Systematic Literature Review — arXiv:2508.06401
12. 从 RAG 到 SAGE — 自动化学报 2025, 51(6):1145-1169
13. MegaRAG — arXiv:2512.20626
14. Beyond Chunk-Then-Embed — arXiv:2602.16974
15. Reconstructing Context — arXiv:2504.19754
16. Financial Report Chunking — arXiv:2402.05131（注意：≠ FinDER）
17. Systematic Investigation — arXiv:2603.06976

## 引用分配（报告章节）

- 第 1 章 引言：RoDLA(1) 立靶 + DocLayNet(2) 数据背景
- 第 2 章 相关工作三线：
  - 版面分析模型谱系：DocLayNet(2)、DocLayout-YOLO(6)、RoDLA(1)
  - 鲁棒性与退化：RoDLA(1)
  - 蒸馏与轻量化：DistilDoc(3)、SlimDoc(4)、PP-StructureV2(5)
- 第 3 章 方法：DR-Bench 引用 RoDLA(1)；BKD 引用 DistilDoc(3)
- 第 5 章 应用验证（≤1 节）：引用背景 11 篇(7-17)
