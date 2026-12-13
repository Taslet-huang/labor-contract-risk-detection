# AGENTS.md

本目录是「基于 NIL 与 RAG 的劳动合同风险识别方法研究」的工作区，包含模型资产、中文标注流水线与 L1–L4 四层代码。

**当前主线已迁移到中文单体数据集 NFEC-Risk（1,500 份新业态合同、8 类风险要素、不依赖任何 API）**，见「NFEC 迁移」。原 49 类劳动合同法体系（`chinese_dataset_setup/` + `L3_llm/`）保留为历史对照与可复用资产，不再作为主结论来源。

## 项目架构（四层流水线）

| 层级 | 职责 | 关键产物 | 状态 |
|---|---|---|---|
| L1 | 条款级二分类风险初筛（`0`=正常，`1`=风险） | **NFEC 主线** `L1_zh/outputs/nfec_base_lora/`；历史 49 类 `L1_zh/outputs/roberta_zh_lora/`；英文基线 `roberta_cuad_final/` | NFEC 已完成 |
| L2 | RAG 稠密向量检索，召回相关法条 | `law_faiss.index`（1,385 条，覆盖 16 部法规/规范）、`law_chunks.txt`；构建脚本 `L2_law/build_index.py`；引用解析 `L2_law/law_ref.py` | 已完成（含民法典合同编与两份新业态规范） |
| L3 | 结论生成：条款分 → 合同三档 → 8 类要素 → 法条引用 | **NFEC 主线** `L3_local/pipeline.py`、`L3_local/eval_local.py`（纯本地）；历史 LLM 版 `L3_llm/` | NFEC 已完成 |
| L4 | 规则校验，输出可审计风险报告 | **NFEC 主线** `L4_verify/verify_nfec.py`、`L4_verify/run_nfec.py`；历史 `L4_verify/verify.py` | NFEC 已完成（硬拦截证据/引用造假） |

英文模型的加载与调用以 [交接说明(1).txt](./交接说明(1).txt) 为权威参考；中文 L1 见下文与 `L1_zh/`。

## NFEC 迁移（2026-12-02，当前主线）

### 数据与标签口径

- 源数据：`data/external/nfec_risk_contracts.jsonl`（1,500 份，train 1050 / dev 225 / test 225，按 `contract_id` 切分，dev/test 只取真实合同）。
- 合同级三档：无风险 619 / 中风险 661 / 高风险 220；8 类要素：从属性控制 674、报酬单方控制 231、主体关系去劳动化 225、安全责任转嫁 168、单方免责 129、信息强制授权 90、解除权失衡 64、争议管辖规避 45（一合同可多标签）。
- **致险条款对齐必须按文本，不能按编号**：`toxic_clause_ids` 有三种写法（`第8条` / `风险条款1` / `Contract_xxx_E03069`），后两种是「第 N 个致险条款」的序号。`s7_import_nfec.py` 用 `toxic_clause_texts`（`|||` 分隔）与条款原文去标点后对齐，实测 881/881 份风险合同全部命中；旧脚本按 `风险条款1→第1条` 解析，会把普通条款标成正例，已废弃。
- 生成物：`data/nfec/contracts.jsonl`（合同级，含 `full_text`）、`data/nfec/clauses_{train,dev,test}.jsonl`（`label=1` 致险条款 / `0` 无风险合同条款 / `-1` 风险合同未标注条款）、`data/nfec/stats.json`。

```powershell
python chinese_dataset_setup/src/s7_import_nfec.py      # 重建 data/nfec/*（含统计打印）
```

### 银标补标（`chinese_dataset_setup/src/s8_label_silver.py`）

用 DeepSeek 对风险合同中 `label=-1` 的条款补标（二分类 + 8 类要素），输出 `data/nfec/silver_train.jsonl`（该数据与 A/B/C 对照产物已按「未采用」结论清理，需要时用本脚本重跑生成）。只允许 train，按文本去重（15,579 条 → 3,302 条唯一文本）、断点续跑、失败批次自动重试。全量实测：**15,579/15,579 全覆盖**，风险 2,085 条（13.4%）；要素按条款计（多标签，合计 2,194）：报酬单方控制 940、从属性控制 827、去劳动化 112、单方免责 86、解除权 81、管辖 81、安全转嫁 57、信息授权 10；单合同风险占比中位数 12.5%、最高 30%，无全正或全负合同。

prompt 有两条关键口径：① 单方调价即使附加"提前通知/保障已结算权益"仍判风险；② 不可抗力免责、对等违约赔偿、违法/税务合理追偿、平台选择供应商等排除项判 0。**银标「0」不能当负例**（模型偏保守，有漏标），只建议把 `label=1` 作为额外正例，评测仍只用 dev/test 金标且严格/放宽双口径。

```powershell
python chinese_dataset_setup/src/s8_label_silver.py --dry-run
python chinese_dataset_setup/src/s8_label_silver.py --sample 40 --workers 2 --out data/nfec/silver_smoke.jsonl
python chinese_dataset_setup/src/s8_label_silver.py --workers 8
```

### L1 指标与 RAG A/B（`L1_zh/train_nfec.py`）

中文 `chinese-roberta-local` + LoRA（r=8/alpha=32/query,value，`modules_to_save=classifier`），`max_length=256`，`pos_weight≈11.1`，dev 选阈值、test 只报一次。

| 配置 | 条款级 test F1（dev 选阈值） | 条款级 test F1@0.5 | 合同级 binary F1（Top-3 均分） | 三档 macro-F1（纯阈值） |
|---|---|---|---|---|
| 仅条款 | **0.9713**（P 0.9883 / R 0.9548） | 0.9713 | **0.985** | 0.518 |
| 条款 + Top-3 法条 | 0.9663（P 0.9609 / R 0.9718） | 0.9687 | 0.974 | 0.484 |

**结论：条款级 RAG 没有增益（差 0.5 个点，属噪声），合同级还略降。** 原因是条款级金标由措辞决定，法条文本进入输入后主要稀释信号；L3 仍保留 RAG，但定位为「法条溯源与可审计」，不作为精度手段。上线默认用 `nfec_base_lora`。

**严格口径会高估条款级效果**：负例只取无风险合同的条款，风险合同里未标注的条款被排除。把后者也当负例（放宽口径）后，同一权重最好 F1 仅 **0.45**（阈值 0.94，P 0.30 / R 0.93；阈值 0.12 时 P 0.18）。对外只能写「严格口径 0.97、放宽口径 0.45」，不能只引用 0.97。

```powershell
python L1_zh/train_nfec.py --tag nfec_base                 # 约 6 分钟
python L1_zh/train_nfec.py --rag --tag nfec_rag            # 检索结果缓存 data/nfec/law_top3.jsonl
python L1_zh/eval_nfec.py --weights L1_zh/outputs/nfec_base_lora --tag nfec_base_diag
```

### L3 本地化（`L3_local/pipeline.py`，纯本地）

流程：条款切分 → L1 打分 → Top-3 均分为 `risk_score` → 8 类要素（关键词加权统计）→ 风险条款 Top-3 → 定向法条引用。

三档判定（`nfec_taxonomy.yaml` 的 `decision`，在 dev 上选点）：`risk_score < 0.30` → 无风险；主导要素数（相对得分 ≥0.80）≥3 → 高风险；其余 → 中风险。**不能只用分数分中/高**：高风险合同条款分反而更低（高均值 0.72 vs 中 0.94），但要素更多（3.2 vs 2.4）。

test（225 份，`L3_local/outputs/eval_local_base.json`）：

| 指标 | 值 |
|---|---|
| 合同级三档 accuracy / macro-F1 | **0.902 / 0.827**（无 0.995、中 F1 0.898、高 F1 0.588；高召回 0.45） |
| 合同级有无风险 P/R/F1 | 0.993 / 1.000 / **0.996** |
| 8 类要素 micro-F1 / macro-F1 / 完全一致率 | 0.457 / 0.393 / 0.458（从属性 0.65、报酬 0.60、去劳动化 0.60 较好；管辖 0.14、解除权 0.20 差） |
| 致险条款定位 hit@1 / hit@3（133 份风险合同） | **0.587 / 0.925** |
| 法条引用（条） / 落在要素 `law_refs` 内 | 1,206 / **1.000** |

dev 同口径：三档 macro-F1 0.816、binary F1 0.996、定位 hit@1 0.609，与 test 一致，未见过拟合。要素检测是规则法，瓶颈在关键词覆盖（诚实口径：能识别「从属性/报酬/去劳动化」，对「信息授权、争议管辖」误报偏多）。

**要素语义证据（2026-12-12）**：新增可选语义通道，条款向量与 8 类要素原型的余弦相似度，`--sem-lambda` 控制权重、`--sem-source` 选原型来源。**用 `law_refs` 做法条原型无效**——法条文本互相重叠，8 类排序能力 gold recall@3 仅 0.110（关键词 0.258、criteria 0.522），λ=1 时要素 micro-F1 0.460→0.368、三档 macro-F1 0.816→0.647，已证伪并保留为消融。有效配置是 `--sem-source criteria --sem-lambda 0.1`，且三档的「主导要素数」仍只按关键词分统计（语义只扩要素集合，不改变风险分级）：test 要素 micro-F1 **0.457→0.492**（+3.5 点）、macro 0.393→0.394，三档 0.902/0.827、binary、定位与引用数（1,206，在域 1.000）全部不变；dev 同向（0.460→0.478，三档 0.816 不变）。默认关闭，λ=0 即旧口径。

```powershell
python L3_local/pipeline.py --contract-id Contract_00168          # 单合同报告
python L3_local/eval_local.py --split test --tag base --save-reports
python L3_local/eval_local.py --split test --tag crit01 --sem-lambda 0.1 --sem-source criteria --save-reports
```

### L4 规则审计（`L4_verify/verify_nfec.py`）

四层：证据必须是合同原文连续子串（硬拦截）、引用必须以语料原文为准（硬拦截）、引用须落在该要素 `law_refs` 内（警告）、非无风险结论必须有要素与条款（警告）。不加载旧法律 NLI（跨域、训练数据断源）。

test 225 份实测：**pass 225 / warn 0 / fail 0**，1,206 条引用合法率 1.000、在域率 1.000。

```powershell
python L4_verify/verify_nfec.py --reports L3_local/outputs/reports_base --tag base
python L4_verify/run_nfec.py --contract-id Contract_00168 --tag demo    # L1→L3→L4 一条命令
python L4_verify/run_nfec.py --split test --limit 5 --tag demo_test
```

### L2 语料（2026-12-12 扩充至 1,385 条）

- 2026-12-12 新增三份来源：`民法典`合同编全文（第463~988条，526 条，补齐格式条款 496/497 与免责无效 506）、`劳动争议司法解释二`（法释〔2025〕12 号，21 条，2025-09-01 施行）、`新就业形态人员职业伤害保障办法`（2025-07-01 施行，33 条）。对应 `nfec_taxonomy.yaml` 的 R2 加民法典 496、R4 加 506、R5 加 497/506。原始页面已缓存到 `L2_law/raw/{minfadian,sifa2,zhiyao}.html`。
- 新增两份新业态规范：`关于维护新就业形态劳动者劳动保障权益的指导意见`（人社部发〔2021〕56 号，19 项）、`关于确立劳动关系有关事项的通知`（劳社部发〔2005〕12 号，5 条 + 分项）。这两份不用「第X条」，`build_index.py` 增加 `style: policy` 解析（按「一、…（一）…」切块、多副本取最长、去页脚噪声）。
- 语料从 770 → 806 → **1,385 条**；`nfec_taxonomy.yaml` 的每个 `law_refs` 均校验入库（缺失 0 项）。人社部官网对脚本反爬，2005 年通知已缓存到 `L2_law/raw/queren.html`。
- 引用匹配统一走 `L2_law/law_ref.py`：`parse_chunk` / `parse_ref` / `to_ref` / `ref_matches_chunk`，支持中文条号与政策分项。

```powershell
python L2_law/build_index.py            # 重建 1,385 条索引（无 GPU 时自动用 CPU）
python L2_law/build_index.py --check    # 校验 8 类 law_refs 覆盖
```

### 环境与产物约定（NFEC）

- 8 类标签体系：`chinese_dataset_setup/config/nfec_taxonomy.yaml`（含 `criteria` / `keywords` / `law_refs` / `decision`）。改关键词会直接改要素指标，改 `decision` 会直接改三档结果，两者都要在 dev 上复核。
- 模型产物：`L1_zh/outputs/nfec_base_lora/`（主线）、`nfec_rag_lora/`（A/B 对照）；报告 `nfec_base_report.json`、`nfec_base_diag.json`。
- 关键指标口径：三档与定位用合同级金标；条款级必须同时给出严格/放宽两种口径；test 只在最终一次报告，调参一律用 dev。

## 中文数据流水线（chinese_dataset_setup/，历史 49 类体系）

> 本节及下文 L1_zh/ 的 49 类指标属于迁移前的历史对照，主线请用「NFEC 迁移」章节。仅 `src/common.py`（工具函数）与 `config/nfec_taxonomy.yaml`（8 类体系）仍被主线引用。

六步脚本位于 `chinese_dataset_setup/src/`，依次为：

```powershell
python src/s1_build_pool.py        # 条款切分 + 聚类分层抽样
python src/s2_annotate.py          # DeepSeek 主力标注
python src/s3_cross_verify.py      # Doubao 交叉复核
python src/s4_augment.py           # Kimi 生成式增强
python src/s5_build_dataset.py --include-augmented   # 构建 train/dev/test
python src/s6_alt_test.py export   # 导出人工标注表
python src/s6_alt_test.py report   # 一致性统计
```

- 标签体系：`config/taxonomy.yaml`，15 大类 / 49 风险类型，按《劳动合同法》重构；无风险用 `NONE`。
- 最终数据集：`chinese_dataset_setup/data/final/{train,dev,test}.jsonl`，字段含 `clause_id/doc_id/text/label/risk_type/origin` 等。
- 当前规模：train 986 条 / 95 份合同（真实 85 + 合成 901，风险占比 13.1%）；dev 与 test 各 20 条 / 2 份真实合同（风险占比 65%）。
- **切分约束**：合成数据只进 train；dev/test 仅取 `origin == "llm_annotated"` 的真实合同，禁止改动，否则指标虚高。
- alt-test：50 条 × 3 名人工标注，人类 Fleiss' Kappa 0.875，LLM 与人类多数投票 Kappa 0.876，用于论证 LLM 标注可信，**不参与训练**。

## L1 中文模型（L1_zh/）

| 文件 | 说明 |
|---|---|
| `L1_zh/train_nfec.py` | **NFEC 主线训练**，`--rag` 切换输入配置，dev 选阈值/三档，test 只报一次 |
| `L1_zh/eval_nfec.py` | **NFEC 主线诊断**，同一权重对比严格/放宽负例口径 |
| `L1_zh/train_lora.py` | 历史 49 类：训练 + 留一合同交叉验证，`--mode cv/final/all` |
| `L1_zh/predict.py` | 最小推理脚本，支持单条文本或 jsonl |
| `L1_zh/baselines.py` | 三条本地基线：TF-IDF+LR、bge+LR、LoRA 对照（不含任何 API 调用） |
| `L1_zh/outputs/nfec_base_lora/` | **NFEC 主线适配器**；`nfec_rag_lora/` 为 A/B 对照 |
| `L1_zh/outputs/roberta_zh_lora/` | 历史 49 类 LoRA 适配器（约 1.2MB）+ tokenizer |
| `L1_zh/outputs/eval_report.json` | 历史 49 类 LODO 与 dev/test 指标 |
| `L1_zh/outputs/baselines_report.json` | 历史 49 类基线对比结果 |

复现命令：

```powershell
python L1_zh/train_nfec.py --tag nfec_base
python L1_zh/eval_nfec.py --weights L1_zh/outputs/nfec_base_lora --tag nfec_base_diag
python L1_zh/train_lora.py --mode all --epochs 4          # 历史 49 类
python L1_zh/predict.py --text "甲方有权随时调整乙方工作岗位和工作地点"
python L1_zh/baselines.py --workers 8
```

### 当前指标（2026-11-20）

| 方法 | LODO F1（8 折，均值±标准差） | dev F1 | test F1 |
|---|---|---|---|
| TF-IDF + LR | 0.796 ± 0.193 | 0.889 | 1.000 |
| bge-small-zh + LR | 0.821 ± 0.189 | 0.857 | 0.889 |
| 中文 RoBERTa + LoRA | 0.870 ± 0.091 | 0.889 | 0.960 |

**结论口径**：LoRA 比最强的非 LLM 基线（bge+LR）高 0.049，但该基线跨折标准差为 0.189，差距未超出噪声，不能宣称微调带来显著精度提升；LoRA 的正当优势是本地、离线、单条 20–40ms。test 仅 20 条，不得作为主结论，主指标一律用 LODO。

## L3 结论生成（L3_llm/）

| 文件 | 说明 |
|---|---|
| `L3_llm/client.py` | 多 provider（deepseek / mimo / qwen）OpenAI 兼容客户端，`chat()` / `chat_json()`；DeepSeek 必须 `max_tokens≥1200` |
| `L3_llm/l3_pipeline.py` | L2 检索 → prompt → JSON 结论 → 规范化校验（条号按数值比对，兼容中/阿拉伯数字） |
| `L3_llm/eval_l3.py` | 三条配置对比：无检索 / RAG Top-3 / RAG Top-5，`--provider` 切换模型 |
| `L3_llm/outputs/l3_baselines_report_{provider}.json` | 对比指标与分 split 结果 |
| `L3_llm/outputs/l3_pred_{provider}_*.jsonl` | 逐条预测、检索法条、引用校验结果 |

```powershell
python L2_law/build_index.py --check     # 校验 taxonomy 引用是否全部入库
python L3_llm/eval_l3.py --provider qwen --workers 8
python L3_llm/eval_l3.py --provider deepseek --workers 8
```

**当前指标（125 条真实条款，L3 不训练，无泄漏；temp=0 仍有 ±1 点运行间波动）**

| 模型 | 无检索 F1 | RAG Top-3 | RAG Top-5 | 类型命中（无检索→Top-3） |
|---|---|---|---|---|
| deepseek-flash | 0.910 | 0.937 | 0.933 | 0.824 → 0.864 |
| qwen3.8-flash | 0.928 | 0.943 | 0.924 | 0.856 → 0.864 |
| mimo-v2.6-flash | 0.926 | 0.931 | 0.927 | 0.808 → 0.840 |

结论：语料从 127 条（仅《劳动合同法》）扩到 772 条（旧索引）后，三家模型的 Top-3 RAG 增益全部转正（+0.5~+2.7），说明增益来自检索而非标注模型偏好；Top-5 略低于 Top-3，存在上下文稀释。

**2026-11-25 语料重建后（DeepSeek，125 条，完整法条，两次独立运行）**：无检索 F1 0.915–0.921、RAG Top-3 **0.926–0.957**、Top-5 0.908–0.915；类型命中无检索 0.864、Top-3 0.856–0.896。两次运行输入与参数完全相同（temp=0），k3 F1 仍差 3 个点，第二次还出现 k3 JSON 有效率 0.984、k5 平均延迟 44s（限流重试），因此**只能写"Top-3 比无检索高 1~4 个点"，不能引用单次高值 0.957**。dense 检索的 hit@3 50.7% / hit@5 58.4% 是离线确定性指标，可作硬证据。

## L2 检索策略与离线评测（L2_law/）

| 模式 | 实现 | hit@3 | hit@5 |
|---|---|---|---|
| `dense` | bge-small-zh-v1.5 + faiss（基线） | **0.507** | 0.584 |
| `hybrid` | BM25（jieba）+ dense，RRF(k=60, recall=30) | 0.481 | 0.584 |
| `hybrid_rerank` | 融合后 bge-reranker-base 精排（fuse=12） | 0.468 | **0.649** |

上表为 2026-11-25 语料重建后的结果（旧索引：dense 0.494/0.558，hybrid 0.481/0.584，rerank 0.494/0.610）。完整法条让 dense 的 k3、重排的 k5 提升，但重排的 k3 下降，说明 reranker 更适合扩大召回池而不是直接决定 Top-3。

```powershell
python L2_law/eval_retrieval.py          # 只测检索，不花 API
python L3_llm/eval_l3.py --provider deepseek --retriever hybrid_rerank --tag deepseek_hr --workers 4
```

DeepSeek 实测（125 条）：语料重建后 `dense` k3 F1 0.926–0.957（两次运行）；重建前 `hybrid_rerank` k3 0.926、k5 0.921，但引用合法率提升到 **1.000**（每条引用都能在检索文本中核到）。
**结论**：重建后重排把 hit@5 从 58.4% 提到 64.9%，但 hit@3 从 50.7% 降到 46.8%，因此 L3 用 Top-3 时应优先 dense，重排更适合扩大召回池。F1 的瓶颈已从"检索召回不足"转为"风险类型判定"（类型命中 0.86–0.90）。重排模型路径 `L2_law/models/`（1.1GB，已 gitignore，可用 modelscope 重新下载）。

### 检索器微调（`L2_law/train_embedder.py`，2026-11-27）

用 `nli_pairs_deepseek.jsonl` 继续训练 bge-small-zh-v1.5：`gold_positive` 作正例，`violates=0` 的 `hard_negative` 作难负例（`violates=1` 的不当负例，避免把真依据推开），`MultipleNegativesRankingLoss` + batch 内负例。只用 train（含 901 条合成），dev 选轮、test 只报一次；每条条款每个 epoch 只取一个正例，防止同条款的多个正例互相当负例。dev 仅 13 条风险条款、hit@3 只能按 7.7 点跳变，故用 MRR 选轮。

```powershell
python L2_law/train_embedder.py --seeds 42,7,2026 --epochs 8 --lr 3e-5
python L2_law/train_embedder.py --export-only      # 用已保存模型重建索引到 L2_law/index_ft/
```

3 seed 均值 ± 标准差（hit@3 / hit@5，与 `eval_retrieval.py` 同一命中口径）：

| split | baseline | 微调后 | Δhit@3 | Δhit@5 | n |
|---|---|---|---|---|---|
| train | 0.471 / 0.569 | 0.588±0.086 / 0.699±0.097 | +0.118 | +0.131 | 51 |
| dev | 0.615 / 0.692 | 0.615±0.000 / 0.718±0.044 | +0.000 | +0.026 | 13 |
| test | 0.538 / 0.538 | 0.744±0.178 / 0.795±0.160 | +0.205 | +0.256 | 13 |
| dev+test | 0.577 / 0.615 | 0.679±0.089 / 0.756±0.097 | +0.103 | +0.141 | 26 |
| all（77 条风险条款） | 0.507 / 0.584 | 0.619±0.086 / 0.719±0.094 | +0.113 | +0.134 | 77 |

**结论口径**：3 个 seed 在 test 上均不低于 baseline，全量 77 条 hit@3 0.507→0.619，方向一致；但 dev 零增益、test 仅 13 条（1 条 = 7.7 点）且跨 seed 标准差 0.178，只能写"初步正收益，未达显著"。train 自身 +0.118 说明模型确实学到了条款→法条映射，同时暴露瓶颈是训练条款规模（122 条，只有 122 个条款有可解析的金标法条）。生产索引 `law_faiss.index` 未改动，微调索引另存 `L2_law/index_ft/law_faiss.index`；**在补足标注数据前不接入 L3**。

## 候选风险类型筛选（L3_llm/type_ranker.py）

把 49 类先缩到 Top-N 再交给 LLM：用 bge 对「ID + 名称 + 判定标准 + 所属大类」建索引，按条款文本检索候选，`--type-top-n` 控制数量（0 表示全量 49 类）。候选向量缓存在 `L3_llm/outputs/type_emb.npz`，taxonomy 改动后自动失效。

| 候选数 N | 候选召回率（77 条风险条款） |
|---|---|
| 5 | 0.922 |
| 8 | 0.961 |
| 12 | 0.974 |

```powershell
python L3_llm/eval_l3.py --provider deepseek --type-top-n 8 --tag deepseek_tt8 --workers 6
```

DeepSeek 实测（125 条，dense 检索，**语料重建前**）：

| 配置 | 全 49 类 F1 | N=8 F1 | 全 49 类类型命中 | N=8 类型命中 |
|---|---|---|---|---|
| 无检索 | 0.910 | **0.949** | 0.824 | **0.880** |
| RAG Top-3 | 0.937 | 0.943 | 0.864 | 0.864 |
| RAG Top-5 | 0.933 | 0.930 | 0.864 | 0.864 |

**结论**：重建前候选筛选把"无检索"路径提升 3.9 个点 F1、5.6 个点类型命中；但在 RAG 下增益被抵消（类型命中停在 0.864）。语料重建后，全 49 类 dense Top-3 在 0.926–0.957 间波动（类型 0.856–0.896），候选筛选的相对增益需要在新语料上重跑后才能比较，不能直接沿用上表。候选上限 0.961，仍有提升空间。

### 判别式类型分类器（`train_type_clf.py` / `train_type_pair.py`，2026-11-27）

两条深度学习实现，协议均为 LODO（8 份真实合同留一）、合成数据只在训练侧、dev/test 只评一次；指标与 `type_ranker` 同口径（只在 49 个风险类型内排序，不含 NONE）。

| 方案 | 做法 | LODO top-1 | LODO recall@8 | 与向量候选并集@8 | 结论 |
|---|---|---|---|---|---|
| 50 路 softmax（`train_type_clf.py`） | chinese-roberta + LoRA，49 类 + NONE，逆频率开方加权 | 0.157 | 0.529 | 0.980（候选 13.8 个） | 不可用 |
| 条款-类型定义交叉编码器（`train_type_pair.py`） | (条款, 类型定义) 二分类，49 次打分排序 | 0.510 | 0.784 | 0.961（候选 12.9 个） | 明显更好，仍低于检索 |
| 基线向量候选（`type_ranker.py`） | bge 召回 49 类 | **0.627** | **0.961** | — | 最优 |

dev/test 上交叉编码器 recall@8 为 0.846 / 0.846，向量检索为 0.923 / 1.000；并集@8 都是 1.000，但候选数从 8 涨到 11–12，且 test 上检索本就 1.000，等于没有增益。softmax 版的 binary_acc 只有 0.40（等于恒判风险），交叉编码器 0.61（恒判风险 0.60），说明它在「有没有风险」上几乎没有判别力。

**结论**：当前标注规模下（train 风险 129 条 / 49 类，29 类不足 3 条），判别式分类器无法替代向量候选筛选——softmax 学不动 49 路，交叉编码器靠类型定义语义能到 0.51 top-1，但仍低于检索的 0.63，并集也不涨点。两个产物 `L3_llm/outputs/type_clf_lora/`、`type_pair_lora/`（各约 3.5MB）只留档，**未接入 L3**，候选仍由 bge 提供。要突破必须扩真实标注，或改成「检索候选 + LLM 定类型」，「小样本换分类头」这条路已证伪。

复现：

```powershell
python L3_llm/train_type_clf.py       # 50 路 softmax，LODO + dev/test
python L3_llm/train_type_pair.py      # 条款-类型定义交叉编码器
```

## 类型驱动检索（`--type-driven`）

流程分两段：① 只用候选类型做首次判定，不给法条；② 按预测类型在 taxonomy 里的 `law_refs` 定向取法条，再做一次带法条的确认。法条映射由 `load_type_laws()` 完成，49 类中 48 类可解析到条文（O4 只有无条号引用）。

```powershell
python L3_llm/eval_l3.py --provider deepseek --type-driven --type-top-n 8 --tag deepseek_td --workers 6
```

DeepSeek 实测（125 条）：

| 配置 | F1 | P | R | 类型命中 | 引用合法 | 延迟 |
|---|---|---|---|---|---|---|
| 候选类型 + 无检索（重建前） | 0.949 | 0.937 | 0.961 | 0.880 | — | 2.7s |
| 候选类型 + dense Top-3（重建前） | 0.943 | 0.915 | 0.974 | 0.864 | 1.000 | 2.9s |
| **类型驱动（重建后，Run 1）** | 0.949 | 0.937 | **0.961** | **0.888** | **1.000** | 4.7s |
| **类型驱动（重建后，Run 2）** | **0.947** | **0.960** | 0.935 | **0.888** | **1.000** | 5.0s |

**结论**：语料重建后类型驱动 F1 0.947–0.949、类型命中稳定在 0.888、引用合法率 1.000，是目前唯一同时兼顾判定与可溯源性的配置；两次运行只差 1 个点 F1，说明该配置比普通 dense 检索稳定。125 条中 76 条走完两段（49 条因首段判 NONE 或类型无可映射条文只跑一段），两段中有 74 条结论一致。代价是每条最多两次调用（5s）。

## L4 事实验证（L4_verify/）

对 L3 的每条风险结论做四层校验。**2026-11-25 起规则层改为"证据硬拦截、引用/类型只警告"**：前两层在 125 条上曾误杀金标风险，降级后 L4 规则层做到零损失，同时把问题写入 `l4_warnings` 供审计。

1. **引用校验（警告）**：`law_refs` 是否落在检索到的原文中，不通过记 `引用不在检索范围`
2. **类型-引用一致性（警告）**：引用条号是否属于该风险类型的 `law_refs`，不通过记 `引用与风险类型不符`
3. **证据校验（硬拦截）**：`evidence` 必须是条款原文的连续子串
4. **NLI 校验（可选硬拦截）**：`legal` / `generic` 模式下按阈值拦截；`none` 只看规则层

NLI 权重为 `iic/nlp_structbert_nli_chinese-base`（409MB，`L4_verify/models/`，已 gitignore）。其 checkpoint 键带 `encoder.` 前缀且 config 缺 `model_type`，代码里手动映射到 `BertForSequenceClassification`；实测标签顺序为 `[contradiction, entailment, neutral]`，加载时会做常识自检。

```powershell
python L4_verify/verify.py --input L3_llm/outputs/l3_pred_deepseek_td_clean_type_driven.jsonl --tag deepseek_td_clean_rules --nli-mode none
python L4_verify/verify.py --input ... --tag rules_only --no-nli   # 只跑规则层
```

实测（最终语料上的类型驱动 L3 输出，125 条）：

| 阶段 | 风险预测 | 拦截 | P | R | F1 |
|---|---|---|---|---|---|
| L3 | 75 | — | 0.9600 | 0.9351 | 0.9474 |
| L4 规则层（`--nli-mode none`） | 75 | 0（0%） | 0.9600 | 0.9351 | **0.9474** |
| L4 + 法律 NLI（threshold=0.1） | 75 | 18（24.0%） | **1.000** | 0.7403 | 0.8507 |

规则层零拦截，1 条类型-引用不一致只记为警告；相比降级前（拦截 2 条、F1 0.9262），现在不再误杀金标。法律 NLI 仍是用召回换精确率：移除全部 3 条金标正常样本，但也拦掉 15 条金标风险，F1 反而降 9.7 个点。**追求 F1 用 `--nli-mode none`；需要高精确率、可接受低召回时再用 legal。**
**通用 NLI 的真实表现必须写明**：旧版 73 条风险样本里 65 条被判 neutral、8 条 entailment，没有一条 contradiction 占优；换三种 hypothesis 表述都无区分度（正确/错误样本的矛盾概率均值分别为 0.237 / 0.266）。通用中文 NLI 只能做词面蕴含，无法判断"条款是否违反法条"，因此 generic 模式实际不拦截，只作为分数留档。L4 当前的价值是**零损失 + 可审计**（每条结论都带引用、证据与警告），不是涨点。

### L4 训练数据生成（`L4_verify/gen_pairs.py`）

用 LLM 生成「条款-法条-是否违规」三元组，为法律领域 NLI/验证器微调准备数据：

- 条款取自 125 条真实标注（train 真实部分 + dev + test），沿用原 split；
- 候选法条三类：`gold_positive`（风险条款 + 金标类型 law_refs）、`hard_negative`（风险条款 + 同类其他类型法条）、`random_negative`（无风险条款 + 随机法条）；
- 每条（条款, 法条）交 LLM 判定 `violates`：1=该法条可作为认定条款违法的依据（含二倍工资等责任条款），0=不构成依据，并输出理由；
- 支持断点续跑（输出文件已存在的 `pair_id` 自动跳过）。

```powershell
python L4_verify/gen_pairs.py --provider deepseek --workers 12 --include-synthetic --neg-per-clause 2 --tag deepseek
```

当前产出 `L4_verify/data/nli_pairs_deepseek.jsonl`：2,309 条（train 2,182 / dev 62 / test 65），违规 200 条（8.7%），JSON 有效率 1.000；`gold_positive` 违规率 0.735，`hard_negative` 0.032，`random_negative` 0.001。`--include-synthetic` 把 train 中 901 条合成条款全部纳入，dev/test 仍只用真实合同。金标正例仍有约 26% 被判 0，主要是法条与条款不直接对应（如条款缺少合同期限无法判断试用期上限）或事实不足，说明 taxonomy 的 `law_refs` 是"相关依据"而不是"逐条必违"。
数据生成前会过滤语料中的交叉引用碎片（如 `《劳动合同法》第三十九条和`），只保留条号后带空格的完整条目，80 个 taxonomy 引用解析出 75 个。

### 法律 NLI 微调与接入（`L4_verify/train_nli.py`）

以 `nli_pairs_deepseek.jsonl`（2,309 对，含 901 条合成条款）微调条款-法条二分类器（1 = 该法条可作为违法认定依据），底座 `chinese-roberta-local`；`--init-encoder` 可用通用 StructBERT NLI 的 encoder 初始化（实测比纯 MLM 初始化好）：

```powershell
python L4_verify/train_nli.py --epochs 6 --batch-size 8 --out L4_verify/models/legal_nli_aug --report L4_verify/outputs/legal_nli_aug_report.json --init-encoder "L4_verify/models/models/iic--nlp_structbert_nli_chinese-base/snapshots/master"
python L4_verify/verify.py --input L3_llm/outputs/l3_pred_deepseek_td_clean_type_driven.jsonl --tag deepseek_td_clean_legal --nli-mode legal
python L4_verify/verify.py --input L3_llm/outputs/l3_pred_deepseek_td_clean_type_driven.jsonl --tag deepseek_td_clean_rules --nli-mode none
```

`verify.py` 的 `--nli-mode` 三选一：`legal`（默认，条款-法条二分类，支持概率低于阈值即拦截）、`generic`（原 StructBERT 矛盾判定）、`none` / `--no-nli`。legal 模式阈值默认 **0.1**（dev 端到端选点），训练报告里的 0.64 是 pair 级阈值，不能直接用于 L4。默认权重是重训版 `legal_nli_aug/`，旧的 386 条版本保留在 `legal_nli/`。

实测（训练 2,182 / dev 62 / test 65 对）：pair 级 dev F1 0.857、test F1 0.757（P 0.737 / R 0.778）、AUC 0.962，比 386 条版本（test F1 0.667）明显提升。接入 L4（最终语料上的类型驱动输出，125 条，threshold=0.1）：拦截 18 条（全部由 NLI 触发），P 0.9600→1.000，R 0.9351→0.7403，F1 0.9474→0.8507。

**结论**：pair 级排序能力提升没有转化为端到端增益——模型按 LLM 的严格标签学会了拒绝"法条不足以单独认定违法"的真实金标引用，拦截的 18 条中 15 条金标其实是风险。legal 模式目前应视为高精确率审计层；追求 F1 时用 `--nli-mode none`（规则层 F1 0.9474）。**易踩坑**：`PairDataset` 训练时只喂 `input_ids` / `attention_mask`，推理必须同样丢掉 `token_type_ids`，否则 segment embedding 会让支持概率整体塌到 0.01 左右（已在 `LegalNLIChecker` 修正）。权重约 400MB，已被 `.gitignore` 的 `L4_verify/models/` 覆盖。

## Web 应用（app/，2026-12-13）

把 NFEC 主线包装成单页 H5：粘贴文本或上传 PDF/照片 → 识别 → 风险报告。纯本地、不调用外部 API、不持久化合同原文。

| 文件 | 说明 |
|---|---|
| `app/server.py` | FastAPI：`/` 页面、`/api/analyze`、`/api/extract`、`/api/sample`、`/api/health`；启动后后台预热模型 |
| `app/analyzer.py` | 单例分析器：`L1Scorer` + `LawBook` + `predict_contract`（`sem_lambda=0.1, sem_source=criteria`）+ 内联 L4 `verify_report` |
| `app/extract_text.py` | PDF 文本层直取（pymupdf），扫描件/照片走本地 OCR（rapidocr-onnxruntime，最多 20 页、单文件 15MB） |
| `app/textprep.py` | 文本规范化：`第X条` → `N.`，无编号按段落/长句编号，避免 L3 切出零条款导致假阴性 |
| `app/static/index.html` | 移动端优先单页：三个输入入口、识别结果可编辑、报告渲染（等级/要素/条款/法条/审计） |
| `app/requirements.txt` | Web 层依赖与版本（核心模型依赖仍见「环境依赖」） |

```powershell
uv pip install --python .venv\Scripts\python.exe -r app\requirements.txt
.venv\Scripts\python.exe app\server.py --port 8000    # 默认绑定 0.0.0.0，终端打印局域网地址与二维码
```

- **手机使用**：默认 `--host 0.0.0.0`，启动时终端打印 `http://<局域网IP>:8000` 和 ASCII 二维码；页面顶部「手机扫码使用」按钮调 `/api/qr` 返回同地址的 SVG 二维码。手机需与电脑同一 WiFi，并允许 Python 通过 Windows 防火墙（专用网络）。仅本机使用可传 `--host 127.0.0.1`。**未对公网开放**，跨网络访问需另行部署或内网穿透。

- 接口只回传「等级/要素/条款/法条/审计」，不泄露本地路径；合同文本仅在内存处理，不落盘。
- **引用展示降噪（仅 app 层，不改 L3 指标）**：`analyzer.refine_clause_laws` 对有要素归属的条款只保留该要素 `law_refs` 内的引用，每条款最多 2 条；无要素归属的条款保留前 2 条并由前端标注「未归入 8 类要素，仅供参考」。实测余弦相似度分布 0.44–0.75，单纯设阈值无法区分「贴切」与「串池」，故用要素池过滤而非相似度阈值。
- 实测：30 条条款的合同 CPU 约 4.7s（模型预热另需约 10s，`/api/health` 的 `ready` 字段可查）。
- 已知限制与离线评测一致：高风险召回 0.45，要素对「信息授权/争议管辖」误报偏多；页面底部已写明免责与适用边界，对外不得宣称"精准判定"。
- 上线需自行补 HTTPS、限流与鉴权；微信小程序需备案与主体资质，本版用 H5 规避。

## 环境依赖

已实测：Python 3.13、torch 2.6.0+cu124、transformers 4.57.6、peft 0.19.1、scikit-learn 1.7.1、sentence-transformers、faiss、jieba（BM25 分词）、modelscope（仅用于下载权重）。

- 旧英文适配器 `roberta_cuad_final/` 由 PEFT 0.21.2 保存；当前环境为 0.19.1，加载若报版本错误再升级。
- 根目录仍无 `requirements.txt`；Web 层依赖已固化在 `app/requirements.txt`，核心模型依赖按上方清单安装。
- 显卡为 RTX 4060 Laptop 8GB：可训练/推理 102M 的 RoBERTa，**无法本地运行 7B 以上 LLM**；L3 走 API。

## 模型资产与离线加载

| 资产 | 路径 | 是否入库 |
|---|---|---|
| 英文底座 roberta-base | `roberta-base-local/` | 否（`.gitignore` 排除） |
| 英文 CUAD LoRA | `roberta_cuad_final/` | 是 |
| 中文底座 chinese-roberta-wwm-ext | `chinese-roberta-local/` | 否（411MB，超 GitHub 限制，推送前需排除） |
| 中文 LoRA | `L1_zh/outputs/roberta_zh_lora/` | 是（约 1.2MB） |
| bge-small-zh-v1.5 | `L1_zh/models/bge-small-zh-v1.5/` | 否（96MB） |

- 中文底座来自 ModelScope 镜像 `dienstag/chinese-roberta-wwm-ext`，config 与 vocab 同 hfl 版本（21128 词表、12 层/768），HuggingFace 直连不可用。
- `L1_zh/models/`、`chinese-roberta-local/` 尚未写入 `.gitignore`，推送前务必确认，否则会被 GitHub 100MB 单文件限制拒绝。

## 关键约定与易踩坑点（务必遵守）

1. **英文模型加载顺序固定**：先从 `./roberta-base-local` 加载 `AutoModelForSequenceClassification(num_labels=2)`，再用 `PeftModel.from_pretrained(base, "./roberta_cuad_final")`；不要用在线 id `"roberta-base"`。
2. **英文 LoRA 配置**：`task_type=SEQ_CLS`、`r=8`、`lora_alpha=32`、`target_modules=["query","value"]`，`classifier`/`score` 已保存在适配器中。
3. **中文模型加载顺序**：`AutoModelForSequenceClassification.from_pretrained("chinese-roberta-local", num_labels=2)` + `PeftModel.from_pretrained(base, "L1_zh/outputs/roberta_zh_lora")`；中文配置为 `r=8, alpha=32, target=["query","value"]`，`modules_to_save=["classifier"]`。
4. **L1 推理参数**：英文 `max_length=256`，中文 `max_length=192`；`torch.no_grad()` 取 argmax，阈值 0.5，标签 `0` 正常 / `1` 风险。
5. **训练协议**：必须按 `doc_id` 做留一/分组切分；CV 折用最后一轮权重，禁止用留出合同选 epoch；dev/test 不得参与训练、选参或阈值搜索。
6. **类别不平衡**：train 风险占比 13.1%，训练使用 `CrossEntropyLoss(weight=[1, pos_weight])`，`pos_weight = neg/pos`（约 6.6）；降低权重可提升精确率但降低召回。
7. **L2 向量模型固定为 `BAAI/bge-small-zh-v1.5`**，向量须 `.astype('float32')`；换 embedder 必须重建索引。当前 `law_faiss.index` 含 **1,385** 个向量、`law_chunks.txt` 共 1,385 行（2026-12-12 加入民法典合同编、劳动争议司法解释二、职业伤害保障办法后重建），行号即 id，不得重排；检索需防御 `idx == -1` 与越界。语料由 `L2_law/sources.yaml` 定义（14 部法规 + 2 份政策文件），修改后跑 `python L2_law/build_index.py` 重建；脚本末尾会自动校验 `nfec_taxonomy.yaml` 的每个 `law_refs` 是否入库（政策文件用 `style: policy`，按「一、…（一）…」切块）。**切分只能在行首识别条号**，不能先把全文压平再用 `第X条` 匹配——条文内部的交叉引用（如"依照本法第四十条"）会把正文切断；多副本页面按条取最长正文，并剔除章节标题、主席令附文和页面导航噪声。旧的 `reuse_existing` 已移除，劳动合同法改为正常抓取/缓存解析，旧 772 条索引备份在 `L2_law/raw/backup_kb772/`（gitignore）。微调检索器产物另存 `L2_law/models/bge-small-zh-legal-ft/` 与 `L2_law/index_ft/`，不改生产索引。**faiss 的 C++ 文件接口打不开含中文的绝对路径**，须用 `faiss.deserialize_index(np.frombuffer(path.read_bytes(), dtype="uint8"))` 读取（见 `L3_local/pipeline.py`）。**引用解析统一走 `L2_law/law_ref.py`**，不要在各层重复实现条号正则。
8. **NFEC 主线不依赖任何外部 API**：数据在 `data/external/` 与 `data/nfec/`，L1 权重在 `L1_zh/outputs/nfec_base_lora/`，L3 在 `L3_local/`，L4 在 `L4_verify/verify_nfec.py` 与 `run_nfec.py`。改动 8 类关键词或 `decision` 规则后，必须重跑 `L3_local/eval_local.py` 的 dev 与 test，不能只改不测；条款级指标必须同时给严格/放宽两种负例口径。
9. **L3 支持三个 provider**（历史 49 类 LLM 路径）：`deepseek`（官方 API，`deepseek-flash`）、`mimo`（`api.xiaomimimo.com/v1`）、`qwen`（阿里云百炼兼容模式），用 `--provider` 或环境变量 `L3_PROVIDER` 切换。DeepSeek 是推理模型，`max_tokens` 必须 ≥1200，否则思考内容挤占输出、JSON 被截断；qwen 需 `enable_thinking=false`。
10. **密钥管理**：API Key 只属于 L3，写入 `L3_llm/.env`（已被根 `.gitignore` 的 `.env` 规则覆盖），代码只读环境变量 `DEEPSEEK_*` / `MIMO_*` / `QWEN_*`；禁止硬编码，也不要在 L1 目录下存放凭据。L1 的训练与推理完全本地，不依赖任何 API。
11. 所有文本文件统一 UTF-8；路径使用相对工作区根目录的相对路径，不写个人绝对路径。
12. `roberta-base-local/`、`chinese-roberta-local/`、`law_faiss.index` 等为二进制大文件，只读不改；`.screenshots/` 与业务无关，不要依赖。

## 开发要求

- 新模块按 `L1_` / `L2_` / `L3_` / `L4_` 前缀或同名子目录组织；层间只通过明确接口传递（L1 标签 → L2 `retrieved_laws` → L3 结论 → L4 报告）。
- 每层提供可独立运行的最小推理脚本，并附一条可复现示例输入；验证以端到端脚本跑通为准。
- 涉及模型下载、数据集或外部 API key 时，密钥只用环境变量，并在文档中说明来源与失效风险。
