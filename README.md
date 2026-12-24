# 基于 NIL 与 RAG 的劳动合同风险识别

面向\*\*新就业形态（平台用工）\*\*的中文劳动合同风险识别系统：条款级风险初筛 → 法条检索 → 合同级结论生成 → 规则审计，全流程本地运行、不依赖任何外部 API。

> 缩写说明：RAG = *Retrieval-Augmented Generation*，本项目把它的「检索」部分落地为**法条召回 + 引用溯源**，不调用任何生成式大模型；NIL 指条款级判别层（判别式模型完成条款风险判定），与 RAG 组成「判定 + 溯源」的两条主线。

***

## 目录

- [1. 研究问题](#1-研究问题)
- [2. 主要结论](#2-主要结论)
- [3. 系统架构](#3-系统架构)
- [4. 数据集](#4-数据集)
- [5. 法条语料（L2）](#5-法条语料l2)
- [6. 目录结构](#6-目录结构)
- [7. 环境与安装](#7-环境与安装)
- [8. 快速开始](#8-快速开始)
- [9. 实验结果](#9-实验结果)
- [10. 评测口径](#10-评测口径)
- [11. 已知限制](#11-已知限制)
- [12. 引用](#12-引用)
- [13. 免责声明](#13-免责声明)

***

## 1. 研究问题

平台用工合同普遍用「合作协议」「承揽协议」的外观包装事实上的劳动管理：强制派单、单方调价、责任转嫁、概括免责、随时封号。这类合同条款冗长（平均 24.9 条），风险点分散，人工审查成本高且标准不一。

本项目要回答三个问题：

1. **能不能在条款粒度把风险条款挑出来？** —— 用 1 亿参数级中文预训练模型 + LoRA 做二分类，避免依赖大模型 API。
2. **RAG 到底有没有用？** —— 把「条款 + Top-3 检索法条」拼进输入做 A/B，看条款级指标是否真的提升。
3. **结论能不能被审计？** —— 每一条风险结论都必须带合同原文证据与法条引用，且引用必须能在语料中原样核到。

## 2. 主要结论

| 结论                                                                                  | 证据                  |
| ----------------------------------------------------------------------------------- | ------------------- |
| 条款级判别可以做到很高（严格口径 F1 0.971）；但把「风险合同中未标注条款」也算负例的**放宽口径只有 0.45**                       | 见 [9.1](#91-条款级判定)  |
| **RAG 对条款级判定没有增益**（0.9713 → 0.9663），原因是法条文本占输入 token 的 81%，55% 样本被 256 截断           | 见 [9.1](#91-条款级判定)  |
| 合同级「有无风险」几乎可判满（F1 0.996）；**中/高两档难分**，引入「主导要素数 ≥ 3」的二维规则后三档 Macro-F1 从 0.52 升到 0.827 | 见 [9.2](#92-合同级三档)  |
| 8 类风险要素是规则法（关键词 + 可选语义原型），Micro-F1 0.492，强项在「从属性控制 / 主体关系去劳动化」，弱项在「解除权失衡 / 争议管辖规避」  | 见 [9.3](#93-八类风险要素) |
| L4 规则审计在测试集上 **pass 225 / warn 0 / fail 0**，1,206 条引用合法率与在域率均为 1.000                | 见 [9.5](#95-规则审计)   |

## 3. 系统架构

| 层级           | 职责                                       | 关键实现                                                                |
| ------------ | ---------------------------------------- | ------------------------------------------------------------------- |
| **L1** 条款级判定 | 条款二分类（`1` 风险 / `0` 正常）                   | `chinese-roberta-wwm-ext` + LoRA（r=8, alpha=32, target=query/value） |
| **L2** 法条检索  | 稠密向量召回 + 条号解析                            | `bge-small-zh-v1.5` + FAISS（1,385 条语料）                              |
| **L3** 结论生成  | 条款分聚合 → 合同三档 → 8 类要素 → 风险条款 Top-3 → 定向引用 | 纯规则 + 权重统计，本地无 API                                                  |
| **L4** 规则审计  | 证据子串校验、引用真实性校验、要素-引用一致性                  | 硬拦截 + 警告两级                                                          |
| **App** 应用层  | FastAPI + 移动端优先单页 H5                     | 文本 / PDF / 拍照三入口，本地 OCR                                             |

数据流：

```text
合同全文
  ├─ 条款切分（第X条 / 段落 / 长句）
  ├─ L1 逐条打分 ────────────────┐
  ├─ L2 检索 Top-K 法条 ──┐      │
  │                       ↓      ↓
  └────────────→ L3：Top-3 均分 = risk_score
                      ├─ < 0.30            → 无风险
                      ├─ 主导要素数 ≥ 3     → 高风险
                      ├─ 其余              → 中风险
                      ├─ 8 类要素（关键词加权 + 语义原型 λ=0.1）
                      ├─ 风险条款 Top-3 + 定向法条引用（要素 law_refs 候选池）
                      ↓
                   L4 审计：证据是否原文子串 / 引用是否真实 / 引用是否在域
                      ↓
                 可审计风险报告（JSON / Web 页面）
```

设计取舍说明：RAG 在 L3 中的定位是**法条溯源与可审计**，而不是提升精度；这一点由下面的 A/B 实验确认，避免了「有 RAG 就一定更好」的常见误判。

## 4. 数据集

### 4.1 来源

本项目使用 **NFEC-Risk 新就业形态平台用工合同风险数据集**，发布于中国科学院科学数据银行（Science Data Bank）。

- 数据集地址（CSTR）：<https://cstr.cn/31253.11.sciencedb.010la>
- 本地副本：`data/external/nfec_risk_contracts.jsonl`（1,500 条，7.4 MB）

```text
NFEC-Risk. 新就业形态平台用工劳动合同风险数据集（NFEC-Risk）[DS/OL].
北京: 中国科学院科学数据银行, 2025.
https://cstr.cn/31253.11.sciencedb.010la.
```

<br />

### 4.2 规模与划分

| 项目                                  | 数值                                                  |
| ----------------------------------- | --------------------------------------------------- |
| 合同总数                                | 1,500                                               |
| 划分（按 `contract_id`，dev/test 只取真实合同） | train 1,050 / dev 225 / test 225                    |
| 合同级风险等级                             | 无风险 619 / 中风险 661 / 高风险 220                         |
| 条款总数                                | train 26,010 / dev 5,664 / test 5,715（平均 24.9 条/份）  |
| 条款级标签（train）                        | `1` 致险条款 859、`0` 无风险合同条款 9,572、`-1` 风险合同内未标注 15,579 |
| 致险条款文本对齐                            | 881/881 份风险合同全部命中                                   |

8 类风险要素分布（一合同可多标签）：

| 要素       | 合同数 | 要素     | 合同数 |
| -------- | --- | ------ | --- |
| 从属性控制    | 674 | 单方免责   | 129 |
| 报酬单方控制   | 231 | 信息强制授权 | 90  |
| 主体关系去劳动化 | 225 | 解除权失衡  | 64  |
| 安全责任转嫁   | 168 | 争议管辖规避 | 45  |

### 4.3 数据字段

`data/external/nfec_risk_contracts.jsonl` 主要字段：

| 字段                                                     | 含义                         |
| ------------------------------------------------------ | -------------------------- |
| `contract_id` / `contract_title` / `contract_category` | 合同编号、标题、业务类别（外卖配送、网约车、直播等） |
| `full_text`                                            | 合同全文（已脱敏）                  |
| `document_risk_level`                                  | 合同级三档：无风险 / 中风险 / 高风险      |
| `toxic_clause_ids` / `toxic_clause_texts`              | 致险条款编号与原文                  |
| `risk_type_normalized`                                 | 归一化后的风险要素标签                |
| `split` / `quality_status`                             | 既定划分与质检状态                  |
| `source_trace`                                         | 原始合同来源文件（用于溯源，不参与训练）       |

### 4.4 标签口径（重要）

`toxic_clause_ids` 有三种写法：`第8条`、`风险条款1`、`Contract_xxx_E03069`。后两种是「第 N 个致险条款」的序号，**不能按编号直接映射为「第 N 条」**。本项目改用 `toxic_clause_texts`（`|||` 分隔）与条款原文去标点后对齐，实测 881/881 全命中；旧脚本按序号解析会把普通条款标成正例，已废弃。

## 5. 法条语料（L2）

- 规模：**1,385 条**，覆盖 **16 部法规 / 规范**，见 `L2_law/sources.yaml`。
- 包含：《劳动合同法》《劳动法》《社会保险法》《安全生产法》《职业病防治法》《劳动争议调解仲裁法》《劳动争议司法解释一 / 二》《民法典》合同编（第 463–988 条）、《个人信息保护法》《职工带薪年休假条例》《工资支付暂行规定》《住房公积金管理条例》《新就业形态人员职业伤害保障办法》《关于维护新就业形态劳动者劳动保障权益的指导意见》《关于确立劳动关系有关事项的通知》。
- 索引：`law_faiss.index` + `law_chunks.txt`（行号即向量 id，不可重排）。
- 条号解析统一走 `L2_law/law_ref.py`（`parse_chunk` / `parse_ref` / `to_ref` / `ref_matches_chunk`），支持「第X条」与政策文件的「一、（二）」分项。

## 6. 目录结构

```text
.
├── data/
│   ├── external/nfec_risk_contracts.jsonl   # NFEC-Risk 原始数据
│   └── nfec/                                # 导入后的合同级 / 条款级 / 统计
├── chinese_dataset_setup/
│   ├── config/nfec_taxonomy.yaml            # 8 类要素：criteria / keywords / law_refs / decision
│   └── src/s7_import_nfec.py                # NFEC 导入与文本级标签对齐
├── L1_zh/
│   ├── train_nfec.py / eval_nfec.py         # 主线训练与严格-放宽口径诊断
│   ├── train_lora.py / baselines.py / predict.py  # 历史 49 类体系（对照）
│   └── outputs/nfec_base_lora/              # 主线 LoRA 适配器
├── L2_law/
│   ├── build_index.py / sources.yaml        # 语料抓取、切分、建索引、覆盖校验
│   ├── law_ref.py / eval_retrieval.py / hybrid.py
├── L3_local/
│   ├── pipeline.py                          # 单合同 / 批量结论生成
│   └── eval_local.py                        # 三档、要素、定位、引用四类指标
├── L4_verify/
│   ├── verify_nfec.py                       # 规则审计
│   └── run_nfec.py                          # L1→L3→L4 一条命令
├── app/                                     # FastAPI + 单页 H5
├── L3_llm/                                  # 历史 LLM 路径（已不作为主结论来源）
├── law_chunks.txt / law_faiss.index         # 生产法条语料与索引
└── AGENTS.md                                # 工程约定、口径与踩坑记录（最详细）
```

## 7. 环境与安装

实测环境：Windows 11 + Python 3.13 + RTX 4060 Laptop 8GB（CUDA 12.4）。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -U pip
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install transformers==4.57.6 peft==0.19.1 scikit-learn==1.7.1 ^
    sentence-transformers faiss-cpu jieba numpy pyyaml tqdm
.venv\Scripts\python.exe -m pip install -r app\requirements.txt   # 仅 Web 层需要
```

需要自备、未入库的大文件（`.gitignore` 已排除）：

| 资产                        | 放置路径                              | 说明                                                      |
| ------------------------- | --------------------------------- | ------------------------------------------------------- |
| `chinese-roberta-wwm-ext` | `chinese-roberta-local/`          | 411 MB，ModelScope 镜像 `dienstag/chinese-roberta-wwm-ext` |
| `bge-small-zh-v1.5`       | `L1_zh/models/bge-small-zh-v1.5/` | 96 MB，用于建 L2 索引                                         |
| 英文 CUAD 底座（可选）            | `roberta-base-local/`             | 仅历史英文复现需要                                               |

> 注意：`law_faiss.index` 的 C++ 文件接口打不开含中文的绝对路径，读取请用
> `faiss.deserialize_index(np.frombuffer(path.read_bytes(), dtype="uint8"))`。

## 8. 快速开始

### 8.1 重建数据（可选，仓库已含产物）

```powershell
python chinese_dataset_setup/src/s7_import_nfec.py
```

### 8.2 L1：条款级训练 / 诊断

```powershell
python L1_zh/train_nfec.py --tag nfec_base            # 约 6 分钟
python L1_zh/train_nfec.py --rag --tag nfec_rag       # RAG A/B 对照
python L1_zh/eval_nfec.py --weights L1_zh/outputs/nfec_base_lora --tag nfec_base_diag
```

### 8.3 L2：重建法条索引

```powershell
python L2_law/build_index.py          # 重建 1,385 条索引
python L2_law/build_index.py --check  # 校验 8 类 law_refs 是否全部入库
```

### 8.4 L3：单合同报告 / 批量评测

```powershell
python L3_local/pipeline.py --contract-id Contract_00168
python L3_local/eval_local.py --split test --tag base --save-reports
python L3_local/eval_local.py --split test --tag crit01 --sem-lambda 0.1 --sem-source criteria
```

### 8.5 L4：规则审计 / 端到端

```powershell
python L4_verify/verify_nfec.py --reports L3_local/outputs/reports_base --tag base
python L4_verify/run_nfec.py --contract-id Contract_00649 --tag demo     # L1→L3→L4 一条命令
python L4_verify/run_nfec.py --split test --limit 5 --tag demo_test
```

### 8.6 Web 端

```powershell
.venv\Scripts\python.exe app\server.py --port 8000            # 默认 0.0.0.0，终端打印局域网地址与二维码
.venv\Scripts\python.exe app\server.py --port 8000 --host 127.0.0.1   # 仅本机
```

| 接口                                | 说明                                                            |
| --------------------------------- | ------------------------------------------------------------- |
| `GET /`                           | 单页 H5（粘贴文本 / 上传 PDF / 拍照识别）                                   |
| `GET /api/health`                 | `{"status":"ok","ready":true,"ocr":false}`，`ready` 表示模型是否预热完成 |
| `POST /api/analyze`               | JSON `{"text": "合同全文"}` → 等级、要素、风险条款、法条、审计                    |
| `POST /api/extract`               | PDF / 图片转文本（需 `rapidocr-onnxruntime`）                         |
| `GET /api/sample` / `GET /api/qr` | 示例合同 / 手机扫码地址                                                 |

合同文本仅在内存处理，不落盘；接口不回传本地路径。30 条条款的合同在 CPU 上约 4.7 s（模型预热另需约 10 s）。

## 9. 实验结果

> 所有指标在 test（225 份合同）上只报一次，阈值与规则均在 dev 上选定。

### 9.1 条款级判定

| 配置                             | 条款级 test F1（dev 选阈值）            | 合同级 binary F1 | 三档 Macro-F1（纯阈值） |
| ------------------------------ | ------------------------------- | ------------- | ---------------- |
| 仅条款（`nfec_base_lora`）          | **0.9713**（P 0.9883 / R 0.9548） | **0.985**     | 0.518            |
| 条款 + Top-3 法条（`nfec_rag_lora`） | 0.9663（P 0.9609 / R 0.9718）     | 0.974         | 0.484            |

**RAG 无增益的具体原因**（不是「效果不好」，而是机制上不适合条款级判定）：

1. 正例条款的 Top-3 命中「相关法条」的比例仅 **4.1%**（负例反而 26.3%），检索噪声被直接拼进输入；
2. 拼接后平均 token 从 **48.8 涨到 263.2**，法条占 **81.1%**，**55.1% 的样本被 `max_length=256` 截断**，条款本身的信息被挤掉；
3. 条款级金标由措辞决定，法条文本只起到「稀释信号」的作用，dev 最优阈值也从 0.44 漂到 0.10。

同一权重在两种负例口径下差异巨大：

| 口径 | 负例定义                     | 最好 F1             |
| -- | ------------------------ | ----------------- |
| 严格 | 仅取无风险合同的条款               | 0.971（阈值 0.44）    |
| 放宽 | 风险合同中 `label=-1` 的条款也算负例 | **0.45**（阈值 0.94） |

对外必须同时给出两个口径，不能只引用 0.971。

### 9.2 合同级三档

| 指标                     | 值                                          |
| ---------------------- | ------------------------------------------ |
| 三档 accuracy / Macro-F1 | **0.902 / 0.827**                          |
| 分档 F1                  | 无风险 0.995、中风险 0.898、高风险 0.588（高风险召回 0.455） |
| 有无风险 P / R / F1        | 0.993 / 1.000 / **0.996**                  |

关键发现：**高风险合同的平均条款分反而更低**（0.72 vs 中风险 0.94），但风险要素更多（3.2 vs 2.4）。因此中/高不用分数硬切，而用「主导要素数（相对得分 ≥ 0.80）≥ 3 → 高风险」的二维规则，Macro-F1 从 0.52 提到 0.827。瓶颈仍是高风险召回。

### 9.3 八类风险要素

| 指标                          | 值                                            |
| --------------------------- | -------------------------------------------- |
| Micro-F1 / Macro-F1 / 完全一致率 | **0.492** / 0.394 / 0.458                    |
| 表现较好                        | 从属性控制 0.78、主体关系去劳动化 0.70、报酬单方控制 0.48         |
| 表现较弱                        | 单方免责 0.22、信息强制授权 0.27、争议管辖规避 0.16、解除权失衡 0.13 |

要素检测是关键词加权规则，语义通道（条款向量与 `criteria` 原型余弦，λ=0.1）只用于**扩展要素集合**、不参与分级，Micro-F1 从 0.457 升到 0.492，三档与引用指标不变。若让语义直接参与分级，dev Macro-F1 会从 0.816 掉到 0.685（λ 更大时到 0.505），已作为消融保留。

### 9.4 风险条款定位与引用

| 指标                              | 值                 |
| ------------------------------- | ----------------- |
| 致险条款 hit\@1 / hit\@3（133 份风险合同） | **0.587 / 0.925** |
| 法条引用条数                          | 1,206             |
| 引用落在该要素 `law_refs` 内（在域率）       | **1.000**         |

### 9.5 规则审计

| 指标             | 值                              |
| -------------- | ------------------------------ |
| 审计状态           | **pass 225 / warn 0 / fail 0** |
| 引用合法率（能核到语料原文） | 1.000                          |
| 引用在域率          | 1.000                          |

L4 不做精度提升，价值是**零损失 + 可审计**：每条结论都能核到合同原文子串与法条原文，任何编造都会被硬拦截。

## 10. 评测口径

1. **dev 选定、test 只报一次**；调阈值、调 `decision`、调关键词一律在 dev 上做。
2. 三档与定位用**合同级**金标；条款级必须同时报严格 / 放宽两种负例口径。
3. `decision`（`none_threshold=0.30`、`dominant_rel=0.80`、`high_dominant_types=3`）与 8 类关键词都在 `chinese_dataset_setup/config/nfec_taxonomy.yaml`，改动后必须重跑 dev 与 test。
4. Web 层只做**引用展示降噪**（要素池过滤、每条款最多 2 条），不改 L3 指标。
5. 历史 49 类体系（`L1_zh/train_lora.py`、`L3_llm/`）仅作对照，不作为主结论来源。

## 11. 已知限制

- **高风险召回仅 0.455**，模型倾向于把高风险合同判为中风险；对外不得宣称「精准判定」。
- 8 类要素中「解除权失衡」「争议管辖规避」「信息强制授权」精确率偏低（0.08–0.16），存在过报。
- 条款级放宽口径 F1 只有 0.45，真实场景（合同里大量未标注条款）性能显著低于严格口径。
- 语料仅覆盖劳动与平台用工相关 16 部法规/规范，未覆盖地方性规定与行业细则。
- 条款切分依赖「第X条」与段落结构，格式混乱的扫描件需先经 `app/textprep.py` 规范化。
- Web 端未做鉴权、限流与 HTTPS，仅适合本地或内网演示。

## 12. 引用

**数据集**

```text
NFEC-Risk. 新就业形态平台用工劳动合同风险数据集（NFEC-Risk）[DS/OL].
北京: 中国科学院科学数据银行, 2025. https://cstr.cn/31253.11.sciencedb.010la.
```

**本仓库**

```text
Taslet-huang. labor-contract-risk-detection: 基于 NIL 与 RAG 的劳动合同风险识别[CP/OL].
GitHub, 2025. https://github.com/Taslet-huang/labor-contract-risk-detection.
```

**模型与工具**

- `hfl/chinese-roberta-wwm-ext`（中文底座）
- `BAAI/bge-small-zh-v1.5`（向量模型）
- FAISS、PEFT、Transformers、FastAPI

法条原文均来自全国人大、国务院、最高人民法院、人社部等官方网站，逐条来源与抓取地址见 `L2_law/sources.yaml`。

## 13. 免责声明

本项目为学术研究与教学演示用途，输出结果不构成法律意见，不能替代执业律师审查。数据集与法条语料的使用请分别遵循数据集页面声明的许可与各发布站点的版权要求；如需商用请自行评估合规性。
