# 中文劳动合同风险标注流水线

本目录负责解决「英文 CUAD 训练的模型如何迁移到中文劳动合同场景」中的数据问题：构建一套可复现、可验证、成本可控的中文标注数据生产流水线。

## 1. 与三篇参考论文的对应关系

| 论文 | 可复用内容 | 本目录的落点 |
|---|---|---|
| 中文工业合同信息抽取（arXiv:2507.06539） | ①聚类+分层抽样 ②LLM 自动抽取标注 ③关键词组合生成式增强 ④LoRA 微调 | ①②③ 在 `src/s1`–`s4`；④ 在项目 L1 层（`chinese-roberta-wwm-ext + LoRA`） |
| ContractEval（arXiv:2508.03080） | 条款级风险识别任务定义、「合同文本 + 风险问题」标注范式、41 类风险维度 | 任务定义与字段设计；风险维度按《劳动合同法》重构为 15 类 / 49 型 |
| GRAPH-GRPO-LEX（arXiv:2511.06618） | alt-test：LLM 标注与人类标注一致性的统计检验 | `src/s6_alt_test.py`：50 条 × 3 人 + Fleiss/Cohen Kappa + 置换检验 p 值 |

三篇论文中，前两篇的方法描述可直接落地；第三篇的 alt-test 按「50 样本、3 名人类标注员、统计检验」的公开思路实现，不依赖论文中的具体模型。

## 2. 目录结构

```
chinese_dataset_setup/
├── config/
│   ├── taxonomy.yaml          # 风险标签体系（15 大类 / 49 风险类型）
│   └── pipeline.yaml          # 厂商、模型、角色分工、并发与抽样参数
├── prompts/
│   ├── annotate_clause.md     # 主力标注提示词
│   ├── verify_clause.md       # 独立复核提示词
│   └── generate_contract.md   # 生成式增强提示词
├── data/
│   ├── raw/                   # 原始合同：.json / .jsonl / .txt 均可
│   ├── processed/             # 条款池与统计
│   ├── sampled/               # 聚类分层抽样结果
│   ├── annotated/             # LLM 标注、复核结果、不一致清单
│   ├── augmented/             # 合成增强数据（仅训练用）
│   ├── final/                 # train / dev / test
│   └── alt_test/              # 人工标注表与检验报告
├── src/
│   ├── common.py              # 路径、IO、条款切分、标签索引、Kappa
│   ├── llm_client.py          # 四厂商统一的 OpenAI 兼容客户端
│   ├── s1_build_pool.py       # 清洗切分 + TF-IDF/KMeans 聚类 + 分层抽样
│   ├── s2_annotate.py         # 主力模型批量标注（断点续跑）
│   ├── s3_cross_verify.py     # 第二厂商独立复核 + 一致性统计
│   ├── s4_augment.py          # 关键词组合 → 生成合成合同
│   ├── s5_build_dataset.py    # 去重、按合同切分 train/dev/test
│   └── s6_alt_test.py         # 人工标注表导出 + 可靠性统计检验
├── requirements.txt
└── .env.example
```

## 3. 标注体系

`config/taxonomy.yaml` 以《劳动合同法》的章节与强制性规定为骨架，定义 15 个大类、49 个风险类型：

| 大类 | ID | 风险类型 | 等级 |
|---|---|---|---|
| A 合同订立与期限 | A1 | 未订立或逾期订立书面劳动合同 | high |
| A 合同订立与期限 | A2 | 应订立无固定期限合同而未订立 | high |
| A 合同订立与期限 | A3 | 合同期限类型缺失或约定不明 | medium |
| B 试用期 | B1 | 试用期超过法定上限 | high |
| B 试用期 | B2 | 试用期工资低于法定标准 | high |
| B 试用期 | B3 | 重复约定或变相延长试用期 | high |
| B 试用期 | B4 | 试用期内随意解除劳动合同 | high |
| C 工作内容与工作地点 | C1 | 单方调岗调薪或变更工作地点 | medium |
| C 工作内容与工作地点 | C2 | 工作内容或工作地点约定不明 | low |
| D 劳动报酬 | D1 | 工资低于当地最低工资标准 | high |
| D 劳动报酬 | D2 | 未按期足额支付或无故拖欠工资 | high |
| D 劳动报酬 | D3 | 加班费约定缺失或计算违法 | high |
| D 劳动报酬 | D4 | 以实物或非货币形式替代工资 | high |
| D 劳动报酬 | D5 | 违法罚款或任意扣减工资 | high |
| E 工作时间与休息休假 | E1 | 工时超过法定上限或强制加班 | high |
| E 工作时间与休息休假 | E2 | 不安排带薪年休假且不支付补偿 | medium |
| E 工作时间与休息休假 | E3 | 加班时长超限或特殊工时未经审批 | medium |
| F 社会保险与福利 | F1 | 不缴或少缴社会保险 | high |
| F 社会保险与福利 | F2 | 约定劳动者自愿放弃社会保险 | high |
| F 社会保险与福利 | F3 | 住房公积金约定缺失或以现金替代 | medium |
| G 劳动保护与职业危害 | G1 | 未提供劳动保护或免除工伤责任 | high |
| G 劳动保护与职业危害 | G2 | 未告知职业危害或未组织职业健康检查 | medium |
| H 规章制度与劳动纪律 | H1 | 规章制度未经民主程序或未公示 | medium |
| H 规章制度与劳动纪律 | H2 | 罚款、体罚或侮辱人格条款 | high |
| H 规章制度与劳动纪律 | H3 | 无限扩大严重违纪解除权 | medium |
| I 保密与竞业限制 | I1 | 竞业限制主体不适格 | high |
| I 保密与竞业限制 | I2 | 竞业限制期限超过二年 | high |
| I 保密与竞业限制 | I3 | 未约定或低于法定竞业限制补偿 | high |
| I 保密与竞业限制 | I4 | 竞业限制范围或地域过宽 | medium |
| I 保密与竞业限制 | I5 | 保密义务无期限无对价 | low |
| J 服务期与培训 | J1 | 服务期违约金超过培训费用 | high |
| J 服务期与培训 | J2 | 以非专项培训约定服务期 | high |
| K 劳动合同变更 | K1 | 单方变更劳动合同条款 | medium |
| K 劳动合同变更 | K2 | 变更未采用书面形式 | low |
| L 解除与终止 | L1 | 扩大用人单位单方解除权 | high |
| L 解除与终止 | L2 | 排除劳动者法定解除权 | high |
| L 解除与终止 | L3 | 违反法定禁止解除情形 | high |
| L 解除与终止 | L4 | 未约定或低于法定经济补偿 | high |
| L 解除与终止 | L5 | 终止条件约定违法 | medium |
| M 违约责任 | M1 | 违法约定劳动者承担违约金 | high |
| M 违约责任 | M2 | 违约金过高或权利义务不对等 | medium |
| M 违约责任 | M3 | 赔偿范围无限扩大 | medium |
| N 争议解决 | N1 | 排除劳动仲裁或诉讼权利 | high |
| N 争议解决 | N2 | 争议管辖约定违法 | medium |
| N 争议解决 | N3 | 举证责任转嫁劳动者 | medium |
| O 其他违法与不当条款 | O1 | 扣押证件、收取押金或要求担保 | high |
| O 其他违法与不当条款 | O2 | 要求劳动者放弃法定权利 | high |
| O 其他违法与不当条款 | O3 | 空白合同或阴阳合同 | high |
| O 其他违法与不当条款 | O4 | 侵犯隐私或人格权 | medium |

等级分布：high 30 个、medium 16 个、low 3 个，合计 49 个风险类型。每个类型在 `config/taxonomy.yaml` 中都带 `level`（high / medium / low）、`criteria`（判定要点）和 `law_refs`（法条依据），完整判定标准以该文件为准。标签判为无风险时使用 `NONE`。

> 与 CUAD 的关系：CUAD 的 41 类是英文商事合同维度，只有竞业限制、保密、排他等少数类别可参考。中文体系必须按《劳动合同法》重构，不能直接照搬 41 类。

## 4. 流水线执行

### 4.0 安装与配置

```powershell
cd chinese_dataset_setup
pip install -r requirements.txt
```

设置 API Key（三模型统一走火山方舟，共用一个 Key）：

```powershell
# 方式一：写入同目录 .env（代码会自动读取，且不会覆盖已有环境变量）
# .env 内容：ARK_API_KEY=your-key
# 方式二：当前终端临时设置
$env:ARK_API_KEY="..."
```

`.env` 只保存在本地，不要提交到版本库。模型名与角色分工在 `config/pipeline.yaml` 中修改，切换模型不需要改代码。

### 4.1 数据准备与抽样

```powershell
python src/s1_build_pool.py --sample-size 200
```

- 读取 `data/raw/`，支持 `.json`（对象数组）、`.jsonl`、`.txt`（一文件一份合同）；
- 按「第X条 / 一、 / 1.」等序号切分条款，过滤标题行与过短片段；
- TF-IDF 字符 n-gram + KMeans 聚类，按簇比例分层抽样，减少重复条款的标注浪费；
- 输出 `data/processed/clauses.jsonl`、`data/sampled/sampled.jsonl`。

当前 `data/raw/seed_contracts.json` 是 12 份**合成的种子合同**，仅用于跑通流程。真实数据请补充：

- 人社部门发布的劳动合同示范文本；
- 公开裁判文书中的劳动合同条款摘录（注意合规与脱敏）；
- 企业公开合同模板 / 招聘平台公开样本（注意授权）；
- 自有脱敏合同。**不要把真实姓名、身份证号、联系方式上传给第三方 API。**

### 4.2 主力模型批量标注

```powershell
# 先小批试跑，确认提示词与输出格式
python src/s2_annotate.py --limit 50
# 确认后再跑全量
python src/s2_annotate.py
```

- 支持断点续跑：已标注的 `clause_id` 会自动跳过；
- 逐条校验：风险类型是否在体系内、证据是否逐字出现在原文、置信度范围；
- 输出 `data/annotated/annotated.jsonl`，保留 `raw_response` 便于审计。

### 4.3 交叉复核

```powershell
python src/s3_cross_verify.py --sample 100
```

用另一个厂商的模型独立重判，输出类别一致率、二分类一致率、Cohen's Kappa 与不一致清单 `disagreements.jsonl`。不一致样本优先交人工仲裁，人工结论回填后可替换模型标签。

### 4.4 生成式数据增强

```powershell
python src/s4_augment.py --per-risk 2 --negatives 20
```

按「行业 × 合同类型 × 目标风险类型」组合生成合成合同，同时生成全合规负样本，缓解长尾风险与类别不平衡。输出 `data/augmented/augmented.jsonl`。

**合成数据只能进入训练集和验证集，不能进入测试集。**

### 4.5 构建训练数据

```powershell
python src/s5_build_dataset.py --include-augmented
```

- 统一字段、按文本去重（主力标注优先于合成数据）；
- 按 `doc_id` 切分，避免同一合同的条款跨集合泄漏；
- 输出 `data/final/{train,dev,test}.jsonl` 与 `dataset_stats.json`。

每条样本字段：

```json
{
  "clause_id": "seed_001-C002",
  "doc_id": "seed_001",
  "text": "试用期六个月……",
  "label": 1,
  "risk_type": "B1",
  "risk_level": "high",
  "category": "B",
  "law_refs": ["第19条"],
  "origin": "llm_annotated",
  "industry": "互联网"
}
```

`text + label` 可直接用于 L1 二分类微调；`risk_type / risk_level / law_refs` 供 L3 提示词与 L4 验证使用。

### 4.6 标注可靠性验证（alt-test）

```powershell
python src/s6_alt_test.py export --n 50
# 由 3 名标注员独立填写 data/alt_test/human_sheet.csv 的 annotator_1/2/3 列
python src/s6_alt_test.py report
```

输出：

- 人类三标注员的 Fleiss' Kappa；
- 人类两两 Cohen's Kappa；
- LLM 与人类多数投票的准确率、Cohen's Kappa；
- 置换检验 p 值（5000 次），回答「LLM 一致性是否显著高于随机」。

建议在**全量标注之前**先做一次 50 条 alt-test：若 Kappa 低于 0.4，应先修提示词或调整标签粒度，再投入全量成本。

## 5. 大模型选用建议

当前统一走火山方舟（ARK）OpenAI 兼容接口，三个模型共用一个 `ARK_API_KEY`，角色分工如下：

| 模型 | 配置名 | 当前角色 | 特点 | 注意事项 |
|---|---|---|---|---|
| DeepSeek V4.1 Flash Economy | `ark_deepseek` | **主力批量标注** | 法条比对与推理能力强、结构化输出稳定、单位成本低 | 已设为 temperature 0，保证标注稳定 |
| Doubao Seed 2.1 Lite | `ark_doubao` | **交叉复核 / 仲裁** | 中文合同语义理解好、响应快、成本低 | 与主力同为 ARK，属同供应商不同模型，独立性弱于跨厂商 |
| Kimi K3.1 Pro | `ark_kimi` | 备选主力 / 生成增强 / 长合同 | 长上下文与生成质量好 | 该模型只接受 `temperature=1`，已在配置中固定 |

推荐组合（即当前配置）：

- **主力标注**：`ark_deepseek`——temperature 0，追求稳定性；
- **交叉复核**：`ark_doubao`——不同模型族，可发现部分系统性偏差；
- **生成增强**：`ark_kimi`——temperature 1 提升文本多样性；
- **长合同整读**：`ark_kimi`，仅用于 Demo 或整份合同场景。

选型流程建议：先用同一批 50 条条款横评三个模型，比较「JSON 合法率、与人工一致率、平均耗时、单条成本」，再确定主力与复核模型。

> 独立性提示：三个模型都在 ARK 上，交叉复核只能覆盖「模型族差异」，不能覆盖「供应商级同源偏差」。若条件允许，建议复核环节接入一个非 ARK 的模型（如 DeepSeek 官方 API、Qwen 或 Kimi 官方 API）。

## 6. 质量保障要点

1. **先验证再全量**：50 条 alt-test + 人工抽检，确认提示词稳定后再跑全量。
2. **双层复核**：高置信度（≥0.85）且两模型一致的样本可直接入库；不一致或低置信度样本必须人工仲裁。
3. **高风险类别全查**：`high` 等级的风险类型（试用期、社保、竞业、解除等）建议人工全量复核。
4. **测试集只用真实/人工数据**：合成数据与 LLM 标注数据不进入测试集，避免评估虚高。
5. **按风险来源分组评估**：把测试集分为「写作模式型」（单方变更、责任免除、竞业过宽）与「法定要件型」（试用期超限、不缴社保、违约金违法），分别报告指标——这能直接回答「英文→中文迁移到底适应多少」。
6. **合规**：调用第三方 API 前脱敏，不上传真实个人信息；合成数据不得被误当作真实合同使用。

## 7. 与项目现有资产的衔接

- `data/final/train.jsonl` 的 `text + label` → L1：用 `chinese-roberta-wwm-ext` + LoRA 微调，或先用现有 `roberta_cuad_final` 做热启动后在中文数据上校准；
- `risk_type / law_refs` → L3：作为提示词中的候选风险清单与法条约束；
- `law_refs` 与根目录 `law_chunks.txt`（127 条《劳动合同法》文本块）可进一步建立「法条编号 ↔ 向量 id」映射，让 L2 检索结果与标注依据对齐；
- `risk_level` → L4：高风险结论优先送 NLI 验证，低风险可抽样验证。

## 8. 已知限制

- `data/raw/seed_contracts.json` 为合成种子，只验证流程，不代表真实分布；
- LLM 标注存在系统性偏差（倾向宽容或倾向报警），必须经过 alt-test 与人工抽检；
- 49 个风险类型存在长尾，部分类型样本可能不足，后续可考虑合并低频类型或改为层级分类；
- 各厂商模型名、限流与计费会变化，以控制台为准；
- 本目录只产出数据，不包含模型训练代码。
