# AGENTS.md

本目录是「基于 NIL 与 RAG 的劳动合同风险识别方法研究」的**模型资产与集成工作区**，目前只包含训练/构建好的模型产物，尚无业务代码。后续代码在此目录新建，按 L1–L4 四层流水线组织。

## 项目架构（四层流水线）

| 层级 | 职责 | 关键产物 | 状态 |
|---|---|---|---|
| L1 | RoBERTa + LoRA 二分类风险初筛（`0`=正常，`1`=风险） | `roberta_cuad_final/`、`roberta-base-local/` | 已完成 |
| L2 | RAG 稠密向量检索，召回相关法条 | `law_faiss.index`、`law_chunks.txt` | 已完成 |
| L3 | Prompt 工程：拼接条款与检索结果，调用 LLM（如 DeepSeek）出结论 | 待开发 | TODO |
| L4 | NLI 事实验证，过滤 LLM 幻觉，输出风险报告 | 待开发 | TODO |

完整的加载与调用示例代码见 [交接说明(1).txt](./交接说明(1).txt)，不要在此重复抄写；以该文件为接入权威参考。

## 环境依赖

`torch`、`transformers`、`peft`、`sentence-transformers`、`faiss-cpu`（适配器由 PEFT 0.21.2 保存，注意版本兼容）。当前没有 `requirements.txt`，新增依赖时请创建并锁定版本。

`roberta-base-local/`（475MB）已被 `.gitignore` 排除，克隆仓库后需自行从 HuggingFace 下载 `roberta-base` 放入根目录，或从离线环境拷贝；`roberta_cuad_final/`、`law_faiss.index`、`law_chunks.txt` 与 `cuad_data/` 均已入库。

## 关键约定与易踩坑点（务必遵守）

1. **基础模型路径已失效，必须显式指向本地目录**：`roberta_cuad_final/adapter_config.json` 中的 `base_model_name_or_path` 曾是旧机器的绝对路径，本机不存在（现已改为相对路径 `./roberta-base-local`，但加载时仍需显式传入 base 模型）。加载顺序固定为：先从 `./roberta-base-local` 加载 `AutoModelForSequenceClassification`（`num_labels=2`），再用 `PeftModel.from_pretrained(base, "./roberta_cuad_final")` 挂接 LoRA；不要直接用 HF 在线 id `"roberta-base"`，本工作区按离线使用设计。
2. **LoRA 配置事实**：`task_type=SEQ_CLS`，`r=8`，`lora_alpha=32`，`target_modules=["query","value"]`，`classifier`/`score` 已作为全量模块保存在适配器中，无需自行重建分类头。
3. **L1 推理**：tokenizer 截断 `max_length=256`，`torch.no_grad()` 下取 `argmax`，标签语义 `0` 正常 / `1` 风险。
4. **L2 向量化模型固定为 `BAAI/bge-small-zh-v1.5`**，向量须 `.astype('float32')`；换用其他 embedder 会导致索引语义空间不匹配，必须重建索引。
5. **索引与文本严格一一对应**：`law_faiss.index` 含 127 个向量，`law_chunks.txt` 共 127 行，行号即向量 id，顺序永远不得重排或增删；若改动法条文本，必须同步重建索引。检索结果需防御 `idx == -1` 和越界（`idx < len(chunks)`）后再取文本。
6. 所有文本文件读写统一 **UTF-8 编码**；路径一律使用相对工作区根目录的相对路径，不要硬编码个人绝对路径。
7. `roberta-base-local/`、`roberta_cuad_final/` 中的权重与 `*.index` 为二进制大文件，只读取、不修改、不复制副本；新增代码与脚本放在工作区根目录或按层级新建的源码目录中。
8. `.screenshots/` 为预览工具生成的目录，与业务逻辑无关，不要在代码中依赖它。

## 开发要求

- 新模块按 `L1_` / `L2_` / `L3_` / `L4_` 前缀或同名子目录组织，层间只通过明确的函数接口传递数据（L1 输出标签 → L2 输出 `retrieved_laws` → L3 输出结论 → L4 输出验证后的报告）。
- 每完成一层，提供可独立运行的最小推理脚本并附一条可复现的示例输入；目前无测试框架，验证以端到端脚本跑通为准。
- 涉及模型下载、数据集或外部 API key 时，不要把密钥写进代码，使用环境变量并在文档中说明。
