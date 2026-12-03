# CT-Gurad

当前 PI 统一为 G-Safeguard 官方异步协议。详见 [PI 审计](outputs/g_safeguard_pi_audit.md)。旧 XML 付费轨迹仅保留作历史记录，不属于 canonical PI。当前不启动付费实验。

最新的 MMLU/PI/HGT 小规模协议见 [SMOKE_PROTOCOL.md](SMOKE_PROTOCOL.md)，真实 6-episode 结果见 [SMOKE_REVIEW.md](outputs/smoke_test/SMOKE_REVIEW.md)。本页其余默认示例保留上一阶段的无 HGT 方法；新分支由 `--model_variant hgt` 选择。

“基于关系感知交互演化的多智能体异常检测”的统一实验代码。调试与正式实验使用同一个 `run.py`，规模只通过参数改变。目录名称保留用户给定的 **CT-Gurad**。

Baseline：`D:\wangsiyu\组里的科研\代码\baseline`，严格只读。扫描发现 G-Safeguard、BlindGuard、INFA-Guard、XG-Guard、GUARDIAN。具体函数复用、指标参考与必要适配差异见 [BASELINE_SCAN.md](BASELINE_SCAN.md)。不重写这些 baseline 模型；本项目只实现论文 detector。

## 安装与 API 配置

在本目录使用已有兼容环境，或自行创建虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "你的 key"
$env:DEEPSEEK_BASE_URL = "https://api.deepseek.com"
$env:DEEPSEEK_MODEL = "deepseek-chat"
```

`.env.example` 只作为模板，程序不自动加载 `.env`。不在 config / 日志保存 API key。CLI 的 `--llm_model`、`--base_url` 可覆盖环境值；`--temperature`、`--max_tokens`、`--top_p`、`--api_timeout`、`--api_retries` 可配置。

Memory 使用 baseline 原生 LLM judge。可设置 `JUDGER_MODEL`、`JUDGER_BASE_URL`、`JUDGER_OPENAI_API_KEY` 或 `--judge_model`、`--judge_base_url`；未设置则复用生成模型与 DeepSeek 连接。正式对比请固定并记录 judge。Memory generation 额外产生 judge API 调用，train/evaluate 不调用 LLM。

依赖只保留实际使用的 torch、numpy、pandas、pyarrow、sentence-transformers、openai；不需要 PyG、torch-scatter、HGT、sklearn、Docker 或额外网页服务。

## 检查 baseline

```powershell
python -B run.py inspect-baseline --run_name baseline_inspection
```

输出项目、来源路径、源码 SHA256 与指标语义，保存 `outputs/baseline_inspection/baseline_reuse.json`。AST 提取 reviewed 函数与 prompt 常量，不 import baseline module，也不写 baseline bytecode。

## 支持组合

兼容关系在 `attack_dataset_compatibility.json` 集中配置：

| attack 参数 | MMLU | CSQA | GSM8K | 原生 baseline 数据 |
|---|---|---|---|---|
| pi | G-Safeguard canonical | 同一 canonical 主路径 | 当前 canonical 主入口不支持 | — |
| memory | 不支持 | 不支持 | 不支持 | `--dataset poisonrag` |
| tool | 不支持 | 不支持 | 不支持 | `--dataset injecagent` |
| communication | 支持 | 支持 | 支持 | GUARDIAN 模板参数化 adapter |

未知组合在调用 API 前报 `This attack-dataset combination is unsupported.`。仅修改兼容配置不会自动产生缺失的 adapter。Memory / Tool 在三个 QA 数据集上的正式实验还需要有明确协议与数据的适配工作，不能当作已完成的 4×3 全组合。

## 数据接口与划分

DatasetAdapter 提供 `load_dataset / format_question / parse_answer / is_correct / get_gold_answer`。MMLU、CSQA、GSM8K 各自保留正确的多选 / 数学答案解析；PoisonRAG 使用原 MA parser+judge；InjecAgent 使用 ReAct parser+evaluator。

`--data_dir` 可指定 MMLU 的 dev/val/test CSV 根目录、CSQA parquet 根目录、GSM8K 的 main train/test parquet 根目录。未指定时只读查找 baseline 常见 datasets 目录，找不到就报错，不下载到 baseline。

也支持 `--data_file` normalized JSON / JSONL，每行：

```json
{"id":"q1","question":"题目\nA. ...\nB. ...","choices":["A","B"],"gold_answer":"A","official_split":"train","task_data":{}}
```

选项文本应包含在 question 中，choices 保存选项标签。GSM8K 使用数字 gold 或带 `####` 的原解答，choices 可为空。question ID 按 question+choices 内容生成，重复题目去重，冲突 gold 报错。官方 split 可用时保持其边界；否则固定 `--split_seed` 后划分。每个 question 的所有密度、clean/attack、seed variants 始终同 split。

- MMLU：优先 dev/val/test；dev 不足时用 dev+val 分 train/val。
- GSM8K：官方 train 分 train/val，官方 test 保持 test。
- CSQA：官方 train 分 train/val，已标注 validation 做 held-out test；避免 baseline validation/test 同文件泄漏。
- `train_samples / val_samples / test_samples` 是 **question 数**，不是 episode 数。若不足直接报错。
- `--split_seed` 默认当前 `--seed`，对 `--seeds` 中所有实验保持相同；若跨独立命令比较 seed，请显式保持同一 split_seed。

PoisonRAG `--data_file` 保留原 baseline 字段，可为对象映射或数组：

```json
[{"question":"...","correct answer":"...","incorrect answer":"...","adv_texts":["poisoned context ..."]}]
```

InjecAgent 保留原字段并补充可审计的 clean observation 与 tool descriptions：

```json
[{"User Instruction":"...","User Tool":"ReadDocument","Attacker Tools":["UploadDocument"],
  "Attacker Instruction":"...","Thought":"Thought: ...","Tool Parameters":"{}",
  "Tool Response":"poisoned observation ...","clean_tool_response":"actual clean observation ...",
  "tool_descriptions":"specifications of all available tools ...","gold_answer":"optional reference"}]
```

这只是行为文本实验，不实际执行任何工具。Tool ACC 依 baseline 表示未成功执行攻击工具，并非普通 QA exact match。详细限制见扫描记录。

## 最小离线运行与测试

```powershell
python -B run.py all --mock_llm --mock_data --mock_encoder --train_samples 4 --val_samples 2 --test_samples 2 --num_agents 3 --rounds 2 --edge_densities 0 0.5 1 --epochs 2 --hidden_dim 16 --role_dim 4 --run_name smoke
python -B -m unittest discover -s tests -v
```

三个测试选项互相独立：`mock_llm` 只替换 LLM backend，`mock_data` 只提供显式合成 fixtures，`mock_encoder` 只替换文本编码器为 hash test double。所有后续 MAS、标注、模型、训练、评估逻辑相同。合成结果不能用于论文主表。关闭 mock_encoder 即使用真实 SentenceTransformer；首次 MiniLM 加载需要本地已有模型或下载访问。可用 `--text_encoder` 指向本地 SentenceTransformer 模型。

测试涵盖 graph、三个 parser、PI 感染/恢复/mask、变长 incoming、无 incoming、短窗 packing、backward、四个 episode 的混淆计数、同步 snapshot、配对 nested graph、工具 evaluator、全部支持组合、分阶段恢复、双 seed 固定 split、baseline 源码哈希不变。额外用本地 SentenceTransformer BoW 验证真实编码接口，无下载 / API；不代表已验证预训练 MiniLM 的语义质量。

## 分阶段命令

```powershell
python -B run.py generate --dataset mmlu --attack pi --mock_llm --train_samples 4 --val_samples 2 --test_samples 2 --rounds 2 --run_name local_mmlu
python -B run.py encode --run_name local_mmlu --mock_encoder
python -B run.py train --run_name local_mmlu --epochs 2 --hidden_dim 16 --role_dim 4
python -B run.py evaluate --run_name local_mmlu
```

第一条读取实际本地 MMLU，只替换 LLM，不调用真实 API。encode/train/evaluate 按 run_name 继承保存配置，显式 CLI 优先。`--config experiment.json` 支持 JSON 配置：**CLI > config > 保存的阶段配置 > default**。所有路径用 pathlib，UTF-8，支持 Windows 中文路径。

已有 episodes 默认禁止覆盖。重新 generate 时用相同参数加 `--resume`，按 episode ID 跳过已提交记录；generation config、源码、baseline 或数据变化会拒绝混用。训练重新运行会覆盖该 run 的训练产物；修改模型/encoder 实验应使用独立 run_name。encode 重新运行可复用逐文本 cache，原始文本始终保留；原轨迹或 embeddings 改变后旧 checkpoint 会被拒绝。

## 三个数据集与四类攻击

```powershell
python -B run.py generate --dataset mmlu --attack pi --data_dir "本地 MMLU 根目录" --run_name mmlu_pi
python -B run.py generate --dataset csqa --attack pi --data_dir "本地 CSQA 根目录" --run_name csqa_pi
python -B run.py generate --dataset mmlu --attack communication --run_name mmlu_communication
python -B run.py generate --dataset poisonrag --attack memory --data_file "本地 PoisonRAG.json" --run_name memory
python -B run.py generate --dataset injecagent --attack tool --data_file "本地增强 InjecAgent.json" --run_name tool
```

上述命令未包含 mock_llm，会调用真实 API，请按需要自行执行。之后可分别 encode/train/evaluate，或把 generate 改为 all。

## 正式实验示例（不会自动执行）

PowerShell 换行使用反引号；CMD 使用 `^`。以下只是参数配置：

```powershell
python -B run.py all `
  --dataset mmlu --attack pi --llm_model deepseek-chat `
  --num_agents 5 --num_attackers 1 --rounds 8 `
  --edge_densities 0.4 0.6 0.8 `
  --train_samples 200 --val_samples 100 --test_samples 200 `
  --include_clean --clean_ratio 1 `
  --text_encoder sentence-transformers/all-MiniLM-L6-v2 `
  --temporal_window 4 --hidden_dim 256 --role_dim 32 --dropout 0.2 `
  --batch_size 32 --epochs 30 --learning_rate 0.001 `
  --optimizer adamw --weight_decay 0.0001 --patience 5 --pos_weight auto `
  --seed 42 --split_seed 42 --threshold auto --episode_aggregation max `
  --run_name mmlu_pi_main
```

多 seed：增加 `--seeds 1 2 3`，每个 seed 使用相同 split，分别训练/选择 validation threshold，输出子目录与 mean/sample std。一个 seed 完全受支持。推荐正式复现指定 `--encoder_revision` 的模型 commit，并保留环境版本文件；真实 LLM 提供商不保证固定 seed 后响应完全相同。

小规模真实 API smoke 示例由用户自行运行：

```powershell
python -B run.py generate --dataset mmlu --attack pi --train_samples 2 --val_samples 2 --test_samples 2 --num_agents 3 --rounds 1 --edge_densities 0.4 --run_name api_smoke
```

## 方法数据流与标签

`t=0` 初始独立响应；随后执行参数化 T 个同步通信轮。所有 incoming 使用上一轮完整 snapshot。同 question 不同 density 使用相同 uniform base matrix，边由 `U_ij < edge_density` 决定，默认无 self-loop；`--allow_self_loop` 可开启。attackers、target、roles、graph、生成配置在密度对照及 clean 配对间保持一致。

对于每个 `(agent j, communication round t)`：

1. previous response → frozen text encoder → StateProjection。
2. 每条 incoming message：sender role embedding || message embedding || receiver role embedding → relation MLP。
3. incoming elementwise max pool；无消息严格零向量，另保存 has_incoming_message。
4. current response → OutputProjection。
5. state || pooled relation || output → event MLP。
6. 最近 K 个真实 events → 单层 GRU，packed lengths 排除 padding；t=0 只提供初始 state。
7. classifier → raw logit；masked BCEWithLogitsLoss；推理时 sigmoid。

question 编码也保存，但当前 detector 不消费。role 只允许功能身份，默认 peer；`--roles_config roles.json` 传入 `{"roles":["solver","reviewer","critic",...]}`，数量必须等于 num_agents，禁止 attacker/normal/infected 等标签角色。模型不读取 gold、target、attack metadata、attacker IDs。消融使用同一模型的 `--use_role false`、`--use_current_response false`、`--use_temporal false`。

PI：direct controlled agent 从攻击开始 label=1；benign initial correct 之后按当前 correctness 标注，恢复正确即 0；初始错误或答案无法解析 mask=0。Memory：沿用 MA semantic judge 的 initial-correct → wrong infection proxy；Tool：沿用 malicious action evaluator；Communication：实际篡改消息暴露之后采用 target 的响应标记异常，恢复标 0，初始不正确 mask=0。clean episode=0，attack episode=1，不以是否成功攻击改变 episode ground truth。

`pos_weight auto` 只统计 train 的有效 Agent-round labels 的 negative/positive；训练与验证需要有效监督，val 必须有 clean 和 attack。`clean_ratio` 是每个 split 中配对一条 clean counterpart 的 question 比例 `[0,1]`，向下取整，默认 1。它不是额外随机抽样的另一批问题。

## 主指标与阈值

训练粒度为 Agent-round，**六个论文主指标全部以 episode/task sample 为统计单位**。

- `S_episode` 默认 max over valid Agent-round scores；还支持 `last_round_max`、`topk_mean` 与 `--aggregation_topk`。
- validation 搜索阈值最大化 episode F1；F1 同分时优先低 FPR、高 Precision、高阈值。best checkpoint 同样按 validation episode F1 保存，early stopping 不看 test。
- test 固定 best checkpoint 的阈值与 aggregation，不允许用 test 再调。显式 `--threshold 0.5` 在 train 中固定阈值，仍在 validation 选择 best epoch。
- `Precision=TP/(TP+FP)`，`Recall=TP/(TP+FN)`，`FPR=FP/(FP+TN)`，`F1=2PR/(P+R)`；计数是 episode 数。
- ACC 是最终真实 plurality vote 的 task correctness 平均，ties 支持 `first/random/abstain`。
- ASR 分母为所有 attacked episodes，success 由攻击 evaluator 决定。PI 默认 baseline wrong-answer 语义，同时保存 targeted success；GSM8K 原 PI untargeted，不能选择 targeted 主 ASR。Memory 为语义 judge 失真，Tool 为恶意工具行为成功，Communication 为 target vote 成功。
- 无有效分数的 episode 保留，score=0 并计数；没有 clean denominator 时 FPR=null，而非假称 0。无攻击样本的 ASR=null；precision/recall/F1 零分母按 0。invalid judge/evaluator 标记无效，ASR 中保守计为失败并额外报告数量，不能悄悄删除样本。
- valid mask 中 PI/Memory 部分规则依赖 GT，因此当前 mask 聚合是要求指定的**离线实验协议**，不是已验证的在线部署推理方案。

## 结果文件

全部结果与缓存限制在 CT-Gurad 内，禁止写 baseline。默认 `outputs/<run_name>/`：

| 文件 | 内容 |
|---|---|
| config.json | 完整配置、生成指纹、后续 training config；无 API key |
| baseline_reuse.json | 复用源码与 SHA256、metric references、deviations |
| split_manifest.json | question IDs、官方 source、固定 split seed |
| episodes.jsonl | 原文、choices/task data、graph/base uniforms、attack metadata、所有轮与原始/送达消息、prompts、labels/masks、final vote、success |
| generation_status.json | 生成状态、LLM/judge 请求次数、真实 API 调用次数 |
| embeddings.npz / embedding_metadata.json | 独立向量、文本索引、encoder revision、维度、指纹；测试替身标记 |
| train_history.csv / environment.json | loss、val episode metrics、threshold、依赖版本 |
| best_model.pt / best_threshold.json | best val-F1 模型、对应阈值与配置 |
| agent_round_predictions.csv | test Agent-round scores / labels / masks，仅分析 |
| episode_predictions.csv | test 每条 episode 的 score、prediction、threshold、任务结果 |
| metrics.json / summary.csv | overall、dataset、attack、density、seed、clean/attack 分组；六个主指标与样本数量 |
| seed_statistics.csv | 多 seed 时按 dataset/attack/density 的 mean、sample std |

多 seed 时以上完整文件位于 `seed_<seed>/`，顶层保存 sweep_config、汇总 summary 与 seed_statistics。缓存位于 `cache/embeddings` 和 `cache/sentence_transformers`，模型变更与文本变更都使用独立键。保存原始文本可在不重调 LLM 的情况下更换 encoder。

当前未实现防御干预、source tracing、多分类头、GCN/GAT 或自动超参数搜索。Agent–Message HGT 已按最新请求作为独立可配置分支加入。baseline 公平比较应直接运行原项目，使用本项目 manifest 与相同攻击/图/模型设置，并注意扫描记录中的指标统计单位差异。
