# IntentDisambigRL · 开放域问答与主动澄清

系统先判断问题是否需要澄清，再结合本地检索结果生成简短答案或追问。默认使用 **Qwen3-0.6B 分类器和 Qwen3.5-4B 生成器**。分类器只读问题，检索内容提供给生成器。两条路径共用模型和提示模板。

| 用户问题 | 系统动作 | 本地模型输出 |
| --- | --- | --- |
| What is the capital city of Italy? | 直接回答 | Rome |
| When did the Giants win the championship? | 确认球队 | Do you mean the San Francisco Giants (baseball) or the New York Giants (football)? |

以上两条输出由 [统一入口](ask.py) 读取 [示例检索片段](examples/evidence.json) 生成。

## 运行问答

在 Python 3.11 或 3.12 环境安装推理依赖。本地模型目录默认为 `~/models/Qwen3-0.6B` 和 `~/models/Qwen3.5-4B`。完整生成需要 CUDA，单独运行分类器可以使用 CPU。模型权重与训练数据单独配置。

```bash
python -m pip install -r requirements-inference.txt
python ask.py --evidence examples/evidence.json \
  "What is the capital city of Italy?" "When did the Giants win the championship?"
```

分类头默认读取 `outputs/probe/probe.npz`。首次使用可按下文训练，或用 `--probe` 指向已有文件。每个问题输出一行 JSON，包含歧义分数、阈值、检索片段数、决策和回复。

| 参数 | 用法 |
| --- | --- |
| `--encoder`、`--model` | 指定分类编码器和生成模型的本地目录 |
| `--route-only` | 只判断直接回答还是追问，不加载生成模型 |
| `--cautious` | 使用验证集选择的保守阈值，减少对清晰问题的打断 |
| `--evidence` | 读取按问题索引的 JSON、检索缓存 NPZ 或搜索工具的 SQLite 数据库，每题最多使用五段证据 |
| `--no-evidence` | 关闭检索。未指定来源时依次查找 cache/evidence.npz 和 cache/search.sqlite，均不存在时仅使用题面 |

## 数据、训练和推理

```mermaid
flowchart LR
    Q[用户问题] --> C[歧义分类器]
    Q --> R[本地检索]
    C --> D{需要澄清吗}
    D -->|否| A[回答提示]
    D -->|是| B[追问提示]
    A --> G[Qwen3.5-4B]
    B --> G
    R --> G
    G --> O[答案或澄清问题]
```

| 模块 | 职责 |
| --- | --- |
| [training](training/) | AmbigQA 数据清洗、类别平衡、SFT、LoRA 合并、GRPO 与批量奖励 |
| [classifier](classifier/) | 提取冻结模型特征，拟合逻辑回归分类头，按阈值判断歧义 |
| [retrieval](retrieval/) | 清理搜索摘要，按原问题建立检索缓存，支持标题特征融合 |
| [routing](routing/) | 管理两类提示和路由决策，核算漏检及误追问 |
| [generation](generation/) | 组织检索上下文、生成短答案与追问，支持按任务微调和自动评分 |
| [qa](qa/) | 整合分类、检索和批量生成，保留输入顺序 |

### 训练分类头

将 train_bal.parquet、val200.parquet 和 test_full.parquet 放入 data/。每行的 extra_info 应含唯一 id、question 和 type。类别使用 multipleQAs 或 singleAnswer。三个数据集之间按标识和题面去重。

```bash
python -m pip install -r requirements.txt
python classifier/features.py --data data --output cache/qwen_features.npz
python classifier/evaluate.py --standalone --root . --cache cache/qwen_features.npz --out outputs/probe
python ask.py --route-only "When did the Giants win the championship?"
```

编码器取前 18 层输出，拼接最后一个有效词元的隐状态与有效词元均值向量。分类头在训练集做分层五折交叉验证，保守阈值只使用验证集确定。独立训练无需生成日志。已有生成记录时，可以使用完整评分流程对齐同一题目的不同决策。

### 训练问答策略

[数据转换](training/prepare_data.py) 读取 raw/data/ 下的 AmbigQA 问题、标注和 SFT 对话，以及 raw/eval/dataset/ 下的评测子集。[平衡采样](training/prepare_balanced.py) 生成分类和策略训练共用的数据表。[标签清洗](training/prepare_clean.py) 支持按多次投票结果过滤分歧较大的样本。

在独立训练环境中使用 PyTorch 2.7.1、Transformers 4.57.1、PEFT 0.17.1、vLLM 0.10.0 和带有[配套补丁](patches/)的 verl 0.6.0。先完成 SFT，再指定 SFT_CHECKPOINT 为选定的 global_step_N 目录。

```bash
python training/prepare_data.py
python training/prepare_balanced.py
RUN_NAME=sft-1.7b bash training/run_sft.sh
python training/merge_lora.py --ckpt "$SFT_CHECKPOINT" --base "$HOME/models/Qwen3-1.7B" --out "$HOME/models/Qwen3-1.7B-ida-sft"
RUN_NAME=balanced TRAIN=data/train_bal.parquet REWARD=disambig_reward_v2.py bash training/run_rl.sh
```

[奖励函数](training/disambig_reward.py) 分别计算格式、歧义判断、解释覆盖率和追问有效性。[可选约束](training/disambig_reward_v2.py) 还可检查推理段闭合和直接回答的正确性。语义评审通过 Chat Completions 接口调用评审模型，使用付费服务时会产生费用。通过 JUDGE_API_KEY_FILE、JUDGE_API_BASE 和 JUDGE_MODEL 配置。

### 检索与生成

[缓存构建](retrieval/retrieve.py) 按题目和查询匹配本地检索记录。[生成模块](generation/data.py) 保留标题、摘要和问题，把检索文本作为证据。直接回答与澄清分开组批，输出按用户输入顺序返回。

[澄清微调](clarification/)、[偏好优化](preference/)、[候选重排](reranking/) 和 [缺失信息识别](intent_slots/) 是可选工具。偏好训练使用 110 组样本，四候选重排未稳定改善验证集表现，因此默认入口保留单次生成。

## 评测结果

AmbigQA 测试集共 1,038 题，其中 500 题存在歧义，538 题语义清晰。平衡准确率取歧义召回率与清晰题正确识别率的平均值。

| 歧义判断方法 | 歧义召回率 | 清晰题误追问率 | 平衡准确率 |
| --- | ---: | ---: | ---: |
| SFT | 30.60% | 20.07% | 55.26% |
| TF-IDF | 55.20% | 34.94% | 60.13% |
| Qwen3 分类头 | **61.00%** | 33.09% | **63.96%** |
| Qwen3 保守阈值 | 36.60% | 21.38% | 57.61% |

默认分类头比 SFT 多识别出 152 道歧义题，同时多打断了 70 道清晰问题。保守阈值将清晰题误追问率降至 21.38%。[策略训练指标](training/routing_metrics.csv) · [分类指标](classifier/results/metrics.csv) · [路由统计](routing/results/metrics.csv)

固定分类器后，538 道清晰问题的答案命中数随生成配置变化如下。

| 配置 | 命中题数 |
| --- | ---: |
| Qwen3-1.7B | 66 |
| Qwen3-1.7B 加检索摘要 | 140 |
| Qwen3.5-4B 加检索摘要 | **178** |

命中按答案文本是否出现计分，分母包含被误判为需追问的问题。换用 4B 后，完全匹配数由 111 降至 59。默认选择优先考虑答案命中，完全匹配更重要时需另行评估回答长度和措辞。[检索问答统计](generation/results/retrieved_metrics.json) · [生成器评测](qa/results/metrics.json)

## 无需模型的检查

以下命令只使用 Python 标准库，检查分类指标、路由结果、证据读取与奖励分支。

```bash
python verify.py
python training/test_reward_batch.py
python -m unittest discover -s tests
```
