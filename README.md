# IntentDisambigRL · 开放域问答中的意图识别与澄清

用户问 “When did the Giants win the championship?” 时，系统需要先判断用户指的是哪支球队、哪项赛事。这个项目把是否追问与如何回答分开评估，分别测量漏掉歧义、误触发追问及答案命中情况。

```mermaid
flowchart LR
    Q[用户问题] --> F[冻结的 Qwen3-0.6B]
    F --> C[逻辑回归分类器]
    C -->|问题清晰| A[结合检索摘要回答]
    C -->|存在歧义| B[生成澄清问题]
```

## 一分钟检查结果

使用 Python 3.10 或更高版本即可运行。该命令从汇总表重算平衡准确率，并交叉核对分类器、路由与生成器的统计结果，无需 GPU 或联网。

```bash
python verify.py
```

## 歧义识别

AmbigQA 测试集包含 500 道有歧义问题与 538 道清晰问题。冻结 Qwen3-0.6B，拼接第 18 层末位词元与有效词元均值向量，训练逻辑回归分类头。在训练集做分层五折交叉验证，用验证集选择保守阈值。

| 方法 | 歧义召回率 | 清晰题误追问率 | 平衡准确率 |
| --- | ---: | ---: | ---: |
| SFT | 30.60% | **20.07%** | 55.26% |
| TF-IDF | 55.20% | 34.94% | 60.13% |
| Qwen3 分类头 | **61.00%** | 33.09% | **63.96%** |
| Qwen3 保守阈值 | 36.60% | 21.38% | 57.61% |

平衡准确率是歧义召回率与清晰题正确识别率的平均值。默认分类头找出了更多歧义，但也多打断了 70 道清晰问题。若业务优先减少打断，可以使用保守阈值。[分类结果](E6_classifier/results/metrics.csv) · [逐阶段路由统计](E8_routing/results/metrics.csv)

## 检索与生成

固定分类器，在 538 道清晰问题中，Qwen3-1.7B 直接命中 66 道，引入检索摘要后命中 140 道，改用 Qwen3.5-4B 后命中 **178 道**。这里按答案文本是否出现计分，分母包括被误判为需追问的问题。换模型后完全匹配数由 111 降至 59，说明较长回答需要单独核验。[生成器对照](E12_backbone/results/metrics.json)

| 实验 | 关注点 |
| --- | --- |
| [E6](E6_classifier/) · [E7](E7_evidence/) · [E8](E8_routing/) | 独立分类器、检索证据与问答路由 |
| [E9–E11](E9_route_sft/) · [E12](E12_backbone/) | 微调、检索摘要和生成模型对照 |
| [E13](E13_clarify/) · [E14](E14_dpo/) | 澄清专项 LoRA 与 110 组偏好样本的 DPO 实验 |
| [E15](E15_best_of_4/) · [E16](E16_dimensions/) | 四候选重排与缺失信息识别。验证结果未支持替换 E12 单次生成 |

## SFT 与 GRPO

[数据转换](code/prepare_data.py) 从 raw/data/ 读取 AmbigQA 训练样本和 SFT 对话，从 raw/eval/dataset/ 读取评测子集。脚本检查提示词一致性，并将生成的表写入 data/。[平衡采样](code/prepare_balanced.py) 按问题标识和题面排除重叠样本。

训练环境使用带有 [配套补丁](patches/) 的 verl 0.6.0、PyTorch 2.7.1、Transformers 4.57.1、vLLM 0.10.0 和 PEFT 0.17.1。训练前需准备数据与模型，并为语义评审配置 OpenAI 兼容服务，评审请求可能产生费用。JUDGE_API_KEY_FILE 指向本地凭据文件，JUDGE_API_BASE 和 JUDGE_MODEL 控制服务及模型。

    python code/prepare_data.py
    python code/prepare_balanced.py
    EXP=sft-1.7b bash code/run_sft.sh
    # 将 SFT_CHECKPOINT 设置为上一步选定的 global_step_N 目录。
    python code/merge_lora.py --ckpt "$SFT_CHECKPOINT" --base "$HOME/models/Qwen3-1.7B" --out "$HOME/models/Qwen3-1.7B-ida-sft"
    EXP=balanced TRAIN=data/train_bal.parquet REWARD=disambig_reward_v2.py bash code/run_rl.sh

SFT 结束后先合并适配器，并将 MODEL 设为合并后的模型路径，再启动 GRPO。[批量奖励](code/disambig_reward.py) 评估输出格式、歧义判断、解释覆盖率和追问有效性。[可选约束](code/disambig_reward_v2.py) 支持拒绝未闭合的推理段，并对直接回答的正确性评分。运行 python code/test_reward_batch.py 可用模拟评审测试两条分支，无需网络。评审提示、模型和版本会影响打分，历史实验表用于对照。

## 独立训练分类器

在 Python 3.11 或 3.12 环境安装 requirements.txt。特征抽取与预测另需 PyTorch 和 Transformers，实验使用 2.7.1 和 4.57.1。将本地 Qwen3-0.6B 模型放在 ~/models/Qwen3-0.6B。

[数据准备脚本](code/prepare_data.py) 和 [平衡采样脚本](code/prepare_balanced.py) 用于生成数据。也可以直接准备 data/train_bal.parquet、data/val200.parquet 和 data/test_full.parquet。每行的 extra_info 需提供唯一 id、question 和 type，取值为 multipleQAs 或 singleAnswer。三个集合的题面和标识不能重叠。

```bash
python -m pip install -r requirements.txt
python E6_classifier/features.py --data data --output cache/qwen.npz
python E6_classifier/evaluate.py --standalone --root . --cache cache/qwen.npz --out outputs/probe
python E6_classifier/predict.py --probe outputs/probe/probe.npz "When did the Giants win?"
```

独立模式不依赖早期生成日志。完整配对评测依赖 val_gen/ 中的模型输出。后续生成实验另需检索缓存、模型和适配器，Qwen3.5 使用单独的 Transformers 5.5.4 环境。仓库保留汇总指标，未发布原始问题集、生成日志和权重。
