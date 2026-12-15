#!/usr/bin/env bash
# Single-GPU LoRA training with held-out validation.
# Usage:  RUN_NAME=<name> [MODEL=..] [STEPS=..] [BS=..] [N=..] bash run_rl.sh [extra hydra overrides]
set -x
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
WORK_DIR=$(cd "$CODE_DIR/.." && pwd)
MODEL=${MODEL:-$HOME/models/Qwen3-1.7B-ida-sft}
RUN_NAME=${RUN_NAME:-${EXP:-}}
RUN_NAME=${RUN_NAME:?set RUN_NAME}
STEPS=${STEPS:-100}
BS=${BS:-16}
N=${N:-8}
RESP=${RESP:-4096}
TOK=${TOK:-6144}         # token budget per micro-batch (prompt ~960 + response <= 4096)
LR=${LR:-1e-5}
KL=${KL:-1e-4}
LORA=${LORA:-64}
TRAIN=${TRAIN:-data/train.parquet}   # data/train_bal.parquet = 50/50 ambiguous/clear (prepare_balanced.py)
VAL=${VAL:-data/val200.parquet}
TEST_FREQ=${TEST_FREQ:-25}
VAL_BEFORE=${VAL_BEFORE:-True}
REWARD=${REWARD:-disambig_reward.py}
# KV cache: with the actor's fp32 weights resident, GPU_UTIL 0.45 leaves room for only ~14 concurrent 4.5k-token
# sequences (Qwen3-1.7B: ~114 KB KV per token) -> slow rollout. Offload actor params during rollout and give vLLM 0.6.
GPU_UTIL=${GPU_UTIL:-0.6}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}
# CUDA graphs: eager decode of a 1.7B model is kernel-launch bound (step-1 generation 330 s eager, 128 x ~1.2k tokens)
EAGER=${EAGER:-False}

export HYDRA_FULL_ERROR=1
export VLLM_USE_V1=1
export TOKENIZERS_PARALLELISM=false
export TENSORBOARD_DIR=$WORK_DIR/tb/$RUN_NAME
export JUDGE_CACHE_PATH=${JUDGE_CACHE_PATH:-$WORK_DIR/cache/judge.sqlite}
export JUDGE_API_KEY_FILE=${JUDGE_API_KEY_FILE:-$HOME/.secrets/deepseek_key}
export JUDGE_MODEL=${JUDGE_MODEL:-deepseek-flash}
export RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms:-0}
( while true; do echo "$(date +%T) $(free -m | awk '/Mem:/{printf "used=%dM avail=%dM", $3, $7}')"; sleep 30; done ) > $WORK_DIR/mem_$RUN_NAME.log 2>&1 &
MEM_PID=$!
trap "kill $MEM_PID 2>/dev/null" EXIT

ray stop --force 2>/dev/null
cd $WORK_DIR
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files=$WORK_DIR/$TRAIN \
    data.val_files=$WORK_DIR/$VAL \
    data.prompt_key=prompt \
    data.train_batch_size=$BS \
    data.max_prompt_length=1280 \
    data.max_response_length=$RESP \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=True \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.model.lora_rank=$LORA \
    actor_rollout_ref.model.lora_alpha=$LORA \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$BS \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$TOK \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_UTIL \
    actor_rollout_ref.rollout.enforce_eager=$EAGER \
    actor_rollout_ref.rollout.n=$N \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$TOK \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$TOK \
    reward_model.reward_manager=batch \
    custom_reward_function.path=$CODE_DIR/$REWARD \
    custom_reward_function.name=compute_score_batch \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=IntentDisambigRL-local \
    trainer.experiment_name=$RUN_NAME \
    trainer.default_local_dir=$HOME/ckpts/ida/$RUN_NAME \
    trainer.rollout_data_dir=$WORK_DIR/rollouts/$RUN_NAME \
    trainer.validation_data_dir=$WORK_DIR/val_gen/$RUN_NAME \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.max_actor_ckpt_to_keep=null \
    trainer.test_freq=$TEST_FREQ \
    trainer.val_before_train=$VAL_BEFORE \
    trainer.resume_mode=auto \
    trainer.total_training_steps=$STEPS \
    trainer.total_epochs=1 "$@"
