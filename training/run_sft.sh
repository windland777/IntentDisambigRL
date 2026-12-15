#!/usr/bin/env bash
# Single-GPU LoRA training with held-out validation.
# Usage: RUN_NAME=sft-1.7b [MODEL=..] [EPOCHS=3] [LR=1e-4] bash run_sft.sh
set -x
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
WORK_DIR=$(cd "$CODE_DIR/.." && pwd)
MODEL=${MODEL:-$HOME/models/Qwen3-1.7B}
RUN_NAME=${RUN_NAME:-${EXP:-}}
RUN_NAME=${RUN_NAME:?set RUN_NAME}
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-4}
LORA=${LORA:-64}
BS=${BS:-16}
export TENSORBOARD_DIR=$WORK_DIR/tb/$RUN_NAME
cd $WORK_DIR
torchrun --standalone --nnodes=1 --nproc_per_node=1 -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$WORK_DIR/data/sft_train.parquet \
    data.val_files=$WORK_DIR/data/sft_val.parquet \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.enable_thinking_key=enable_thinking \
    data.train_batch_size=$BS \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=6144 \
    data.truncation=error \
    model.partial_pretrain=$MODEL \
    model.enable_gradient_checkpointing=True \
    model.strategy=fsdp2 \
    model.lora_rank=$LORA \
    model.lora_alpha=$LORA \
    model.target_modules=all-linear \
    optim.lr=$LR \
    optim.lr_scheduler=cosine \
    optim.warmup_steps_ratio=0.05 \
    use_remove_padding=True \
    trainer.default_local_dir=$HOME/ckpts/ida/$RUN_NAME \
    trainer.project_name=IntentDisambigRL-local \
    trainer.experiment_name=$RUN_NAME \
    trainer.logger='["console","tensorboard"]' \
    trainer.total_epochs=$EPOCHS \
    trainer.save_freq=-1 \
    trainer.test_freq=50 \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 "$@"
