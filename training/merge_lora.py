"""Merge a LoRA SFT checkpoint (verl fsdp_sft_trainer, 1 GPU) into its base model -> plain HF model for RL init.

  python merge_lora.py --ckpt ~/ckpts/ida/sft-1.7b/global_step_N --base ~/models/Qwen3-1.7B \
                       --out ~/models/Qwen3-1.7B-ida-sft --rank 64 --alpha 64

Silent-failure guards (load_state_dict(strict=False) happily loads NOTHING if key names differ):
  - every LoRA tensor in the checkpoint must match a parameter of the PEFT model
  - every LoRA parameter of the PEFT model must be filled from the checkpoint
  - after merging, the weights must actually differ from the base model
"""
import argparse
import glob
import os
import shutil

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def to_plain(t):
    if hasattr(t, "full_tensor"):  # DTensor (FSDP2)
        t = t.full_tensor()
    return t.detach().to("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    args = ap.parse_args()

    hf_file = os.path.join(args.ckpt, "huggingface", "model.safetensors")
    shards = sorted(glob.glob(os.path.join(args.ckpt, "model_world_size_*_rank_*.pt")))
    if os.path.exists(hf_file):
        # verl saves checkpoint.save_contents=["hf_model"]: an UNMERGED PEFT state dict
        # (base_layer weights + lora_A/lora_B), in bf16
        from safetensors.torch import load_file
        sd = load_file(hf_file)
    else:
        assert len(shards) == 1, f"expected hf_model or a single-GPU sharded checkpoint in {args.ckpt}"
        sd = torch.load(shards[0], map_location="cpu", weights_only=False)
    sd = {k.replace("_fsdp_wrapped_module.", ""): to_plain(v) for k, v in sd.items()}
    lora_sd = {k: v.float() for k, v in sd.items() if "lora_" in k}
    print(f"checkpoint: {len(sd)} tensors, {len(lora_sd)} LoRA tensors; sample key: {next(iter(lora_sd))}")

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    ref = {k: v.clone() for k, v in base.state_dict().items() if k.endswith("q_proj.weight")}
    # LoRA SFT must have left the base weights untouched
    for k, v in ref.items():
        saved = sd.get("base_model.model." + k.replace(".weight", ".base_layer.weight"))
        if saved is not None:
            assert torch.equal(saved.to(torch.bfloat16), v.to(torch.bfloat16)), f"base weight changed: {k}"
    print("base_layer weights identical to the original model (frozen as expected)")
    peft_model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=args.alpha, target_modules="all-linear",
                                                 lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    model_lora_keys = {k for k in peft_model.state_dict() if "lora_" in k}
    unknown = set(lora_sd) - model_lora_keys
    missing = model_lora_keys - set(lora_sd)
    assert not unknown, f"{len(unknown)} checkpoint LoRA keys have no match, e.g. {sorted(unknown)[:3]}"
    assert not missing, f"{len(missing)} model LoRA params not in checkpoint, e.g. {sorted(missing)[:3]}"
    peft_model.load_state_dict(lora_sd, strict=False)
    b_norm = sum(float(v.float().norm()) for k, v in lora_sd.items() if "lora_B" in k)
    print(f"loaded {len(lora_sd)} LoRA tensors, sum|B| = {b_norm:.3f} (0 would mean an untrained adapter)")

    merged = peft_model.merge_and_unload()
    delta = max(float((merged.state_dict()[k] - v).abs().max()) for k, v in ref.items())
    print(f"max |merged - base| over q_proj weights: {delta:.3e}")
    assert delta > 0, "merge changed nothing"

    merged.to(torch.bfloat16).save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    gen_cfg = os.path.join(args.base, "generation_config.json")
    if os.path.exists(gen_cfg):
        shutil.copy(gen_cfg, args.out)
    print(f"saved merged model to {args.out}")


if __name__ == "__main__":
    main()
