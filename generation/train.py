"""Response-only LoRA SFT, with atomic per-epoch snapshots and restart support."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from peft import LoraConfig, PeftModel, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from data import MODEL, RUN, prompt, training


def tokenize(tokenizer, filtered):
    result = []
    counts = Counter()
    for q, route, text, source in training(filtered):
        x = tokenizer.encode(prompt(tokenizer, q, route), add_special_tokens=False)
        if route == "clarify":
            text = text.removeprefix("Do you mean")
        y = tokenizer.encode(text + f"\n</{route}>", add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(x) + len(y) > 160 or len(y) > (48 if route == "clarify" else 32):
            continue
        result.append((x + y, len(x)))
        counts[source + "/" + route] += 1
    print("Training rows", len(result), dict(counts))
    return result, counts


def make_batch(items, pad):
    width = max(len(x) for x, _ in items)
    tokens = torch.full((len(items), width), pad, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    for i, (x, start) in enumerate(items):
        tokens[i, :len(x)] = torch.tensor(x)
        labels[i, start:len(x)] = tokens[i, start:len(x)]
    return dict(input_ids=tokens.cuda(), attention_mask=tokens.ne(pad).long().cuda(), labels=labels.cuda())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--filtered", action="store_true", help="Filtered clarification-only examples")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    # Leave room for the desktop and avoid WSL spilling allocator caches into shared RAM.
    torch.cuda.set_per_process_memory_fraction(0.80)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows, counts = tokenize(tokenizer, args.filtered)
    config = dict(batch=args.batch, epochs=args.epochs, counts=dict(counts), seed=42,
                  rank=16, alpha=32, lr=8e-5, model=str(MODEL))
    if args.filtered:
        config.update(filtered=True, lr=4e-5)
    config_path = args.out / "config.json"
    snapshots = sorted(args.out.glob("epoch-*/trainer.pt"), key=lambda p: int(p.parent.name.split("-")[1]))
    if snapshots and json.loads(config_path.read_text()) != config:
        raise ValueError("Use another run directory when changing training settings")
    config_path.write_text(json.dumps(config, indent=2))
    start_epoch = len(snapshots)
    if start_epoch == args.epochs:
        print("All epochs saved")
        return
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True,
                                                attn_implementation="sdpa").cuda()
    base.config.use_cache = False
    if snapshots:
        model = PeftModel.from_pretrained(base, snapshots[-1].parent, is_trainable=True)
    else:
        lora = LoraConfig(r=config["rank"], lora_alpha=config["alpha"], lora_dropout=0.05,
                          target_modules="all-linear", task_type="CAUSAL_LM")
        model = get_peft_model(base, lora)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["lr"], fused=True)
    steps = math.ceil(len(rows) / args.batch)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, steps // 8), steps * args.epochs)
    if snapshots:
        state = torch.load(snapshots[-1], map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
    model.train()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        order = rows.copy()
        random.Random(42 + epoch).shuffle(order)
        total, start = 0.0, time.monotonic()
        for i, offset in enumerate(range(0, len(order), args.batch), 1):
            batch = make_batch(order[offset:offset + args.batch], tokenizer.pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += loss.item()
            if i == 1 or i % 25 == 0 or i == steps:
                print(f"epoch={epoch} step={i}/{steps} loss={loss.item():.4f} mean={total/i:.4f} "
                      f"grad={norm.item():.3f} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB "
                      f"elapsed={time.monotonic()-start:.1f}s")
        stage = args.out / f".stage-{epoch}"
        model.save_pretrained(stage)
        torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), stage / "trainer.pt")
        stage.rename(args.out / f"epoch-{epoch}")
        print(f"Saved epoch {epoch}")


if __name__ == "__main__":
    main()
