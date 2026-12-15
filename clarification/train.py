"""Train top-half Qwen3.5-4B LoRA on filtered, response-only clarification examples."""
from collections import Counter
import hashlib
import json
import math
import random
import time

import torch
from peft import get_peft_model, LoraConfig
from transformers import get_cosine_schedule_with_warmup

from common import RESULTS, RUN, load_model, prompt, normalize, retrieval, task_rows, write_json, reward
from teacher import candidates


def examples(tok):
    records = json.loads((RESULTS / "teacher.json").read_text())
    expected = sorted(candidates(), key=lambda row: len(str(row)))
    if [dict(question=x["question"], refs=x["refs"]) for x in records] != expected:
        raise ValueError("Unfinished or misaligned teacher data")
    held = {normalize(q) for split in ("val200", "test_full") for q, _, _ in task_rows(split)}
    cache = retrieval()
    counts = Counter()
    rows = []
    manifest = []
    for row in records:
        q, t = row["question"], row["text"]
        if not row["accept"] or not reward(q, t, row["refs"]) or counts[normalize(t)] >= 2:
            continue
        if normalize(q) in held:
            raise ValueError("Overlapping question")
        docs = [(title, snippet[:100]) for title, snippet in cache.get(q, [])[:2]]
        x = tok.encode(prompt(tok, q, "clarify", docs), add_special_tokens=False)
        y = tok.encode(t.removeprefix("Do you mean") + "\n</clarify>", add_special_tokens=False)
        y.append(tok.eos_token_id)
        if len(x) + len(y) > 256 or len(y) > 48:
            continue
        counts[normalize(t)] += 1
        rows.append((x + y, len(x)))
        manifest.append(dict(question=q, text=t, documents=len(docs)))
    if len(rows) < 100:
        raise ValueError("Insufficient supervision")
    write_json(RESULTS / "train.json", manifest)
    return rows, sum(bool(r["documents"]) for r in manifest)


def make_batch(items, pad):
    ids, labels, masks = [], [], []
    width = max(len(x) for x, _ in items)
    for x, start in items:
        extra = width - len(x)
        ids.append(x + [pad] * extra)
        labels.append([-100] * start + x[start:] + [-100] * extra)
        masks.append([1] * len(x) + [0] * extra)
    return [torch.tensor(z, device="cuda") for z in (ids, labels, masks)]


def main():
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.81)
    RUN.mkdir(parents=True, exist_ok=True)
    tok, base, _ = load_model()
    rows, docs = examples(tok)
    batch, epochs = 8, 2
    config = dict(seed=42, epochs=epochs, batch=batch, lr=6e-5, rank=8, alpha=16, n=len(rows),
                  with_docs=docs, dataset_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    targets = ["q_proj", "v_proj", "o_proj", "out_proj", "up_proj", "down_proj"]
    config.update(targets=targets, layers=list(range(base.config.num_hidden_layers//2, base.config.num_hidden_layers)))
    for folder in (RUN, RESULTS):
        path = folder / "train_config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Run configuration has changed")
        write_json(path, config)
    adapter = LoraConfig(r=config["rank"], lora_alpha=config["alpha"], lora_dropout=0.05,
                         target_modules=targets, layers_to_transform=config["layers"], task_type="CAUSAL_LM")
    model = get_peft_model(base, adapter)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.print_trainable_parameters()
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=config["lr"], fused=True)
    steps = math.ceil(len(rows) / batch)
    schedule = get_cosine_schedule_with_warmup(opt, max(1, steps // 8), steps * epochs)
    print(config)
    history = []
    for epoch in range(1, epochs + 1):
        path = RUN / f"epoch-{epoch}"
        if (path / "trainer.pt").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(path / "adapter_model.safetensors"))
            state = torch.load(path / "trainer.pt", map_location="cpu", weights_only=True)
            opt.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["gpu"])
            history = state["history"]
            continue
        ordered = sorted(rows, key=lambda row: len(row[0]))
        groups = [ordered[i:i+batch] for i in range(0, len(rows), batch)]
        random.Random(42 + epoch).shuffle(groups)
        total = tokens = 0
        start = time.monotonic()
        for i, group in enumerate(groups, 1):
            ids, labels, mask = make_batch(group, tok.pad_token_id)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.base_model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                # Only materialize vocabulary logits for supervised tokens.
                targets_y = labels[:, 1:]
                keep = targets_y.ne(-100)
                logits = model.get_output_embeddings()(hidden[:, :-1][keep])
                loss = torch.nn.functional.cross_entropy(logits.float(), targets_y[keep])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += loss.item() * len(logits)
            tokens += len(logits)
            del hidden, loss, logits
            if i == 1 or i % 10 == 0 or i == steps:
                print(epoch, i, steps, "loss", round(total/tokens, 4), "sec", round(time.monotonic()-start, 1),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
        history.append(dict(epoch=epoch, steps=steps, loss=total/tokens, seconds=time.monotonic()-start,
                            peak_gib=torch.cuda.max_memory_allocated()/2**30))
        stage = RUN / f".epoch-{epoch}"
        model.save_pretrained(stage)
        torch.save(dict(optimizer=opt.state_dict(), schedule=schedule.state_dict(), history=history,
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), stage / "trainer.pt")
        stage.rename(path)
        write_json(RESULTS / "history.json", history)
    print("TRAIN_DONE")


if __name__ == "__main__":
    main()
