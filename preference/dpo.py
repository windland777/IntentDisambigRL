"""Response-only DPO on a fresh QWEN_4B base. Cache reference scores with the adapter disabled."""
import hashlib
import argparse
import json
import random
import time
import sys

import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from preference_data import HERE, RESULTS, paths, read, inputs, load_model, write_json, prompt
sys.path.insert(0, str(HERE.parent))
from clarification.train import make_batch

BATCH = 5
BETA = 0.1
EPOCHS = 2


def encode(tok):
    _, docs = inputs()
    rows = read(RESULTS / "pairs.json")
    rng = random.Random(42)
    split = {"train": [], "held": []}
    data = {}
    for kind in ("rollout", "repeat"):
        sub = [row for row in rows if row["kind"] == kind]
        rng.shuffle(sub)
        for i, r in enumerate(sub):
            q = r["question"]
            if q in data or r["chosen"] == r["rejected"]:
                raise ValueError("Invalid preferences")
            prefix = tok.encode(prompt(tok, q, "clarify", docs[q]), add_special_tokens=False)
            pair = []
            for field in ("chosen", "rejected"):
                text = r[field]
                if not text.startswith("Do you mean "):
                    raise ValueError(text)
                suffix = tok.encode(text.removeprefix("Do you mean") + "\n</clarify>", add_special_tokens=False) + [tok.eos_token_id]
                pair.append((prefix + suffix, len(prefix)))
            data[q] = pair
            split["held" if i < 10 else "train"].append(q)
    return data, split


def groups(data, questions):
    ordered = sorted(questions, key=lambda q: max(len(x) for x, _ in data[q]))
    return [ordered[i:i+BATCH] for i in range(0, len(ordered), BATCH)]


def logps(model, data, qs, pad):
    batch = [item for q in qs for item in data[q]]
    ids, labels, mask = make_batch(batch, pad)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.base_model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        y = labels[:, 1:]
        keep = y.ne(-100)
        logits = model.get_output_embeddings()(hidden[:, :-1][keep])
        lp = -F.cross_entropy(logits.float(), y[keep], reduction="none")
        return torch.zeros_like(y, dtype=lp.dtype).masked_scatter(keep, lp).sum(-1).view(-1, 2)


def objective(policy, reference):
    ratio = policy - reference
    margin = BETA * (ratio[:, 0] - ratio[:, 1])
    return -F.logsigmoid(margin).mean(), margin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strong", action="store_true", help="Separate learning-rate control at 8e-5")
    args = parser.parse_args()
    output, run = paths(args.strong)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.81)
    run.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    tok, base, _ = load_model()
    data, split = encode(tok)
    cfg = dict(seed=42, batch=BATCH, beta=BETA, epochs=EPOCHS, lr=8e-5 if args.strong else 1.5e-5,
               rank=8, alpha=16, layers=list(range(16,32)),
               targets=["q_proj", "v_proj", "o_proj", "out_proj", "up_proj", "down_proj"],
               sha256=hashlib.sha256(json.dumps([data, split]).encode()).hexdigest())
    for root in (output, run):
        path = root / "config.json"
        if path.exists() and read(path) != cfg:
            raise ValueError("Incompatible run")
        write_json(path, cfg)
    write_json(output / "split.json", split)
    if (run / f"epoch-{EPOCHS}/trainer.pt").exists():
        print("DPO already complete")
        return
    adapter = LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=0.0,
                         target_modules=cfg["targets"], layers_to_transform=cfg["layers"], task_type="CAUSAL_LM")
    model = get_peft_model(base, adapter)
    model.print_trainable_parameters()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()
    batches = {k: groups(data, qs) for k, qs in split.items()}
    print({k:len(v) for k,v in split.items()}, "computing reference")
    ref = {}
    pad = tok.pad_token_id
    with torch.no_grad(), model.disable_adapter():
        for batch in batches["train"] + batches["held"]:
            ref.update(zip(batch, logps(model, data, batch, pad).detach().clone()))
    print("reference done", len(ref))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], fused=True)
    steps = len(batches["train"])
    scheduler = get_cosine_schedule_with_warmup(opt, 3, steps*EPOCHS)
    history = []
    for epoch in range(1, EPOCHS+1):
        path = run / f"epoch-{epoch}"
        if (path / "trainer.pt").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(path / "adapter_model.safetensors"))
            state = torch.load(path / "trainer.pt", map_location="cpu", weights_only=True)
            opt.load_state_dict(state["opt"])
            scheduler.load_state_dict(state["scheduler"])
            history = state["history"]
            continue
        start = time.monotonic()
        order = batches["train"].copy()
        random.Random(42+epoch).shuffle(order)
        model.train()
        total, wins = 0, 0
        for step, batch in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            policy = logps(model, data, batch, pad)
            loss, margin = objective(policy, torch.stack([ref[q] for q in batch]))
            if epoch == step == 1:
                print("initial DPO loss", loss.item(), "max |margin|", margin.abs().max().item())
                assert margin.abs().max().item() < 0.1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            total += loss.item() * len(batch)
            wins += (margin > 0).sum().item()
            if step == 1 or step % 5 == 0 or step == steps:
                print("epoch",epoch,step,steps,round(total/(step*BATCH),4),round(time.monotonic()-start,1))
        model.eval()
        held = []
        with torch.no_grad():
            for batch in batches["held"]:
                scores = logps(model, data, batch, pad)
                baseline = torch.stack([ref[q] for q in batch])
                _, margins = objective(scores, baseline)
                for q, m, p, r in zip(batch, margins.tolist(), scores.tolist(), baseline.tolist()):
                    held.append(dict(question=q, margin=m, policy=p, reference=r))
        stats = dict(epoch=epoch, steps=steps, train_loss=total/len(split["train"]), train_wins=wins,
                     held_wins=sum(x["margin"]>0 for x in held), held_n=len(held),
                     seconds=time.monotonic()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30)
        print(stats)
        history.append(stats)
        stage = run / f".epoch-{epoch}"
        model.save_pretrained(stage)
        torch.save(dict(opt=opt.state_dict(), scheduler=scheduler.state_dict(), history=history), stage/"trainer.pt")
        write_json(output / f"held_{epoch}.json", held)
        write_json(output / "history.json", history)
        stage.rename(path)
    print("DPO_DONE")


if __name__ == "__main__":
    main()
