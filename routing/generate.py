"""CPU generation for the union of routes requested by SFT and the CLASSIFIER policies."""
import argparse
import csv
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
CLASSIFIER = HERE.parent / "classifier"
MODEL = Path.home() / "models/Qwen3-1.7B-ida-sft"
PROMPTS = {
    "clarify": (
        "You are an intent disambiguation assistant. The question is ambiguous. Ask one short "
        "clarification question to distinguish two interpretations."
    ),
    "answer": (
        "Answer the user question with one short fact in <answer> tags."
    ),
}


def load_generator(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def generate(generator, route, questions):
    tokenizer, model = generator
    prompts = []
    prefix = "Do you mean" if route == "clarify" else ""
    decision = "This question has multiple interpretations." if route == "clarify" else "NO_AMBIGUITY"
    for question in questions:
        messages = [{"role": "system", "content": PROMPTS[route]},
                    {"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        prompts.append(prompt + f"<detect>\n{decision}\n</detect>\n\n<{route}>\n" + prefix)
    batch = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    tokens = model.generate(**batch, do_sample=False, temperature=None, top_p=None, top_k=None,
                            max_new_tokens=48 if route == "clarify" else 32,
                            stop_strings=["?", "<"] if route == "clarify" else ["<"],
                            tokenizer=tokenizer)
    outputs = tokenizer.batch_decode(tokens[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
    return [(prefix + text.split("<", 1)[0]).strip() for text in outputs]


def required_routes():
    with (CLASSIFIER / "results/predictions.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            for path in sorted({row[name] for name in ("sft", "qwen", "qwen_cautious")}):
                yield ("clarify" if path == "1" else "answer", row["question"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=HERE / "results/responses.jsonl")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.pilot:
        generator = load_generator(args.model)
        with (CLASSIFIER / "results/predictions.csv").open(encoding="utf-8") as stream:
            sample = [r["question"] for r in csv.DictReader(stream) if r["split"] == "val200"][:6]
        for route in PROMPTS:
            print(generate(generator, route, sample), flush=True)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed = {}
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                completed[row["route"], row["question"]] = row["text"]
    tasks = sorted(required_routes(), key=lambda t: (t[0] != "clarify", len(t[1]), t[1]))
    print(f"{len(tasks)} required, {len(completed)} cached", flush=True)
    generator = None
    start = time.monotonic()
    for route in PROMPTS:
        questions = [q for r, q in tasks if r == route]
        for offset in range(0, len(questions), args.batch_size):
            batch = questions[offset:offset + args.batch_size]
            if all((route, q) in completed for q in batch):
                continue
            if generator is None:
                generator = load_generator(args.model)
            texts = generate(generator, route, batch)
            for q, text in zip(batch, texts):
                completed[route, q] = text
            temp = args.out.with_suffix(".tmp")
            with temp.open("w", encoding="utf-8") as out:
                for (r, q), text in completed.items():
                    print(json.dumps(dict(route=r, question=q, text=text), ensure_ascii=False), file=out)
            temp.replace(args.out)
            print(f"{route} {len(completed)}/{len(tasks)} {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
