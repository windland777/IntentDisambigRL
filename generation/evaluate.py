"""Choose each branch on validation data, then compare fixed policies on test_full."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import HERE, MODEL, RUN, evaluation, prompt
from score import differences, metrics

RESULTS = HERE / "results"


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def load(run):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True,
                                                attn_implementation="sdpa").cuda()
    if run is None:
        return tokenizer, base.eval(), 0
    from peft import PeftModel

    epochs = json.loads((run / "config.json").read_text())["epochs"]
    for i in range(1, epochs+1):
        path = run / f"epoch-{i}"
        if not (path / "trainer.pt").is_file():
            raise FileNotFoundError(path)
        if i == 1:
            model = PeftModel.from_pretrained(base, path, adapter_name=str(i))
        else:
            model.load_adapter(path, adapter_name=str(i))
    return tokenizer, model.eval(), epochs


@torch.inference_mode()
def generate(generator, epoch, route, questions, batch_size=32, evidence=None, *, concise=False):
    tokenizer, model, adapter_count = generator
    tag = "clarify" if route else "answer"
    if epoch:
        model.set_adapter(str(epoch))
        model.eval()
    results = {}
    context = model.disable_adapter() if not epoch and adapter_count else nullcontext()
    with context:
        for offset in range(0, len(questions), batch_size):
            batch = questions[offset:offset+batch_size]
            prompts = [prompt(tokenizer, q, tag, evidence[q] if evidence else (), concise=concise) for q in batch]
            inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            tokens = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    max_new_tokens=48 if route else 32, use_cache=True,
                                    stop_strings=["?", "<"] if route else ["<"], tokenizer=tokenizer)
            answers = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for q, answer in zip(batch, answers, strict=True):
                prefix = "Do you mean" if route else ""
                results[q, route] = (prefix + answer.split("<", 1)[0]).strip()
    return results


def run_split(generator, rows, selection, policies):
    outputs = {}
    for route, key in [(0, "answer"), (1, "clarify")]:
        questions = sorted([r["question"] for r in rows if any(r[p] == route for p in policies)],
                           key=lambda q: (len(q), q))
        outputs.update(generate(generator, selection[key], route, questions))
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    generator = load(args.run)
    validation = evaluation("val200")
    # Force the intended route only for the validation diagnostic. Test uses predicted routes.
    valid_scores = []
    for epoch in range(generator[2] + 1):
        outputs = run_split(generator, validation, dict(answer=epoch, clarify=epoch), ["label"])
        score, _ = metrics(validation, outputs, "label")
        valid_scores.append(dict(epoch=epoch, **score))
        print("validation", valid_scores[-1])
        write_json(RESULTS / "validation.json", valid_scores)
    # A tie favours the earlier epoch, including the original SFT at epoch zero.
    choice = {route: max(valid_scores, key=lambda r: r[key])["epoch"]
              for route, key in [("answer", "boundary"), ("clarify", "contrast_hits")]}
    print("validation choice", choice)
    write_json(RESULTS / "selection.json", choice)

    test = evaluation("test")
    policies = ["sft", "default", "cautious"]
    baseline = run_split(generator, test, dict(answer=0, clarify=0), policies)
    print("base generated", len(baseline))
    selected = baseline.copy()
    for route, key in [(0, "answer"), (1, "clarify")]:
        if choice[key]:
            questions = [q for q, path in baseline if path == route]
            selected.update(generate(generator, choice[key], route, questions))
            print("selected", key, len(questions))
    report = []
    for policy in policies:
        old, a = metrics(test, baseline, policy)
        new, b = metrics(test, selected, policy)
        report.append(dict(before=old, after=new, changes=differences(a, b)))
        print("test", old, "->", new)
    records = [dict(question=q, route="clarify" if path else "answer",
                    before=baseline[q, path], after=selected[q, path]) for q, path in baseline]
    write_json(RESULTS / "test_outputs.json", records)
    write_json(RESULTS / "metrics.json", report)
    print("ROUTE_SFT_DONE")


if __name__ == "__main__":
    main()
