"""Extract frozen Qwen3-0.6B features on CPU, without labels or generation."""
import argparse
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def encode(model_dir, questions, batch_size=32):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="right")
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32)
    # Use a fixed intermediate representation and skip the remaining decoder blocks.
    model.layers = model.layers[:18]
    model.eval()
    tokens = tokenizer(questions, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    features = np.empty((len(tokens), 2 * model.config.hidden_size), dtype=np.float32)
    start = time.monotonic()
    for offset in range(0, len(tokens), batch_size):
        indices = order[offset:offset + batch_size]
        batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt")
        hidden = model(**batch, use_cache=False).last_hidden_state
        mask = batch["attention_mask"]
        lengths = mask.sum(1)
        end = hidden[torch.arange(len(indices)), lengths - 1]
        mean = (hidden * mask.unsqueeze(-1)).sum(1) / lengths[:, None]
        features[indices] = torch.cat([end, mean], dim=1).numpy()
        if offset % (batch_size * 16) == 0 or offset + batch_size >= len(tokens):
            print(f"{offset + len(indices)}/{len(tokens)} in {time.monotonic() - start:.1f}s", flush=True)
    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "cache/qwen_features.npz")
    args = parser.parse_args()
    torch.set_num_threads(6)
    questions = []
    for split in ("train_bal", "val200", "test_full"):
        table = pq.read_table(args.data / f"{split}.parquet", columns=["extra_info"])
        questions.extend(row["question"].strip() for row in table.column(0).to_pylist())
    features = encode(args.model, questions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp.npz")
    np.savez(temp, questions=questions, features=features)
    temp.replace(args.output)


if __name__ == "__main__":
    main()
