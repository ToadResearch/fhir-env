#!/usr/bin/env python3
"""Full fine-tune a causal LM on chat rows (scripts/build_sft_set.py), one GPU.

Rows are rendered with the model's own chat template, tools included. Its
`{% generation %}` blocks mark the assistant tokens (reasoning, tool calls and
the final answer), and only those carry loss, averaged over every assistant
token of an accumulation group. Rows longer than --max-length are dropped.
The model trains in FP32 under BF16 autocast with AdamW, linear warmup and
cosine decay, and is saved in BF16 beside its tokenizer and remote-code files,
ready to serve. Runs inside the vLLM image with the campaign's package overlay.
"""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path


def encode(tokenizer, row, max_length):
    out = tokenizer.apply_chat_template(
        row["messages"],
        tools=row["tools"],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids, mask = out["input_ids"], out["assistant_masks"]
    if len(ids) > max_length or not any(mask):
        return None
    return ids, [t if m else -100 for t, m in zip(ids, mask, strict=True)]


def schedule(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Base model snapshot directory")
    p.add_argument(
        "--data", type=Path, required=True, help="Directory with train/val.jsonl"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--accumulate", type=int, default=16)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--limit", type=int, help="Rows per split, for a CPU smoke test")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    data = {}
    for split in ("train", "val"):
        rows = [json.loads(line) for line in (args.data / f"{split}.jsonl").open()]
        rows = rows[: args.limit] if args.limit else rows
        data[split] = [
            e for e in (encode(tokenizer, r, args.max_length) for r in rows) if e
        ]
        print(f"{split}: {len(data[split])} of {len(rows)} rows fit", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.float32, local_files_only=True
    ).to(device)
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable()
    except ValueError as error:  # remote code without checkpointing support
        print(f"Training without gradient checkpointing: {error}", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    order = []
    for epoch in range(math.ceil(args.epochs)):
        epoch_order = list(range(len(data["train"])))
        random.Random(args.seed + epoch).shuffle(epoch_order)
        order += epoch_order
    order = order[: int(len(data["train"]) * args.epochs)]
    groups = [
        order[i : i + args.accumulate] for i in range(0, len(order), args.accumulate)
    ]
    warmup = max(1, int(0.03 * len(groups)))

    def loss_on(ids, labels, scale):
        with torch.autocast(device, dtype=torch.bfloat16):
            out = model(
                input_ids=torch.tensor([ids], device=device),
                labels=torch.tensor([labels], device=device),
            )
        return out.loss * scale

    def validate():
        model.eval()
        total = tokens = 0.0
        with torch.no_grad():
            for ids, labels in data["val"]:
                n = sum(label != -100 for label in labels[1:])
                total += loss_on(ids, labels, n).item()
                tokens += n
        model.train()
        return total / max(tokens, 1)

    args.output.mkdir(parents=True, exist_ok=True)
    log = (args.output / "train-log.jsonl").open("w")
    log.write(json.dumps({"step": 0, "val_loss": validate()}) + "\n")
    started = time.perf_counter()
    model.train()
    for step, group in enumerate(groups):
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = args.lr * schedule(step, len(groups), warmup)
        counts = [sum(lab != -100 for lab in data["train"][i][1][1:]) for i in group]
        total, loss = sum(counts), 0.0
        for i, n in zip(group, counts, strict=True):
            ids, labels = data["train"][i]
            part = loss_on(ids, labels, n / total)
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        row = {
            "step": step + 1,
            "loss": round(loss, 4),
            "lr": optimizer.param_groups[0]["lr"],
            "tokens": total,
            "elapsed": round(time.perf_counter() - started, 1),
        }
        if (step + 1) % 50 == 0 or step + 1 == len(groups):
            row["val_loss"] = validate()
        log.write(json.dumps(row) + "\n")
        log.flush()
    log.close()
    target = args.output / "model"
    model.to(torch.bfloat16).save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    # Remote-code modules, the chat template and generation defaults come from the base.
    for source in Path(args.model).iterdir():
        wanted = (
            source.suffix in (".py", ".jinja")
            or source.name == "generation_config.json"
        )
        if wanted and not (target / source.name).exists():
            shutil.copyfile(source, target / source.name)
    print(json.dumps({"steps": len(groups), "seconds": time.perf_counter() - started}))


if __name__ == "__main__":
    main()
