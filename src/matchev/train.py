"""Fine-tune the fast tier: LoRA on Qwen3.5's language layers so the option-code logits at the answer position pick a true
option, or "none" when no option is right.

    torchrun --nproc_per_node=N -m matchev.train --model PATH --output DIR [--epochs 1 --lr 1.5e-4 --token-budget 16000]

Adapted from imajev scripts/train_decision_lora_torch.py: one deterministic stream of length-bucketed micro-batches, rank r
takes every N-th; LoRA gradients are all-reduced once per optimizer step; warm-up then cosine decay to 10%; resumable
checkpoints in --output (rerun the same command); no example is ever skipped. The readout is the frozen LM-head rows of the
option codes, exactly as fast.Qwen and fast.TorchQwen read them, so a saved adapter needs nothing else to serve.

Loss: -log P(any true option), or -log P("none") when the shortlist holds no true option, over the 24 codes. Options are
shuffled per example per epoch ("none" stays last), so the model cannot learn positions. Questions are split by
fast.fold: "dev" picks the checkpoint, "calibration" is left for fast.calibrate, only "train" is trained on.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .fast import CODES, chat, code_ids, fold, prompt

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
CHARS_PER_TOKEN = 2.2   # measured 2.3-3.2 on the training file; the low end keeps the length estimate conservative


def load(path, limit=0):
    folds = {"train": [], "dev": [], "calibration": []}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for q in map(json.loads, f):
            folds[fold(q)].append(q)
    if limit:
        folds["train"] = folds["train"][:limit]
    return folds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="local snapshot directory")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/fast/train.jsonl.gz"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--accumulate", type=int, default=2, help="micro-batches per rank per optimizer step")
    ap.add_argument("--token-budget", type=int, default=16000, help="padded tokens per micro-batch")
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--pad-multiple", type=int, default=64)
    ap.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (smaller GPUs)")
    ap.add_argument("--dev-cases", type=int, default=1000)
    ap.add_argument("--dev-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke runs, throughput probes)")
    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this many hours (cost cap)")
    ap.add_argument("--limit", type=int, default=0, help="train on the first N train-fold questions only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-padding-check", action="store_true", help="Mac tests with --max-batch 1 only (MPS fails the check)")
    args = ap.parse_args(argv)

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    main_rank = rank == 0
    device = args.device
    if world > 1:
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
        if device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            device = f"cuda:{os.environ['LOCAL_RANK']}"

    def say(*a):
        if main_rank:
            print(*a, flush=True)

    def across(*values):
        t = torch.tensor(values, dtype=torch.float64, device=device if device != "mps" else "cpu")
        if world > 1:
            dist.all_reduce(t)
        return t.tolist()

    started = time.monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data = load(args.data, args.limit)
    train, dev = data["train"], data["dev"]
    dev = dev[::max(1, len(dev) // args.dev_cases)][:args.dev_cases]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("output", "device", "max_hours", "max_steps", "workers", "dev_every", "save_every")}
    config |= {"world_size": world, "train_questions": len(train), "dev_questions": len(dev), "targets": TARGETS,
               "loss": "-log P(any true option, else none) over the option-code rows of the frozen LM head, float32"}
    cfg = out / "config.json"
    if cfg.exists():
        old = json.loads(cfg.read_text())
        assert {k: v for k, v in old.items() if k != "world_size"} == {k: v for k, v in config.items() if k != "world_size"}, \
            "output exists with a different config"
    elif main_rank:
        cfg.write_text(json.dumps(config, indent=2) + "\n")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "left"   # every answer position lands at index -1
    torch.manual_seed(args.seed)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16).to(device)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                             target_modules=r".*language_model.*\.(" + "|".join(TARGETS) + ")"))
    base = model.get_base_model()
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        for p in params:
            dist.broadcast(p.data, 0)

    # Each code letter is one fixed token at the answer position (the prompt always ends at the same boundary): verified on
    # the first questions of both folds; every collated batch also checks the boundary.
    letter_ids = {}
    for q in train[:50] + dev[:10]:
        text, codes = prompt(q)
        for c, i in zip(codes, code_ids(tok, chat(tok, text), codes)[1]):
            assert letter_ids.setdefault(c, i) == i, "code token ids depend on the question"
    assert set(letter_ids) == set(CODES), f"codes not seen on the probe questions: {set(CODES) - set(letter_ids)}"
    suffix = tok.encode("</think>\n\n", add_special_tokens=False)

    def example(q, rng):
        """(rendered text, code token ids, indexes of the true codes). rng None = the served order (dev)."""
        order = list(range(len(q["options"])))
        if rng is not None:
            rng.shuffle(order)
        text, codes = prompt(q, order)
        true = [pos for pos, i in enumerate(order) if i in q["answers"]] or [len(order)]
        return chat(tok, text), [letter_ids[c] for c in codes], true

    def approx(q):
        return (len(q["header"]) + len(q["record"]) + sum(len(t) + 4 for _, t in q["options"]) + 200) / CHARS_PER_TOKEN

    def plan(epoch):
        """Micro-batches for one epoch: shuffled, then sorted by length inside windows of 512 so batches pad little."""
        idx = list(range(len(train)))
        random.Random(f"{args.seed}:{epoch}").shuffle(idx)
        batches = []
        for w in range(0, len(idx), 512):
            window = sorted(idx[w:w + 512], key=lambda j: approx(train[j]))
            cur = []
            for j in window:
                if cur and (len(cur) + 1) * approx(train[j]) > args.token_budget or len(cur) == args.max_batch:
                    batches.append(cur)
                    cur = []
                cur.append(j)
            batches.append(cur)
        random.Random(f"{args.seed}:{epoch}:order").shuffle(batches)
        return [(epoch, b) for b in batches]

    epochs_needed = math.ceil(args.epochs)
    flat = [item for e in range(epochs_needed) for item in plan(e)]
    flat = flat[:round(len(flat) * args.epochs / epochs_needed)]
    per_step = args.accumulate * world
    steps = math.ceil(len(flat) / per_step)
    flat += [flat[i % len(flat)] for i in range(steps * per_step - len(flat))]   # fill the last step; nothing skipped

    def collate(examples):
        enc = tok([e[0] for e in examples], return_tensors="pt", padding=True, add_special_tokens=False,
                  pad_to_multiple_of=args.pad_multiple or None)
        if not all(row[-len(suffix):].tolist() == suffix for row in enc["input_ids"]):
            raise ValueError("left padding did not align the answer positions")
        return dict(enc), [e[1] for e in examples], [e[2] for e in examples]

    def chunks(examples):
        """Collate; if the real padded size overshoots the budget, split in halves (every example is still trained on)."""
        enc = collate(examples)
        if len(examples) > 1 and enc[0]["input_ids"].numel() > args.token_budget:
            h = len(examples) // 2
            return chunks(examples[:h]) + chunks(examples[h:])
        return [enc]

    class Stream(torch.utils.data.Dataset):
        def __init__(self, first_step):
            self.items = [flat[i] for i in range(first_step * per_step, steps * per_step) if i % world == rank]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            epoch, batch = self.items[i]
            return chunks([example(train[j], random.Random(f"{args.seed}:{epoch}:{j}")) for j in batch])

    head = base.lm_head.weight

    def batch_logits(enc, cids, trues=None):
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = base.model(**enc).last_hidden_state[:, -1].float()
        return [h @ head[torch.tensor(ids, device=device)].float().T for h, ids in zip(hidden, cids)]

    def batch_loss(enc, cids, trues):
        loss, hits = 0.0, 0
        for logits, true in zip(batch_logits(enc, cids), trues):
            loss = loss + torch.logsumexp(logits, 0) - torch.logsumexp(logits[torch.tensor(true, device=device)], 0)
            hits += int(int(logits.argmax()) in true)
        return loss, hits, len(trues)

    def dev_pass():
        model.eval()
        total = hits = n = 0
        mine = [dev[i] for i in range(rank, len(dev), world)]
        with torch.no_grad():
            for k in range(0, len(mine), 8):
                for enc in chunks([example(q, None) for q in mine[k:k + 8]]):
                    loss, h, size = batch_loss(*enc)
                    total += float(loss)
                    hits += h
                    n += size
        model.train()
        total, hits, n = across(total, hits, n)
        return total / n, hits / n

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def rate(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, steps - args.warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)

    def save(name, step, best):
        if world > 1:
            dist.barrier()
        if not main_rank:
            return
        tmp = out / (name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step, "best": best},
                   tmp / "trainer.pt")
        (tmp / "step.json").write_text(json.dumps({"step": step, "of": steps}) + "\n")
        shutil.rmtree(out / name, ignore_errors=True)
        tmp.rename(out / name)

    def padding_check(qs, tolerance=0.05):
        """Padded batches must read the same as one question at a time (left padding through the linear-attention layers;
        Apple's MPS backend fails this). Stops the run before any training if they differ."""
        model.eval()
        with torch.no_grad():
            alone = [torch.softmax(batch_logits(*collate([example(q, None)]))[0], 0) for q in qs]
            together = [torch.softmax(x, 0) for x in batch_logits(*collate([example(q, None) for q in qs]))]
        model.train()
        worst = max(float((a - b).abs().max()) for a, b in zip(alone, together))
        if not worst <= tolerance:
            raise SystemExit(f"padded batches disagree with single questions (max probability gap {worst}); use another device")
        return worst

    if not args.no_padding_check:
        say("padding check: max probability gap", round(padding_check(dev[:4]), 4))
    log = out / "log.jsonl"
    step0, best = 0, None
    if (out / "last" / "trainer.pt").exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(out / "last" / "adapter_model.safetensors")))
        state = torch.load(out / "last" / "trainer.pt", map_location=device)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step0, best = state["step"], state["best"]
        say("resumed at step", step0)
    else:
        loss, acc = dev_pass()
        best = -acc
        entry = {"step": 0, "of": steps, "dev_loss": loss, "dev_accuracy": acc}
        say(json.dumps(entry))
        save("best", 0, best)
        if main_rank:
            with log.open("a") as f:
                f.write(json.dumps(entry) + "\n")

    stream = iter(torch.utils.data.DataLoader(Stream(step0), batch_size=None, shuffle=False, num_workers=args.workers,
                                              prefetch_factor=4 if args.workers else None,   # fork: Stream is a closure
                                              multiprocessing_context="fork" if args.workers else None))
    window, seen = time.monotonic(), 0
    say(f"{len(train)} train questions, {steps} steps of {per_step} micro-batches on {world} GPU(s)")
    for step in range(step0, steps):
        t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        losses, counted = 0.0, 0
        for _ in range(args.accumulate):
            for enc in next(stream):
                loss, _, size = batch_loss(*enc)
                loss.backward()
                losses += float(loss.detach())
                counted += size
        if world > 1:
            flat_grad = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
            dist.all_reduce(flat_grad)
            offset = 0
            for p in params:
                p.grad = flat_grad[offset:offset + p.numel()].view_as(p).clone()
                offset += p.numel()
        examples = max(1.0, across(counted)[0])
        for p in params:
            if p.grad is not None:
                p.grad /= examples
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        scheduler.step()
        seen += examples
        entry = {"step": step + 1, "of": steps, "loss": across(losses)[0] / examples, "grad_norm": norm,
                 "lr": scheduler.get_last_lr()[0], "seconds": round(time.monotonic() - t0, 2),
                 "examples_per_second": round(seen / (time.monotonic() - window), 1)}
        assert math.isfinite(entry["loss"]) and math.isfinite(norm)
        out_of_time = bool(across(float(bool(args.max_hours and (time.monotonic() - started) / 3600 > args.max_hours)))[0])
        last = step + 1 == steps or out_of_time or bool(args.max_steps and step + 1 - step0 >= args.max_steps)
        if (step + 1) % args.dev_every == 0 or last:
            entry["dev_loss"], entry["dev_accuracy"] = dev_pass()
            if -entry["dev_accuracy"] < best:
                best = -entry["dev_accuracy"]
                save("best", step + 1, best)
                entry["saved_best"] = True
            save("last", step + 1, best)
            window, seen = time.monotonic(), 0
        elif (step + 1) % args.save_every == 0:
            save("last", step + 1, best)
        if main_rank:
            with log.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        if (step + 1) % 10 == 0 or "dev_loss" in entry:
            say(json.dumps(entry))
        if last and step + 1 != steps:
            say("stopped early at step", step + 1)
            break
    say("finished; best dev accuracy", -best)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
