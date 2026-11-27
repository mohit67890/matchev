"""Score several exported eval sets in one process, loading (and merging) the model once. Run from the repo root;
pod_run.sh starts several per GPU:

    CUDA_VISIBLE_DEVICES=0 python cloud/eval_many.py --tag qwen4b-ft --adapter /workspace/out/train/best SET...

A set whose report already exists is skipped, so a rerun finishes what is left."""
import argparse
import sys

from matchev import fast
from matchev.fast import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter")
ap.add_argument("--model", default="4b")
ap.add_argument("sets", nargs="+")
args = ap.parse_args()

cache, load = {}, fast.chooser
ARGS = {fast.set_name(fast.parser().parse_args(["eval", *a])): a for a in fast.EVAL_SETS}   # set name -> its eval flags


def cached(a):
    if "m" not in cache:
        cache["m"] = load(a)
    cache["m"].tokens = 0   # per-set tokens_per_question
    return cache["m"]


fast.chooser = cached
for s in args.sets:
    if (ROOT / "reports" / "fast" / f"{args.tag}-{s}.json").exists():
        continue
    fast.main(["eval", *ARGS[s], "--from-file", "data/fast/eval.jsonl.gz", "--backend", "torch", "--model", args.model,
               "--rotations", "1",
               "--tag", args.tag, *(["--adapter", args.adapter] if args.adapter else [])])
    sys.stdout.flush()
