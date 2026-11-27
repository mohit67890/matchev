"""Deterministic eval run: generate cases, block, run a baseline, check every guarantee, score, write a JSON report.

    python -m matchev.evaluate --kind settlement --split test --cases 200 --baseline rules
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from . import public
from .baselines import BASELINES, proposals
from .block import EMBED_MODEL, candidates, recall
from .contract import check_answers, validate_request
from .generate import HELDOUT, VERSION, generate
from .metrics import group_key, pairwise, score

ROOT = Path(__file__).resolve().parents[2]


def _commit():
    if os.environ.get("MATCHEV_COMMIT"):   # a GPU pod gets the code as a bundle, without git
        return os.environ["MATCHEV_COMMIT"]
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "--", ".", ":!reports"], capture_output=True, text=True).stdout
        return out.stdout.strip() + ("-dirty" if dirty.strip() else "")
    except OSError:
        return "unknown"


def proposal_recall(cases, kinds, n):
    """Share of true single-payment groups whose exact members are among the payment's n proposals, and with the same
    explanation too (adjustment types and amounts on the same records, the same amounts left open: metrics.group_key)."""
    hit = explained = total = 0
    for case in cases:
        v = validate_request(case["request"])
        for mid, s in v["specs"].items():
            if s["dedupe"] or s["balance"] is None:
                continue
            props = proposals(s, v, candidates(v, mid), n)
            for g in case["truth"][mid]["groups"]:
                if len(g["from"]) != 1:
                    continue
                total += 1
                same = [p for p in props.get(g["from"][0], []) if sorted(p["to"]) == sorted(g["to"])]
                hit += bool(same)
                explained += any(group_key(p) == group_key(g) for p in same)
    return {"n": n, "groups": total, "recall": round(hit / total, 4) if total else None,
            "recall_with_explanation": round(explained / total, 4) if total else None}


def run(kind, split, n, seed, baseline, k, size=None, dataset=None, embed=False, real_names=False, varied=False, props=0,
        messy=False, chooser=None, usd_per_hour=0.0):
    cases = [public.load(dataset)] if dataset else generate(kind, n, seed, split, size, real_names, varied, messy)
    responses, kinds, violations = [], {}, []
    hit = total = records = n_cands = n_from = 0
    seconds = 0.0
    for case in cases:
        v = validate_request(case["request"])
        kinds[case["id"]] = {mid: {a: spec["adjustments"][a]["kind"] for a in spec["adjustments"]}
                             for mid, spec in v["specs"].items()}
        records += sum(len(r) for r in v["sets"].values())
        t0 = time.perf_counter()
        cands = {mid: candidates(v, mid, k, embed) for mid in v["specs"]}
        if baseline == "oracle":
            resp = {"model": "oracle", "answers": case["truth"]}
        elif baseline == "matchev":   # the whole pipeline (api.match): its own blocking, proposer, model, solver, checker
            from .api import match
            resp = match(case["request"], chooser, k)
        else:
            resp = BASELINES[baseline](case["request"], v, cands)
        seconds += time.perf_counter() - t0
        for mid, spec in v["specs"].items():
            h, t = recall(cands[mid], case["truth"][mid], spec["dedupe"])
            hit, total = hit + h, total + t
            n_cands += sum(len(c) for c in cands[mid].values())
            n_from += len(cands[mid])
        violations += [f"{case['id']}: {e}" for e in check_answers(case["request"], resp)]
        responses.append(resp)
    metrics = score(cases, responses, kinds)
    metrics["blocking_recall"] = round(hit / total, 4) if total else None
    metrics["candidates_per_record"] = round(n_cands / n_from, 1) if n_from else None
    metrics["violations"] = len(violations)
    metrics["seconds_per_1k_records"] = round(1000 * seconds / records, 4) if records else None
    metrics["cost_usd"] = round(seconds / 3600 * usd_per_hour, 4)   # wall time on the named hardware, not a token price
    metrics["usd_per_1k_records"] = round(1000 * metrics["cost_usd"] / records, 5) if records else None
    if props:
        metrics["proposal_recall"] = proposal_recall(cases, kinds, props)
    if dataset and cases[0]["test_pairs"] is not None:
        metrics["pairwise_test"] = pairwise(cases[0]["test_pairs"], responses[0]["answers"]["match"]["groups"])
    if dataset:
        config = {"dataset": dataset, "source": cases[0]["source"], "baseline": baseline, "blocking_k": k,
                  "embed": EMBED_MODEL if embed else None, "commit": _commit(), "records": records}
    else:
        config = {"kind": kind, "split": split, "cases": n, "seed": seed, "baseline": baseline, "blocking_k": k,
                  "embed": EMBED_MODEL if embed else None, "size": size, "generator": cases[0]["generator"] if cases else VERSION, "heldout_families": sorted(HELDOUT), "commit": _commit(),
                  "records": records}
    return {"config": config, "metrics": metrics, "violation_examples": violations[:10]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--kind", choices=["settlement", "identity"])
    src.add_argument("--dataset", choices=sorted(public.REGISTRY), help="a held-out public dataset")
    ap.add_argument("--split", choices=["train", "dev", "test"], default="test")
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline", choices=sorted(BASELINES) + ["oracle", "matchev"], default="rules")
    ap.add_argument("--adapter", help="matchev: trained adapter (MLX, merged); omit with --code-only for the rules engine")
    ap.add_argument("--code-only", action="store_true", help="matchev: no model")
    ap.add_argument("--model", dest="size_model", default="4b")
    ap.add_argument("--rotations", type=int, default=1)
    ap.add_argument("--usd-per-hour", type=float, default=0.0, help="price of the hardware, for cost_usd")
    ap.add_argument("--hardware", help="named hardware, logged with cost and latency")
    ap.add_argument("--k", type=int, default=30, help="blocking candidates per record and channel")
    ap.add_argument("--size", type=int, help="families per case (default 6-12); use hundreds to test blocking")
    ap.add_argument("--embed", action="store_true", help=f"add an embedding channel to blocking ({EMBED_MODEL})")
    ap.add_argument("--real-names", action="store_true", help="identity: add real Companies House renames (rebrand)")
    ap.add_argument("--varied", action="store_true", help="settlement: per-case request, overlapping limits, customer terms")
    ap.add_argument("--messy", action="store_true", help="settlement: varied, plus bank narrations, real names, terms in notes")
    ap.add_argument("--proposals", type=int, default=0, help="also report proposer recall at this many options per record")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    chooser = None
    if args.baseline == "matchev" and not args.code_only:
        from .fast import chooser as make
        chooser = make(argparse.Namespace(backend="mlx", adapter=args.adapter, size_model=args.size_model,
                                          rotations=args.rotations))
    report = run(args.kind, args.split, args.cases, args.seed, args.baseline, args.k, args.size, args.dataset, args.embed,
                 args.real_names, args.varied, args.proposals, args.messy, chooser, args.usd_per_hour)
    if args.baseline == "matchev":
        report["config"] |= {"adapter": args.adapter, "code_only": args.code_only, "rotations": args.rotations,
                             "hardware": args.hardware, "usd_per_hour": args.usd_per_hour}
    tag = args.baseline + ("-code" if args.code_only else f"-r{args.rotations}" if args.baseline == "matchev" else "")
    name = (f"{tag}-{args.dataset}{'-embed' if args.embed else ''}" if args.dataset else
            f"{tag}-{args.kind}-{args.split}-seed{args.seed}{f'-size{args.size}' if args.size else ''}"
            f"{'-real-names' if args.real_names else ''}{'-varied' if args.varied else ''}{'-messy' if args.messy else ''}")
    out = args.out or ROOT / "reports" / "phase0" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    m = report["metrics"]
    print(f"{args.baseline} on {args.dataset or f'{args.kind}/{args.split} ({args.cases} cases)'}: P {m['precision']} R {m['recall']} "
          f"F1 {m['f1']} | auto-accept@99% {m['auto_accept_at_99_precision']['share_of_truth_groups']} | "
          f"explanations {m['explanation_accuracy']} (types {m['explanation_type_accuracy']}) | ECE {m['ece']} | blocking recall {m['blocking_recall']} "
          f"({m['candidates_per_record']} per record) | "
          f"violations {m['violations']}")
    if "proposal_recall" in m:
        print(f"  proposals: {m['proposal_recall']}")
    if "pairwise_test" in m:
        pw = m["pairwise_test"]
        print(f"  pairwise on the official test pairs ({pw['pairs']}): P {pw['precision']} R {pw['recall']} F1 {pw['f1']}")
    for tag, r in m.get("per_tag", {}).items():
        print(f"  [{tag}] {r['correct']}/{r['total']} {r['accuracy']:.3f}")
    for fam, r in m["per_family"].items():
        print(f"  {fam:16s} {r['correct']:5d}/{r['total']:<5d} {r['accuracy']:.3f}{'  (held out)' if fam in HELDOUT else ''}")
    print(f"report: {out}")
    return report


if __name__ == "__main__":
    main()
