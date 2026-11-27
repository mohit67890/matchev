"""Metrics computed against generator ground truth. A group is correct only if its members are exactly right."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

from .solve import record_keys


def _key(group):
    return frozenset(record_keys(group))


def _explanation(group, kinds, amounts=True):
    """Amount adjustments compare by (type, on, amount), or (type, on) with amounts=False; field adjustments by type only
    (which side is 'renamed' is arbitrary). A gap made of two or more adjustments can be split many valid ways, so the
    type-level score credits the right explanation with a different split."""
    out = Counter()
    for a in group.get("adjustments") or []:
        if kinds.get(a.get("type")) == "amount":
            out[(a["type"], a.get("on")) + ((Decimal(str(a["amount"])),) if amounts else ())] += 1
        else:
            out[(a.get("type"),)] += 1
    return out


def group_key(g):
    """A settlement group and its explanation as one string: members, adjustment types and amounts on the same records,
    and what is left open. Two groups with the same key are the same answer."""
    cents = lambda x: str(Decimal(str(x)).quantize(Decimal("0.01")))
    adj = sorted(f"{a['type']}@{a.get('on') or ''}={cents(a['amount'])}" for a in g.get("adjustments") or [])
    return ("|".join(sorted(g["to"])) + " " + ",".join(adj) + " open:"
            + ",".join(f"{t}={cents(x)}" for t, x in sorted((g.get("open") or {}).items())))


def at_p(rows, n_truth, thresholds=(0.95, 0.99)):
    """What a caller following docs/api.md gets with a fixed threshold, fitted on nothing: the share of matched records
    accepted (coverage) and how many accepted answers are right (precision)."""
    out = {}
    for t in thresholds:
        acc = [ok for p, ok in rows if p is not None and p >= t]
        out[str(t)] = {"coverage": round(len(acc) / n_truth, 4) if n_truth else None,
                       "precision": round(sum(acc) / len(acc), 4) if acc else None}
    return out


def auto_accept(rows, n_truth, precision=0.99):
    """Highest-coverage threshold whose accepted groups keep >= `precision`: (threshold, share of truth groups accepted)."""
    rows = sorted(rows, key=lambda r: -r[0])
    best, correct = (None, 0.0), 0
    for i, (p, ok) in enumerate(rows):
        correct += ok
        boundary = i + 1 == len(rows) or rows[i + 1][0] < p
        if boundary and correct / (i + 1) >= precision:
            best = (p, correct / n_truth if n_truth else 0.0)
    return best


def ece(rows, bins=10):
    if not rows:
        return 0.0
    buckets = defaultdict(list)
    for p, ok in rows:
        buckets[min(int(p * bins), bins - 1)].append((p, ok))
    return sum(len(b) * abs(sum(p for p, _ in b) / len(b) - sum(ok for _, ok in b) / len(b))
               for b in buckets.values()) / len(rows)


def score(cases, responses, kinds_by_case):
    """kinds_by_case: {case id: {match id: {adjustment name: 'amount'|'field'}}} from the validated requests."""
    rows, tp, n_pred, n_truth = [], 0, 0, 0
    expl_ok = expl_types_ok = expl_n = 0
    family, tags = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for case, resp in zip(cases, responses):
        for mid, truth in case["truth"].items():
            kinds = kinds_by_case[case["id"]][mid]
            truth_groups = {_key(g): g for g in truth["groups"]}
            pred = resp["answers"].get(mid, {}).get("groups", [])
            pred_keys = {_key(g) for g in pred}
            grouped = {k for g in pred for k in record_keys(g)}
            n_truth += len(truth_groups)
            for g in pred:
                k = _key(g)
                ok = k in truth_groups
                rows.append((g["p"], ok))
                n_pred += 1
                tp += ok
                if ok:
                    want, got = _explanation(truth_groups[k], kinds), _explanation(g, kinds)
                    if want or got:
                        expl_n += 1
                        expl_ok += want == got
                        expl_types_ok += _explanation(truth_groups[k], kinds, False) == _explanation(g, kinds, False)
            for k, g in truth_groups.items():
                family[g["family"]][0] += k in pred_keys
                family[g["family"]][1] += 1
                for tag in g.get("tags", []):   # slices a generator marks as hard (messy mode)
                    tags[tag][0] += k in pred_keys
                    tags[tag][1] += 1
            for s in truth["singles"]:
                family[s["family"]][0] += (s["side"], s["id"]) not in grouped
                family[s["family"]][1] += 1
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_truth if n_truth else 0.0
    threshold, accepted = auto_accept(rows, n_truth)
    return {
        "groups_truth": n_truth, "groups_predicted": n_pred,
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "auto_accept_at_99_precision": {"threshold": threshold, "share_of_truth_groups": round(accepted, 4)},
        "explanation_accuracy": round(expl_ok / expl_n, 4) if expl_n else None,
        "explanation_type_accuracy": round(expl_types_ok / expl_n, 4) if expl_n else None,
        "explanation_groups": expl_n,
        "ece": round(ece(rows), 4),
        "per_family": {f: {"correct": c, "total": t, "accuracy": round(c / t, 4)} for f, (c, t) in sorted(family.items())},
    } | ({"per_tag": {f: {"correct": c, "total": t, "accuracy": round(c / t, 4)} for f, (c, t) in sorted(tags.items())}}
         if tags else {})


def pairwise(test_pairs, groups):
    """Precision, recall and F1 on labelled (left, right, is_match) pairs: a pair is predicted a match when both records
    share a predicted group. This is the score published DeepMatcher results report, so it compares directly."""
    together = {(f, t) for g in groups for f in g["from"] for t in g["to"]}
    tp = sum(1 for a, b, y in test_pairs if y and (a, b) in together)
    fp = sum(1 for a, b, y in test_pairs if not y and (a, b) in together)
    fn = sum(1 for a, b, y in test_pairs if y and (a, b) not in together)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"pairs": len(test_pairs), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
