"""Assignment: pick one consistent set of groups from scored, overlapping candidates.

Maximises the sum of log-odds of the chosen groups with every record in at most one group (an integer program via
scipy.optimize.milp). Candidates with p <= 0.5 have no positive weight and are never chosen.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def record_keys(group):
    if "ids" in group:
        return {("ids", rid) for rid in group["ids"]}
    return {("from", rid) for rid in group["from"]} | {("to", rid) for rid in group["to"]}


def select(cands):
    """Indexes of the chosen candidates."""
    keep = [i for i, c in enumerate(cands) if c["p"] > 0.5]
    if not keep:
        return []
    keys = sorted({k for i in keep for k in record_keys(cands[i])}, key=repr)
    row = {k: j for j, k in enumerate(keys)}
    a = lil_matrix((len(keys), len(keep)))
    for col, i in enumerate(keep):
        for k in record_keys(cands[i]):
            a[row[k], col] = 1
    p = np.clip([cands[i]["p"] for i in keep], 0.5 + 1e-9, 1 - 1e-9)
    weight = np.log(p / (1 - p))
    res = milp(-weight, constraints=LinearConstraint(a.tocsr(), -np.inf, 1), integrality=np.ones(len(keep)),
               bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(f"assignment failed: {res.message}")
    return [keep[c] for c in np.flatnonzero(res.x > 0.5)]


def with_alternatives(cands, chosen, n=3):
    """The chosen groups, each carrying the next-best candidates that share a record with it."""
    keys = [record_keys(c) for c in cands]
    by_key = defaultdict(list)
    for j, ks in enumerate(keys):
        for k in ks:
            by_key[k].append(j)
    out = []
    for i in chosen:
        near = sorted({j for k in keys[i] for j in by_key[k]} - {i})   # candidate order, as a full scan would give
        rivals = sorted((cands[j] for j in near), key=lambda c: -c["p"])
        alts = [{k: c[k] for k in ("ids", "from", "to", "p") if k in c} for c in rivals[:n]]
        out.append({**cands[i], "alternatives": alts})
    return out
