"""Baselines that run with no model. `rules` is what most ERP matching does today: exact amounts, exact ids and names.

Every baseline takes (request, validated request, candidates by match id) and returns a response shaped like docs/api.md.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import ROUND_DOWN, Decimal
from itertools import combinations

from .block import _key_field
from .contract import CARDINALITIES, amount
from .solve import select, with_alternatives

_NORM = re.compile(r"[^0-9a-z]+")
_WORDS = re.compile(r"[0-9a-z]+")
_DIGITS = re.compile(r"\d{3,}")


def _norm(text):
    return _NORM.sub("", str(text).lower()) if text else ""


def _name_field(records):
    """A field called name or title (or ending in it, like Song_Name), else the table's most distinctive text field."""
    fields = {k for r in records for k in r if k != "id"}
    named = sorted((k for k in fields if "name" in k.lower() or "title" in k.lower()), key=lambda k: (len(k), k))
    return named[0] if named else _key_field(records)


def _rules_link(s, v, cands, max_size=3, pool=10):
    """With a balance: groups whose amounts sum exactly (within tolerance), no adjustments: one from record against up to
    three to records, and, when the cardinality allows, up to three from records against one to record.
    Without one: exact name or title matches (or the most distinctive field, if neither exists)."""
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    ftypes, ttypes = s["types"]
    groups = []
    if s["balance"] is not None:
        many_f, many_t = CARDINALITIES[s["cardinality"]]
        famt = {f: amount(src[f], s["balance"]["from"], ftypes) for f in src}
        tamt = {t: amount(dst[t], s["balance"]["to"], ttypes) for t in dst}
        for fid, tids in cands.items():
            for size in range(1, (max_size if many_t else 1) + 1):
                for combo in combinations(tids if size == 1 else tids[:pool], size):
                    total = sum(tamt[t] for t in combo)
                    if abs(total - famt[fid]) <= s["tolerance"]:
                        groups.append({"from": [fid], "to": list(combo), "p": 0.9 if size == 1 else 0.8,
                                       "adjustments": [], "open": {}, "residual": float(total - famt[fid])})
        if many_f:   # several from records against one to record (payments against an invoice)
            by_to = {}
            for fid, tids in cands.items():
                for rank, t in enumerate(tids):
                    by_to.setdefault(t, []).append((rank, fid))
            for t, fids in by_to.items():
                fids = [f for _, f in sorted(fids)][:pool]
                for size in range(2, max_size + 1):
                    for combo in combinations(fids, size):
                        paid = sum(famt[f] for f in combo)
                        if abs(tamt[t] - paid) <= s["tolerance"]:
                            groups.append({"from": list(combo), "to": [t], "p": 0.8, "adjustments": [], "open": {},
                                           "residual": float(tamt[t] - paid)})
    else:
        # No amounts to reconcile: match on an exactly equal name or title after dropping case and punctuation.
        fk, tk = _name_field(src.values()), _name_field(dst.values())
        for fid, tids in cands.items():
            for t in tids:
                a, b = _norm(src[fid].get(fk)), _norm(dst[t].get(tk))
                if a and a == b:
                    groups.append({"from": [fid], "to": [t], "p": 0.9, "adjustments": [], "alternatives": []})
    return _link_response(src, dst, cands, groups)


def _link_response(src, dst, cands, groups):
    """Pick one consistent set of the scored groups and list everything left over."""
    chosen = with_alternatives(groups, select(groups))
    placed_f = {f for g in chosen for f in g["from"]}
    placed_t = {t for g in chosen for t in g["to"]}
    unmatched = {
        "from": [{"id": f, "reason": "no_match" if cands.get(f) else "no_candidate"} for f in src if f not in placed_f],
        "to": [{"id": t, "reason": "no_match"} for t in dst if t not in placed_t],
    }
    return {"type": "match", "groups": chosen, "unmatched": unmatched}


def _ids(record):
    """Normalised values of id-like fields (tax_id, registry_id, ...)."""
    return {(k, _norm(v)) for k, v in record.items() if k.endswith("_id") and _norm(v)}


def _rules_dedupe(s, v, cands):
    """Same records when an id-like field (tax_id, registry_id) matches, or the name matches after dropping case and
    punctuation."""
    records = v["sets"][s["from"]]
    edges = []
    for a, tids in cands.items():
        for b in tids:
            ra, rb = records[a], records[b]
            if _ids(ra) & _ids(rb) or (_norm(ra.get("name")) and _norm(ra.get("name")) == _norm(rb.get("name"))):
                edges.append((a, b, None))

    def p_of(ids, _):
        seen = [x for rid in ids for x in _ids(records[rid])]
        return 0.95 if len(set(seen)) < len(seen) else 0.7
    return _dedupe_response(s, records, edges, p_of)


def _dedupe_response(s, records, edges, p_of):
    """Clusters from linked pairs (a, b, p), with p_of(ids, edge ps) as each cluster's p and field adjustments."""
    parent = {rid: rid for rid in records}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in edges:
        parent[find(a)] = find(b)
    clusters, ps = {}, {}
    for rid in records:
        clusters.setdefault(find(rid), []).append(rid)
    for a, _, p in edges:
        ps.setdefault(find(a), []).append(p)
    field_adj = [(name, a["field"]) for name, a in s["adjustments"].items() if a["kind"] == "field" and a["field"]]
    groups = []
    for root, ids in clusters.items():
        if len(ids) < 2:
            continue
        first = records[ids[0]]
        adj = [{"type": name, "on": rid, "field": field} for rid in ids[1:] for name, field in field_adj
               if records[rid].get(field) != first.get(field)]
        groups.append({"ids": ids, "p": p_of(ids, ps[root]), "adjustments": adj, "alternatives": []})
    return {"type": "dedupe", "groups": groups}


def rules(request, v, cands):
    answers = {mid: (_rules_dedupe if s["dedupe"] else _rules_link)(s, v, cands[mid])
               for mid, s in v["specs"].items()}
    return {"model": "baseline-rules", "answers": answers}


def splink(request, v, cands):
    """Splink (Fellegi-Sunter, MIT) as the scorer of the same candidate pairs, one comparison per short field: Jaro-Winkler
    for values of up to three words (names, prices, years), shared-word counts for longer ones (titles); u by random sampling, m by EM over the candidate pairs, no labels. Pairs above 0.5 go to the solver
    (links) or are clustered (dedupe). Settlement needs sums and adjustments, which Splink does not model."""
    import json

    import pyarrow as pa
    import splink.comparison_library as cl
    from splink import ColumnExpression, DuckDBAPI, Linker, SettingsCreator, block_on

    from .block import SHORT_FIELD, _long_fields

    answers = {}
    for mid, s in v["specs"].items():
        if s["balance"] is not None:
            raise ValueError("the splink baseline links records; it cannot reconcile amounts")
        src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
        fields = sorted(({k for r in src.values() for k in r} | {k for r in dst.values() for k in r}) - {"id"}
                        - _long_fields(src.values()) - _long_fields(dst.values()))
        if not fields:
            raise ValueError(f"the splink baseline needs a field averaging under {SHORT_FIELD} characters")

        def text(r, f):
            return None if r.get(f) is None else json.dumps(r[f]) if isinstance(r[f], (dict, list)) else str(r[f])

        words = {f: [len(_WORDS.findall(text(r, f).lower())) for r in (*src.values(), *dst.values()) if text(r, f)]
                 for f in fields}
        titles = {f for f, n in words.items() if n and sum(n) / len(n) > 3}

        def table(rows):
            return pa.Table.from_pylist(
                [{"uid": f"{rid}|{cand}", "id": rid, "cand": cand,
                  **{f: (sorted(set(_WORDS.findall(text(r, f).lower()))) if text(r, f) else None) if f in titles
                     else text(r, f) for f in fields}}
                 for rid, cand, r in rows],
                schema=pa.schema([("uid", pa.string()), ("id", pa.string()), ("cand", pa.string())]
                                 + [(f, pa.list_(pa.string()) if f in titles else pa.string()) for f in fields]))

        # One left row per candidate pair, joined on equality to the right record's own id: exactly the candidate pairs.
        db = DuckDBAPI()
        left = db.register(table([(f, t, src[f]) for f, ts in cands[mid].items() for t in ts]), table_name=f"l_{mid}")
        right = db.register(table([(t, t, r) for t, r in dst.items()]), table_name=f"r_{mid}")
        pairs = block_on("cand")
        settings = SettingsCreator(
            link_type="link_only", unique_id_column_name="uid", blocking_rules_to_generate_predictions=[pairs],
            comparisons=[cl.ArrayIntersectAtSizes(f, [4, 2, 1]) if f in titles
                         else cl.JaroWinklerAtThresholds(ColumnExpression(f).lower(), [0.92, 0.8]) for f in fields],
            # Splink only sees candidate pairs, so the prior is about one match among each record's candidates (no labels).
            probability_two_random_records_match=len(cands[mid]) / max(sum(map(len, cands[mid].values())), 1))
        linker = Linker([left, right], settings, log_level=40)
        linker.training.estimate_u_using_random_sampling(max_pairs=1e7, seed=0)
        linker.training.estimate_parameters_using_expectation_maximisation(pairs)
        scored = [(r["uid_l"].split("|")[0], r["uid_r"].split("|")[0], float(r["match_probability"]))
                  for r in linker.inference.predict().as_record_list()]
        if s["dedupe"]:
            edges = [(a, b, p) for a, b, p in scored if p > 0.5 and a != b]
            answers[mid] = _dedupe_response(s, src, edges, lambda ids, ps: min(ps))
        else:
            groups = [{"from": [a], "to": [b], "p": p, "adjustments": []} for a, b, p in scored]
            answers[mid] = _link_response(src, dst, cands[mid], groups)
    return {"model": "baseline-splink", "answers": answers}


_CENT = Decimal("0.01")
_STEP = Decimal("0.005")   # rates tried for a rate plus a flat adjustment: 0.5%, 1%, ... up to the adjustment's max_pct


def _signed_ok(spec_a, value):
    return not ((spec_a["sign"] == "deduct" and value < 0) or (spec_a["sign"] == "add" and value > 0))


def _explanations(s, dst, tids, gap, named):
    """Ways the request's own adjustments explain `gap` (to total minus from total) for these `to` records, simplest
    first: (complexity, adjustments, open). Bounded on purpose: one flat (per-group) adjustment, one rate shared by every
    `to` record (on the 0.5% grid, as real rates are), a grid rate plus one flat adjustment, or a partial payment left open on a single record that the
    `from` record names (otherwise any unexplained payment would be called partial). Where several adjustments could
    explain a gap, the one with the tightest limit for this group wins: the most specific explanation."""
    ttypes = s["types"][1]
    tol = s["tolerance"]
    flat = {n: a for n, a in s["adjustments"].items() if a["kind"] == "amount" and a["per"] == "group"}
    rated = {n: a for n, a in s["adjustments"].items() if a["kind"] == "amount" and a["per"] == "to" and a["max_pct"]}
    totals = sum(amount(dst[t], s["balance"]["to"], ttypes) for t in tids)

    def flat_ok(name, value):
        a = flat[name]
        cap = min(c for c in (a["max"], a["max_pct"] * totals if a["max_pct"] else None) if c is not None)
        return _signed_ok(a, value) and abs(value) <= cap, cap

    if abs(gap) <= tol:
        yield 0, [], {}
    fits = sorted(((cap, n) for n in flat for ok, cap in [flat_ok(n, gap.quantize(_CENT))] if ok))
    for _, n in fits[:1]:   # the tightest limit that covers the gap: the most specific explanation
        yield 1, [{"type": n, "amount": float(gap.quantize(_CENT))}], {}
    def rated_cap(n):
        bases = [amount(dst[t], rated[n]["of"], ttypes) for t in tids]
        return rated[n]["max_pct"] * sum(bases) if all(b is not None and b > 0 for b in bases) else None
    for n in sorted((n for n in rated if rated_cap(n) is not None), key=rated_cap):
        a = rated[n]
        bases = {t: amount(dst[t], a["of"], ttypes) for t in tids}
        rate = (gap / sum(bases.values()) / _STEP).quantize(Decimal(1)) * _STEP   # rates are round: snap to the grid
        parts = {t: (b * rate).quantize(_CENT, rounding=ROUND_DOWN) for t, b in bases.items()}
        if 0 < rate <= a["max_pct"] and abs(gap - sum(parts.values())) <= tol:
            yield 2, [{"type": n, "on": t, "amount": float(v)} for t, v in parts.items()], {}
            return
        fits, r = [], _STEP
        while r <= a["max_pct"]:   # every grid rate, then the most specific fit (not the first: a low rate leaves a
            parts = {t: (b * r).quantize(_CENT, rounding=ROUND_DOWN) for t, b in bases.items()}   # remainder FX covers)
            rest = (gap - sum(parts.values())).quantize(_CENT)
            if abs(rest) > tol:
                fits += [(cap, abs(rest), r, f, parts, rest) for f in flat for ok, cap in [flat_ok(f, rest)] if ok]
            r += _STEP
        for _, _, _, f, parts, rest in sorted(fits, key=lambda x: x[:3])[:1]:
            yield 3, [{"type": n, "on": t, "amount": float(v)} for t, v in parts.items()] + [{"type": f, "amount": float(rest)}], {}
    if s["allow_partial"] and named and len(tids) == 1 and gap > tol:
        yield 4, [], {tids[0]: float(gap)}


def _amounts(types):
    """amount() memoised by record and field for one call over a request's records (they live for the whole call)."""
    memo = {}

    def amt(record, field):
        key = (id(record), field)
        if key not in memo:
            memo[key] = amount(record, field, types)
        return memo[key]
    return amt


def _explanation_options(s, dst, tids, gap, amt=None):
    """Every explanation of `gap` from the request's own adjustments, for a model to choose among when the terms are not
    in a table (they may be in a note): exact; one flat adjustment; one rate on every `to` record (0.5% grid); a grid rate
    plus a bank-fee-sized flat remainder. (complexity, adjustments, open, p offset), simplest first."""
    tt, tol = s["types"][1], s["tolerance"]
    amt = amt or _amounts(tt)
    flat = {n: a for n, a in s["adjustments"].items() if a["kind"] == "amount" and a["per"] == "group"}
    rated = {n: a for n, a in s["adjustments"].items() if a["kind"] == "amount" and a["per"] == "to" and a["max_pct"]}
    totals = sum(amt(dst[t], s["balance"]["to"]) for t in tids)
    caps = {n: min(c for c in (a["max"], a["max_pct"] * totals if a["max_pct"] else None) if c is not None) for n, a in flat.items()}
    ok = lambda n, x: _signed_ok(flat[n], x) and abs(x) <= caps[n]
    if abs(gap) <= tol:
        return [(0, [], {}, 0)]
    out = [(1, [{"type": n, "amount": float(gap.quantize(_CENT))}], {}, 0) for n in flat if ok(n, gap.quantize(_CENT))]
    for n, a in rated.items():
        bases = {t: amt(dst[t], a["of"]) for t in tids}
        if not all(b is not None and b > 0 for b in bases.values()):
            continue
        r = _STEP
        while r <= a["max_pct"]:
            parts = {t: (b * r).quantize(_CENT, rounding=ROUND_DOWN) for t, b in bases.items()}
            adj = [{"type": n, "on": t, "amount": float(x)} for t, x in parts.items()]
            rest = (gap - sum(parts.values())).quantize(_CENT)
            if abs(rest) <= tol:
                out.append((1, adj, {}, 0))
            else:
                fee = min((caps[f], f) for f in flat if ok(f, rest)) if any(ok(f, rest) for f in flat) else None
                if fee and rest > 0 and rest <= caps[fee[1]] and fee[0] == min(caps.values()):   # the tightest flat cap only
                    out.append((2, adj + [{"type": fee[1], "amount": float(rest)}], {}, float(rest / fee[0])))
            r += _STEP
    return out


def _search_link(s, v, cands, max_size=3, pool=10):
    """`rules` plus bounded search over the request's adjustments: every group of one `from` record and up to three of
    its candidates, each explained by the simplest valid adjustment set; several `from` records against one `to` only by
    exact sum (as in `rules`). p falls with complexity and group size and rises when the record's text names every `to`
    record's number. The solver then picks one consistent set."""
    if s["balance"] is None:
        return _rules_link(s, v, cands)
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    ftypes, ttypes = s["types"]
    many_f, many_t = CARDINALITIES[s["cardinality"]]
    famt = {f: amount(src[f], s["balance"]["from"], ftypes) for f in src}
    tamt = {t: amount(dst[t], s["balance"]["to"], ttypes) for t in dst}
    base_p = [0.95, 0.9, 0.88, 0.85, 0.75]
    groups = []
    for fid, tids in cands.items():
        text = " ".join(str(x) for x in src[fid].values())
        digits = set(_DIGITS.findall(text))
        for size in range(1, (max_size if many_t else 1) + 1):
            for combo in combinations(tids if size == 1 else tids[:pool], size):
                gap = sum(tamt[t] for t in combo) - famt[fid]
                named = all(set(_DIGITS.findall(t)) & digits for t in combo)
                for level, adj, open_ in _explanations(s, dst, list(combo), gap, named):
                    p = min(0.99, base_p[level] - 0.02 * (size - 1) + (0.04 if named else 0))
                    residual = gap - sum(Decimal(str(a["amount"])) for a in adj) - sum(Decimal(str(x)) for x in open_.values())
                    groups.append({"from": [fid], "to": list(combo), "p": round(p, 4), "adjustments": adj, "open": open_,
                                   "residual": float(residual)})
                    break   # the simplest explanation of this group only
    if many_f:
        exact = _rules_link(s, v, cands, max_size, pool)["groups"]
        groups += [{k: g[k] for k in ("from", "to", "p", "adjustments", "open", "residual")} for g in exact if len(g["from"]) > 1]
    return _link_response(src, dst, cands, groups)


def search(request, v, cands):
    answers = {mid: (_rules_dedupe if s["dedupe"] else _search_link)(s, v, cands[mid])
               for mid, s in v["specs"].items()}
    return {"model": "baseline-search", "answers": answers}


_TERMS_ADJ = ("withholding_tax", "early_payment_discount", "bank_fee", "fx_difference")
# The `customer_notes` phrasings a rules engine written from the train split would know (generate._terms_note styles tds,
# wht and plain; the three rename sentences). The held-out "2/10 net 30" notation is deliberately not parsed.
_NOTE_TERMS = [re.compile(r"TDS at (?P<w>[\d.]+)% of taxable value\. (?P<d>[\d.]+)% discount if paid within (?P<n>\d+) days"),
               re.compile(r"Pays net of (?P<w>[\d.]+)% WHT\. Prompt-payment discount (?P<d>[\d.]+)% \((?P<n>\d+) days\)"),
               re.compile(r"Withholding tax: (?P<w>[\d.]+)%\. Early payment: (?P<d>[\d.]+)% off within (?P<n>\d+) days")]
_NOTE_OLD = [re.compile(r"Formerly (?P<old>.+)\.$"), re.compile(r"Previously (?P<old>.+); renamed \d{4}\.$"),
             re.compile(r"Name changed from (?P<old>.+) in \d{4}\.$")]


def _context(v):
    """(other names by customer: parent and former names; terms by customer: `customer_terms` rows, then terms parsed
    from `customer_notes` for customers without a row)."""
    others, terms = {}, {r["customer"]: r for r in v["sets"].get("customer_terms", {}).values()}
    for r in v["sets"].get("customer_parents", {}).values():
        others.setdefault(r["child"], []).append(r["parent"])
    for r in v["sets"].get("customer_notes", {}).values():
        note, c = str(r.get("note", "")), r.get("customer")
        for rx in _NOTE_OLD:
            if m := rx.search(note):
                others.setdefault(c, []).append(m.group("old"))
        for rx in _NOTE_TERMS:
            if (m := rx.search(note)) and c not in terms:
                terms[c] = {"customer": c, "withholding_rate": Decimal(m.group("w")) / 100,
                            "discount_pct": Decimal(m.group("d")) / 100, "discount_days": int(m.group("n"))}
    return others, terms


def _party(pay, inv, others):
    """A text value of the payment, without case, punctuation or a leading M/S, starts the invoice customer's name or
    its parent's (payer fields: upper case, legal suffix dropped), or contains its first six letters (bank narrations,
    where the name is abbreviated and cut short). `others`: parent and former names by customer (`_context`)."""
    names = [inv.get("customer")] + others.get(inv.get("customer"), [])
    names = [_norm(n) for n in names if n]
    if not names:
        return True   # no customer on the record (a ledger entry): party unknown, so not a reason to drop it
    for v in pay.values():
        if isinstance(v, str):
            x = _norm(v)
            x = x[2:] if x.startswith("ms") else x
            if len(x) >= 4 and any(n.startswith(x) or n[:6] in x for n in names if len(n) >= 6):
                return True   # the payer field starts the name, or a narration holds the name's first six letters
    return False


def _terms_explanation(s, pay, invs, gap, named, terms, amt=None):
    """The simplest explanation of `gap` under the customer's own terms, read as the request's criteria state them:
    withholding at the customer's `withholding_rate` of the base; a discount at `discount_pct` only within
    `discount_days`, and a discount taken later left open; then withholding plus a bank fee, a fee, an FX gap, a partial
    payment on a named invoice. (complexity, adjustments, open) or None."""
    if abs(gap) <= s["tolerance"]:
        return 0, [], {}
    a, tol, tt = s["adjustments"], s["tolerance"], s["types"][1]
    amt = amt or _amounts(tt)
    t = terms[invs[0]["customer"]]
    paid_on = date.fromisoformat(pay["date"])
    tot = {i["id"]: amt(i, s["balance"]["to"]) for i in invs}
    wh = {i["id"]: (amt(i, a["withholding_tax"]["of"]) * Decimal(str(t["withholding_rate"]))).quantize(_CENT)
          for i in invs}
    within = all((paid_on - date.fromisoformat(i["date"])).days <= t["discount_days"] for i in invs)
    disc = {k: (x * Decimal(str(t["discount_pct"]))).quantize(_CENT, rounding=ROUND_DOWN) for k, x in tot.items()}
    W = [{"type": "withholding_tax", "on": k, "amount": float(x)} for k, x in wh.items()]
    if abs(gap - sum(wh.values())) <= tol:
        return 1, W, {}
    if abs(gap - sum(disc.values())) <= tol:
        if within:
            return 1, [{"type": "early_payment_discount", "on": k, "amount": float(x)} for k, x in disc.items()], {}
        if len(invs) == 1:
            return 2, [], {invs[0]["id"]: float(gap)}   # discount taken after the window: a short payment, left open
    rest = (gap - sum(wh.values())).quantize(_CENT)
    fee_max = a["bank_fee"]["max"]
    if tol < rest <= fee_max:
        return 2, W + [{"type": "bank_fee", "amount": float(rest)}], {}
    if 0 < gap <= fee_max:
        return 1, [{"type": "bank_fee", "amount": float(gap.quantize(_CENT))}], {}
    if abs(gap) <= a["fx_difference"]["max_pct"] * sum(tot.values()):
        return 2, [{"type": "fx_difference", "amount": float(gap.quantize(_CENT))}], {}
    if s["allow_partial"] and named and len(invs) == 1 and gap > tol:
        return 3, [], {invs[0]["id"]: float(gap)}
    return None


def _terms_groups(s, v, cands, hard_party=True, pool=10):
    """Scored groups of one `from` record and up to three same-customer `to` records dated on or before it, each with its
    simplest explanation (customer terms when the request has `customer_terms` and the cash recipe's adjustments, else
    `search`'s), up to the size the cardinality allows. hard_party=True drops `to` records whose customer is not the payer
    or that are dated after the payment (the `terms` baseline); False keeps them at a lower p, so a model can judge them
    (the proposer)."""
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    ft, tt = s["types"]
    parents, terms = _context(v)
    use_terms = bool(terms) and all(n in s["adjustments"] for n in _TERMS_ADJ)
    amt = _amounts(tt)
    base_p = [0.97, 0.93, 0.9, 0.8, 0.75]
    groups = []
    sizes = (1, 2, 3) if CARDINALITIES[s["cardinality"]][1] else (1,)
    for fid, tids in cands.items():
        pay = src[fid]
        early = {t for t in tids if str(dst[t].get("date", "")) > str(pay.get("date", ""))}   # dated after the payment
        dated = [t for t in tids if hard_party is False or t not in early]
        party = {t: _party(pay, dst[t], parents) for t in dated}
        ok = [t for t in dated if party[t]] + ([] if hard_party else [t for t in dated if not party[t]])
        digits = set(_DIGITS.findall(" ".join(str(x) for x in pay.values())))
        paid = amount(pay, s["balance"]["from"], ft)
        for size in sizes:
            for combo in combinations(ok if size == 1 else ok[:pool], size):
                invs = [dst[t] for t in combo]
                if len({i.get("customer") for i in invs}) > 1:
                    continue
                gap = sum(amt(i, s["balance"]["to"]) for i in invs) - paid
                named = all(set(_DIGITS.findall(t)) & digits for t in combo)
                if use_terms and invs[0].get("customer") in terms:
                    e = _terms_explanation(s, pay, invs, gap, named, terms, amt)
                    found = [(*e, 0)] if e else []
                elif hard_party:
                    found = [(*e, 0) for e in _explanations(s, dst, list(combo), gap, named)][:1]
                else:   # terms unknown to code: offer every valid explanation and let the model read the notes
                    found = _explanation_options(s, dst, list(combo), gap, amt)
                if not hard_party and s["allow_partial"] and size == 1 and gap > s["tolerance"]:
                    found.append((4, [], {combo[0]: float(gap)}, 0))   # a short payment left open, named or not
                for level, adj, open_, worse in found:
                    p = (base_p[level] - 0.02 * (size - 1) + (0.02 if named else 0) - (0 if party[combo[0]] else 0.3)
                         - 0.05 * worse - (0.2 if early & set(combo) else 0))
                    residual = gap - sum(Decimal(str(x["amount"])) for x in adj) - sum(Decimal(str(x)) for x in open_.values())
                    groups.append({"from": [fid], "to": list(combo), "p": round(min(p, 0.99), 4), "adjustments": adj,
                                   "open": open_, "residual": float(residual)})
    return groups


def terms(request, v, cands):
    """A rules engine hand-written for the cash-application recipe, as an integrator writes one per customer: `search`
    plus the party, date and customer-terms conditions the request's criteria state in words. Unlike the other baselines
    it reads named fields (`customer`, `date`, `customer_parents`, `customer_terms`, and the train-style phrasings of
    `customer_notes`), so it says what code alone does
    when the context is structured; it is no evidence for other request shapes."""
    answers = {}
    for mid in cands:
        s = v["specs"][mid]
        if s["dedupe"] or s["balance"] is None:
            answers[mid] = (_rules_dedupe if s["dedupe"] else _rules_link)(s, v, cands[mid])
            continue
        groups = _terms_groups(s, v, cands[mid])
        if CARDINALITIES[s["cardinality"]][0]:
            exact = _rules_link(s, v, cands[mid])["groups"]
            groups += [{k: g[k] for k in ("from", "to", "p", "adjustments", "open", "residual")} for g in exact if len(g["from"]) > 1]
        answers[mid] = _link_response(v["sets"][s["from"]], v["sets"][s["to"]], cands[mid], groups)
    return {"model": "baseline-terms", "answers": answers}


def proposals(s, v, cands, n=23):
    """{from id: its n best checker-valid groups, best first}: the options a model would choose among (party kept soft)."""
    out = {}
    for g in _terms_groups(s, v, cands, hard_party=False):
        out.setdefault(g["from"][0], []).append(g)
    return {f: sorted(gs, key=lambda g: -g["p"])[:n] for f, gs in out.items()}


BASELINES = {"rules": rules, "search": search, "splink": splink, "terms": terms}
