"""The Matchev contract (docs/api.md): request validation and the deterministic answer checker.

Nothing here calls a model. `validate_request` normalizes a request or raises RequestError (HTTP 400).
`check_answers` lists every guarantee a response breaks; an empty list is the only passing result.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

# cardinality -> (from side may hold many, to side may hold many)
CARDINALITIES = {"1:1": (False, False), "1:N": (False, True), "N:1": (True, False), "N:M": (True, True)}
TYPES = {"text", "name", "id", "address", "money", "number", "date", "datetime", "currency"}
REASONS = {"no_candidate", "no_match", "ambiguous", "over_tolerance", "rule_failed", "unverified"}
PERS = {"group", "to", "from"}
SIGNS = {"deduct", "add", "either"}

_CMP = re.compile(r"^from\.([\w.]+)\s*(=|!=|<=|>=|<|>)\s*to\.([\w.]+)$")
_WITHIN = re.compile(r"^from\.([\w.]+)\s+within\s+(\d+(?:\.\d+)?)d?\s+of\s+to\.([\w.]+)$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T")
_OPS = {"=": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
        "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


class RequestError(ValueError):
    """A request that can't be run (HTTP 400)."""


def get(record, path):
    for part in path.split("."):
        if not isinstance(record, dict):
            return None
        record = record.get(part)
    return record


def coerce(raw, typ=None):
    """JSON value -> Decimal, date, datetime or the raw value. Raises ValueError when a typed value doesn't parse."""
    if raw is None or isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        value = Decimal(str(raw))
    elif not isinstance(raw, str):
        return raw
    elif typ in ("money", "number"):
        try:
            value = Decimal(raw.replace(",", "").replace(" ", ""))
        except InvalidOperation:
            raise ValueError(f"{raw!r} is not a number") from None
    elif typ == "date" or (typ is None and _ISO_DATE.match(raw)):
        return date.fromisoformat(raw)
    elif typ == "datetime" or (typ is None and _ISO_DATETIME.match(raw)):
        return datetime.fromisoformat(raw)
    else:
        return raw
    if not value.is_finite():
        raise ValueError(f"{raw!r} is not a finite number")
    return value


def amount(record, field, types):
    """The Decimal a checker reads from `field`, or None when it is missing or not a number."""
    try:
        value = coerce(get(record, field), types.get(field))
    except ValueError:
        return None
    return value if isinstance(value, Decimal) else None


def rule_holds(rule, a, b, a_types, b_types):
    """A rule over a missing or incomparable value fails: a hard rule never passes by default."""
    kind, fa, arg, fb = rule
    try:
        va, vb = coerce(get(a, fa), a_types.get(fa)), coerce(get(b, fb), b_types.get(fb))
    except ValueError:
        return False
    if va is None or vb is None:
        return False
    if kind == "cmp":
        try:
            return bool(_OPS[arg](va, vb))
        except TypeError:
            return False
    if isinstance(va, date) and isinstance(vb, date):
        if isinstance(va, datetime) and isinstance(vb, datetime):
            return abs((va - vb).total_seconds()) <= float(arg) * 86400
        va = va.date() if isinstance(va, datetime) else va
        vb = vb.date() if isinstance(vb, datetime) else vb
        return abs((va - vb).days) <= arg
    if isinstance(va, Decimal) and isinstance(vb, Decimal):
        return abs(va - vb) <= arg
    return False


def _rule(text, where):
    if isinstance(text, str):
        if m := _CMP.match(text.strip()):
            return ("cmp", m.group(1), m.group(2), m.group(3))
        if m := _WITHIN.match(text.strip()):
            return ("within", m.group(1), Decimal(m.group(2)), m.group(3))
    raise RequestError(f"{where}: can't read rule {text!r}; use 'from.<field> <op> to.<field>' "
                       "or 'from.<field> within <n> of to.<field>'")


def _number_field(records, field, types, where):
    for rid, r in records.items():
        try:
            value = coerce(get(r, field), types.get(field))
        except ValueError as e:
            raise RequestError(f"{where}: record {rid!r}: {e}") from None
        if not isinstance(value, Decimal):
            raise RequestError(f"{where}: record {rid!r} has no number in `{field}`")


def _parse_field(records, field, types, where):
    for rid, r in records.items():
        try:
            coerce(get(r, field), types.get(field))
        except ValueError as e:
            raise RequestError(f"{where}: record {rid!r}: {e}") from None


def _limit(value, where, low=Decimal(0), high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"{where} must be a number")
    d = Decimal(str(value))
    if d < low or (high is not None and d > high):
        raise RequestError(f"{where} is out of range")
    return d


def _adjustment(name, a, spec, sets, schema, where):
    w = f"{where}.adjustments.{name}"
    if isinstance(a, str):
        return {"kind": "field", "field": None}
    if not isinstance(a, dict):
        raise RequestError(f"{w} must be a string or an object")
    if "field" in a:
        return {"kind": "field", "field": a["field"]}
    has_limit = "max" in a or "max_pct" in a
    if spec["balance"] is None:
        if has_limit or "per" in a or "sign" in a:
            raise RequestError(f"{w}: an amount adjustment needs `balance`")
        return {"kind": "field", "field": None}
    if not has_limit:
        raise RequestError(f"{w}: an amount adjustment needs a limit (`max`, or `max_pct` with `of`)")
    per, sign = a.get("per", "group"), a.get("sign", "deduct")
    if per not in PERS:
        raise RequestError(f"{w}.per must be one of {sorted(PERS)}")
    if sign not in SIGNS:
        raise RequestError(f"{w}.sign must be one of {sorted(SIGNS)}")
    out = {"kind": "amount", "per": per, "sign": sign, "max": None, "max_pct": None, "of": None}
    if "max" in a:
        out["max"] = _limit(a["max"], f"{w}.max")
    if "max_pct" in a:
        out["max_pct"] = _limit(a["max_pct"], f"{w}.max_pct", high=Decimal(1))
        if not isinstance(a.get("of"), str):
            raise RequestError(f"{w}: `max_pct` needs `of`, the field it is a share of")
        side = spec["from"] if per == "from" else spec["to"]
        _number_field(sets[side], a["of"], schema.get(side, {}), f"{w}.of")
        out["of"] = a["of"]
    return out


def _group_ref(g, spec, sets, where):
    if not isinstance(g, dict):
        raise RequestError(f"{where} entries must be objects")
    sides = [("ids", spec["from"])] if spec["dedupe"] else [("from", spec["from"]), ("to", spec["to"])]
    out = {}
    for key, set_name in sides:
        ids = g.get(key)
        if not isinstance(ids, list) or not ids:
            raise RequestError(f"{where}: each entry needs `{key}`")
        for rid in ids:
            if rid not in sets[set_name]:
                raise RequestError(f"{where}: unknown id {rid!r} in `{set_name}`")
        out[key] = set(ids)
    if not isinstance(g.get("adjustments", []), list) or not isinstance(g.get("open", {}), dict):
        raise RequestError(f"{where}: `adjustments` must be a list and `open` an object")
    out["adjustments"], out["open"] = g.get("adjustments") or [], g.get("open") or {}   # used by `confirmed` only
    return out


def _spec(mid, m, sets, schema):
    where = f"matches.{mid}"
    if not isinstance(m, dict):
        raise RequestError(f"{where} must be an object")
    for side in ("from", "to"):
        if m.get(side) not in sets:
            raise RequestError(f"{where}.{side}: unknown set {m.get(side)!r}")
    dedupe = m["from"] == m["to"]
    card = None if dedupe else m.get("cardinality")
    if not dedupe and card not in CARDINALITIES:
        raise RequestError(f"{where}.cardinality must be one of {sorted(CARDINALITIES)}")
    if not m.get("instructions"):
        raise RequestError(f"{where}.instructions is required")
    criteria = m.get("criteria") or {}
    if not isinstance(criteria, dict):
        raise RequestError(f"{where}.criteria must be an object")
    ftypes, ttypes = schema.get(m["from"], {}), schema.get(m["to"], {})
    rules = m.get("rules") or []
    if not isinstance(rules, list):
        raise RequestError(f"{where}.rules must be a list")
    rules = [_rule(r, f"{where}.rules") for r in rules]
    for _, fa, _, fb in rules:
        _parse_field(sets[m["from"]], fa, ftypes, f"{where}.rules")
        _parse_field(sets[m["to"]], fb, ttypes, f"{where}.rules")
    balance = m.get("balance")
    if balance is not None:
        if dedupe:
            raise RequestError(f"{where}: a dedupe has no `balance`")
        if not isinstance(balance, dict) or not all(isinstance(balance.get(k), str) for k in ("from", "to")):
            raise RequestError(f"{where}.balance must be {{\"from\": field, \"to\": field}}")
        _number_field(sets[m["from"]], balance["from"], ftypes, f"{where}.balance")
        _number_field(sets[m["to"]], balance["to"], ttypes, f"{where}.balance")
    allow_partial = m.get("allow_partial", False)
    if not isinstance(allow_partial, bool):
        raise RequestError(f"{where}.allow_partial must be true or false")
    if allow_partial and balance is None:
        raise RequestError(f"{where}: `allow_partial` needs `balance`")
    spec = {"id": mid, "from": m["from"], "to": m["to"], "dedupe": dedupe, "cardinality": card,
            "criteria": criteria, "rules": rules, "balance": balance, "allow_partial": allow_partial,
            "tolerance": _limit(m.get("tolerance", 0), f"{where}.tolerance"),
            "types": (ftypes, ttypes)}
    adjustments = m.get("adjustments") or {}
    if not isinstance(adjustments, dict):
        raise RequestError(f"{where}.adjustments must be an object")
    spec["adjustments"] = {n: _adjustment(n, a, spec, sets, schema, where) for n, a in adjustments.items()}
    for key in ("confirmed", "rejected"):
        refs = m.get(key) or []
        if not isinstance(refs, list):
            raise RequestError(f"{where}.{key} must be a list")
        spec[key] = [_group_ref(g, spec, sets, f"{where}.{key}") for g in refs]
    return spec


def validate_request(req):
    """Normalize a request: {"sets": {name: {id: record}}, "schema": ..., "specs": {match_id: spec}}."""
    if not isinstance(req, dict):
        raise RequestError("the request must be a JSON object")
    if not isinstance(req.get("model"), str) or not req["model"]:
        raise RequestError("`model` is required")
    raw_sets = req.get("sets")
    if not isinstance(raw_sets, dict) or not raw_sets:
        raise RequestError("`sets` must be a non-empty object")
    schema = req.get("schema") or {}
    if not isinstance(schema, dict):
        raise RequestError("`schema` must be an object")
    for set_name, fields in schema.items():
        if set_name not in raw_sets or not isinstance(fields, dict):
            raise RequestError(f"schema.{set_name}: unknown set")
        for field, typ in fields.items():
            if typ not in TYPES:
                raise RequestError(f"schema.{set_name}.{field}: type must be one of {sorted(TYPES)}")
    sets = {}
    for name, records in raw_sets.items():
        if not isinstance(records, list):
            raise RequestError(f"sets.{name} must be a list")
        index = {}
        for r in records:
            if not isinstance(r, dict) or "id" not in r:
                raise RequestError(f"every record in `{name}` needs an `id`")
            rid = r["id"]
            if isinstance(rid, bool) or not isinstance(rid, (str, int)):
                raise RequestError(f"sets.{name}: ids must be strings or integers")
            if rid in index:
                raise RequestError(f"sets.{name}: duplicate id {rid!r}")
            index[rid] = r
        sets[name] = index
    matches = req.get("matches")
    if not isinstance(matches, dict) or not matches:
        raise RequestError("`matches` must be a non-empty object")
    return {"sets": sets, "schema": schema,
            "specs": {mid: _spec(mid, m, sets, schema) for mid, m in matches.items()}}


def _dec(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return Decimal(str(value))


def _prob(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def _ids(value):
    return value if isinstance(value, list) else None


def _check_group(gi, g, s, v, errs):
    """Checks one group. Returns its (from ids, to ids) for the cross-group checks, or None if unreadable."""
    def err(msg):
        errs.append(f"group {gi}: {msg}")

    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    ftypes, ttypes = s["types"]
    if s["dedupe"]:
        ids = _ids(g.get("ids"))
        if not ids or len(ids) < 2:
            err("a dedupe group needs at least two `ids`")
            return None
        fids = tids = ids
        pairs = [(a, b) for a in ids for b in ids if a != b]
    else:
        fids, tids = _ids(g.get("from")), _ids(g.get("to"))
        if not fids or not tids:
            err("a group needs ids in `from` and `to`")
            return None
        many_f, many_t = CARDINALITIES[s["cardinality"]]
        if (len(fids) > 1 and not many_f) or (len(tids) > 1 and not many_t):
            err(f"breaks cardinality {s['cardinality']}")
        pairs = [(a, b) for a in fids for b in tids]
    for side_ids, records, name in ((fids, src, s["from"]), (tids, dst, s["to"])):
        for rid in side_ids:
            if rid not in records:
                err(f"unknown id {rid!r} in `{name}`")
        if len(set(map(repr, side_ids))) != len(side_ids):
            err("an id appears twice in the group")
    if any(rid not in src for rid in fids) or any(rid not in dst for rid in tids):
        return None
    if not _prob(g.get("p")):
        err("`p` must be a number from 0 to 1")
    crit = g.get("criteria") or {}
    for name, value in crit.items() if isinstance(crit, dict) else []:
        if name not in s["criteria"]:
            err(f"criterion {name!r} is not in the request")
        elif not _prob(value):
            err(f"criterion {name!r} must be from 0 to 1")
    for rule in s["rules"]:
        for a, b in pairs:
            if not rule_holds(rule, src[a], dst[b], ftypes, ttypes):
                err(f"breaks rule {rule[1]} {rule[2]} {rule[3]} for {a!r}, {b!r}")
    for alt in g.get("alternatives") or []:
        for key, records in (("ids", src), ("from", src), ("to", dst)):
            if any(rid not in records for rid in _ids(alt.get(key)) or []):
                err(f"an alternative holds an unknown id in `{key}`")

    members = set(fids) | set(tids)
    sums = Counter()
    for a in g.get("adjustments") or []:
        spec_a = s["adjustments"].get(a.get("type"))
        if spec_a is None:
            err(f"adjustment type {a.get('type')!r} is not in the request")
            continue
        if spec_a["kind"] == "field":
            if a.get("on") not in members:
                err(f"field adjustment {a['type']!r} must name a group member in `on`")
            if "amount" in a:
                err(f"field adjustment {a['type']!r} has an amount")
            if spec_a["field"] and a.get("field") not in (None, spec_a["field"]):
                err(f"adjustment {a['type']!r} is for field {spec_a['field']!r}")
            continue
        value = _dec(a.get("amount"))
        if value is None:
            err(f"adjustment {a['type']!r} needs a number `amount`")
            continue
        if (spec_a["sign"] == "deduct" and value < 0) or (spec_a["sign"] == "add" and value > 0):
            err(f"adjustment {a['type']!r} has the wrong sign")
        on = a.get("on")
        if spec_a["per"] == "group" and on is not None:
            err(f"adjustment {a['type']!r} applies to the whole group; drop `on`")
        if spec_a["per"] == "to" and on not in tids:
            err(f"adjustment {a['type']!r} must name a `to` record in `on`")
        if spec_a["per"] == "from" and on not in fids:
            err(f"adjustment {a['type']!r} must name a `from` record in `on`")
        sums[(a["type"], on)] += value
    for (name, on), total in sums.items():
        spec_a = s["adjustments"][name]
        if spec_a["max"] is not None and abs(total) > spec_a["max"]:
            err(f"adjustment {name!r} is over its max")
        if spec_a["max_pct"] is not None:
            side_types = ftypes if spec_a["per"] == "from" else ttypes
            if spec_a["per"] == "group":
                base = sum((amount(dst[t], spec_a["of"], ttypes) for t in tids), Decimal(0))
            else:
                base = amount((src if spec_a["per"] == "from" else dst).get(on, {}), spec_a["of"], side_types)
            if base is None or abs(total) > spec_a["max_pct"] * abs(base):
                err(f"adjustment {name!r} is over its max_pct of `{spec_a['of']}`")

    open_ = g.get("open") or {}
    if s["balance"] is None:
        if "residual" in g or open_:
            err("`residual` and `open` only exist with `balance`")
        return fids, tids
    if open_ and not s["allow_partial"]:
        err("`open` needs allow_partial")
    open_total = Decimal(0)
    for rid, value in open_.items() if isinstance(open_, dict) else []:
        value = _dec(value)
        cap = amount(dst[rid], s["balance"]["to"], ttypes) if rid in tids else None
        if cap is None or value is None or value < 0 or value > cap:
            err(f"`open` for {rid!r} must be between 0 and that record's amount")
        else:
            open_total += value
    from_total = sum((amount(src[f], s["balance"]["from"], ftypes) for f in fids), Decimal(0))
    to_total = sum((amount(dst[t], s["balance"]["to"], ttypes) for t in tids), Decimal(0))
    residual = to_total - sum(sums.values(), Decimal(0)) - open_total - from_total
    reported = _dec(g.get("residual"))
    if reported is None:
        err("`residual` is missing")
    elif reported != residual:
        err(f"`residual` is {reported} but the records give {residual}")
    if abs(residual) > s["tolerance"]:
        err(f"residual {residual} is over the tolerance")
    return fids, tids


def _check_match(s, ans, v):
    errs = []
    want = "dedupe" if s["dedupe"] else "match"
    if not isinstance(ans, dict) or ans.get("type") != want:
        return [f"type must be {want!r}"]
    groups = ans.get("groups")
    if not isinstance(groups, list):
        return ["`groups` is missing"]
    placed = {"from": Counter(), "to": Counter()}
    seen = []
    for gi, g in enumerate(groups):
        out = _check_group(gi, g if isinstance(g, dict) else {}, s, v, errs)
        if out is None:
            continue
        fids, tids = out
        seen.append((set(fids), set(tids)))
        placed["from"].update(fids)
        if not s["dedupe"]:
            placed["to"].update(tids)
    for side, counts in placed.items():
        for rid, n in counts.items():
            if n > 1:
                errs.append(f"{side} record {rid!r} is in {n} groups")
    for ref in s["confirmed"]:
        want_ids = (ref["ids"], ref["ids"]) if s["dedupe"] else (ref["from"], ref["to"])
        if want_ids not in seen:
            errs.append("a confirmed group is missing or changed")
    for ref in s["rejected"]:
        for f, t in seen:
            hit = len(ref["ids"] & f) >= 2 if s["dedupe"] else (ref["from"] & f and ref["to"] & t)
            if hit:
                errs.append("a group holds a rejected pair")
    if s["dedupe"]:
        return errs
    unmatched = ans.get("unmatched")
    if not isinstance(unmatched, dict):
        return errs + ["`unmatched` is missing"]
    for side in ("from", "to"):
        records = v["sets"][s[side]]
        listed = Counter()
        for u in unmatched.get(side) or []:
            rid = u.get("id") if isinstance(u, dict) else None
            if rid not in records:
                errs.append(f"unmatched {side} id {rid!r} is unknown")
                continue
            if u.get("reason") not in REASONS:
                errs.append(f"unmatched {side} {rid!r} has an unknown reason")
            listed[rid] += 1
        for rid in records:
            n = placed[side][rid] + listed[rid]
            if n == 0:
                errs.append(f"{side} record {rid!r} is in no group and not in `unmatched`")
            elif listed[rid] and n > 1:
                errs.append(f"{side} record {rid!r} is both grouped and unmatched, or listed twice")
    return errs


def check_answers(req, response):
    """Every guarantee in docs/api.md a response breaks. Raises RequestError if the request itself is invalid."""
    v = validate_request(req)
    answers = response.get("answers") if isinstance(response, dict) else None
    if not isinstance(answers, dict):
        return ["response: `answers` is missing"]
    errs = [f"{mid}: not a match ID in the request" for mid in answers if mid not in v["specs"]]
    for mid, spec in v["specs"].items():
        if mid not in answers:
            errs.append(f"{mid}: no answer")
        else:
            errs += [f"{mid}: {e}" for e in _check_match(spec, answers[mid], v)]
    return errs
