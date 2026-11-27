"""`match()`: the v1 request in, the v1 response out (docs/api.md), and a minimal HTTP endpoint.

    python -m matchev.api serve --adapter A [--rotations 1] [--port 8080]   # POST /v1/match
    python -m matchev.api serve --code                                      # no model: the `terms` rules engine

Per match: block; confirmed groups kept as given and their records taken out; rejected pairs removed from the candidates.
Identity (no `balance`): one record question per `from` record, the chooser picks a record or "none". Settlement: a
record with exactly one exact checker-valid group (proposer p >= EXACT_P) is settled by code with no model call; the
rest, ties included, get one group question over the proposer's checker-valid groups. The solver then picks one consistent set and
the contract checker verifies the whole response: a response that breaks a guarantee is never returned.
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .baselines import _dedupe_response, _link_response, terms
from .block import candidates
from .contract import RequestError, amount, check_answers, validate_request
from .fast import group_questions, questions

VERSION = "matchev-0.1.0"
LAYERS = ("candidates", "proposals", "judgment", "assignment", "verification")
EXACT_P = 0.97   # proposer p at its exact level; settled by code only when exactly one option reaches it (see docs/results.md)


@contextmanager
def _timed(layers, name):
    t = time.perf_counter()
    yield
    layers[name] += time.perf_counter() - t


def _without(cands, s, confirmed_ids):
    """Candidates minus confirmed records and rejected pairs."""
    out = {}
    for f, ts in cands.items():
        if ("from", f) in confirmed_ids:
            continue
        keep = []
        for t in ts:
            if ("to" if not s["dedupe"] else "from", t) in confirmed_ids:
                continue
            if s["dedupe"] and any({f, t} <= r["ids"] for r in s["rejected"]):
                continue
            if not s["dedupe"] and any(f in r["from"] and t in r["to"] for r in s["rejected"]):
                continue
            keep.append(t)
        out[f] = keep
    return out


def _confirmed(s, v):
    """The confirmed groups as response groups, and the (side, id) keys they use."""
    groups, used = [], set()
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    for ref in s["confirmed"]:
        if s["dedupe"]:
            groups.append({"ids": sorted(ref["ids"]), "p": 1.0, "adjustments": [], "alternatives": []})
            used |= {("from", i) for i in ref["ids"]}
            continue
        g = {"from": sorted(ref["from"]), "to": sorted(ref["to"]), "p": 1.0, "adjustments": ref["adjustments"], "alternatives": []}
        if s["balance"]:   # kept as given: the difference is explained by the adjustments and open amounts it came back with
            ft, tt = s["types"]
            residual = (sum(amount(dst[t], s["balance"]["to"], tt) for t in ref["to"])
                        - sum(amount(src[f], s["balance"]["from"], ft) for f in ref["from"])
                        - sum(Decimal(str(a.get("amount", 0))) for a in ref["adjustments"])
                        - sum(Decimal(str(x)) for x in ref["open"].values()))
            if abs(residual) > s["tolerance"]:
                raise RequestError(f"matches.{s['id']}.confirmed: {g['from']} with {g['to']} leaves {float(residual)} "
                                   "unexplained; send the group back with the `adjustments` and `open` it was returned with")
            g |= {"open": ref["open"], "residual": float(residual)}
        groups.append(g)
        used |= {("from", i) for i in ref["from"]} | {("to", i) for i in ref["to"]}
    return groups, used


def _answer(req, v, mid, s, cands, chooser, usage, layers):
    fake = {"id": mid, "request": {**req, "matches": {mid: req["matches"][mid]}}, "truth": {mid: {"groups": []}}}
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    if s["balance"] is None:
        with _timed(layers, "proposals"):
            qs = [q for q in questions(fake) if q["id"] in cands]
        picks = []
        with _timed(layers, "judgment"):
            for q in qs:
                opts = [o for o in q["options"] if o[0] in cands[q["id"]]]
                i, p = chooser.choose({**q, "options": opts}) if opts else (None, None)
                usage["record_questions"] += bool(opts)
                if i is not None:
                    picks.append((q["id"], opts[i][0], p))
        with _timed(layers, "assignment"):
            if s["dedupe"]:
                return _dedupe_response(s, src, [(a, b, p) for a, b, p in picks if p > 0.5], lambda ids, ps: min(ps))
            return _link_response(src, dst, cands, [{"from": [a], "to": [b], "p": p, "adjustments": []} for a, b, p in picks])
    with _timed(layers, "proposals"):
        qs = [q for q in group_questions(fake, keep=True, cands={mid: cands}) if q["id"] in cands]
    groups = []
    with _timed(layers, "judgment"):
        for q in qs:
            keep = [j for j, g in enumerate(q["groups"]) if all(t in cands[q["id"]] for t in g["to"])]
            exact = [j for j in keep if q["code_p"][j] >= EXACT_P]
            if len(exact) == 1:   # the easy bulk: one exact answer, code settles it with no model call (a tie needs judgment)
                groups.append({**q["groups"][exact[0]], "p": q["code_p"][exact[0]]})
                usage["settled_by_code"] += 1
                continue
            sub = {**q, "options": [q["options"][j] for j in keep]}
            i, p = chooser.choose(sub) if keep else (None, None)
            usage["group_questions"] += bool(keep)
            if i is not None:
                groups.append({**q["groups"][keep[i]], "p": p})
    with _timed(layers, "assignment"):
        return _link_response(src, dst, cands, groups)


def match(req, chooser=None, k=30):
    """The response to one request (docs/api.md). chooser: an object with `choose(question) -> (option index or None,
    p)`, such as fast.Qwen; None answers with the `terms` rules engine and no model. Raises RequestError on bad input."""
    v = validate_request(req)
    t0 = time.perf_counter()
    usage = {"records": sum(len(rs) for rs in v["sets"].values()), "candidates": 0, "settled_by_code": 0,
             "record_questions": 0, "group_questions": 0}
    layers = dict.fromkeys(LAYERS, 0.0)
    answers = {}
    for mid, s in v["specs"].items():
        kept, used = _confirmed(s, v)
        with _timed(layers, "candidates"):
            cands = _without(candidates(v, mid, k), s, used)
        usage["candidates"] += sum(map(len, cands.values()))
        if chooser is None:
            with _timed(layers, "proposals"):   # code only: the terms rules engine proposes and decides
                ans = terms(req, v, {mid: cands})["answers"][mid]
        else:
            ans = _answer(req, v, mid, s, cands, chooser, usage, layers)
        ans["groups"] = kept + ans["groups"]
        if not s["dedupe"]:
            placed = {("from", i) for g in kept for i in g["from"]} | {("to", i) for g in kept for i in g["to"]}
            ans["unmatched"] = {side: [u for u in us if (side, u["id"]) not in placed] for side, us in ans["unmatched"].items()}
        answers[mid] = ans
    resp = {"model": VERSION, "answers": answers, "usage": usage}
    with _timed(layers, "verification"):
        errors = check_answers(req, resp)
    if errors:   # a bug, never a guess: nothing unchecked reaches the caller
        raise RuntimeError(f"response failed the contract checker: {errors[:5]}")
    usage |= {"seconds": round(time.perf_counter() - t0, 3), "seconds_by_layer": {n: round(x, 3) for n, x in layers.items()}}
    return resp


def serve(chooser, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/match":
                return self._send(404, {"detail": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null")
                self._send(200, match(req, chooser))
            except (RequestError, json.JSONDecodeError) as e:
                self._send(400, {"detail": str(e)})
            except RuntimeError as e:   # a response that failed the checker is never sent; say so instead of hanging up
                self._send(500, {"detail": str(e)})

        def _send(self, code, body):
            data = json.dumps(body, default=lambda x: float(x) if isinstance(x, Decimal) else str(x)).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    # ponytail: one process, requests share one model; a real server batches questions across requests
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve")
    sv.add_argument("--adapter", help="trained adapter directory (MLX: run `fast merge` first)")
    sv.add_argument("--code", action="store_true", help="no model: the terms rules engine")
    sv.add_argument("--model", dest="size_model", default="4b")
    sv.add_argument("--rotations", type=int, default=1)
    sv.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    chooser = None
    if not args.code:
        from .fast import chooser as make
        chooser = make(argparse.Namespace(backend="mlx", adapter=args.adapter, size_model=args.size_model,
                                          rotations=args.rotations))
    serve(chooser, args.port)


if __name__ == "__main__":
    main()
