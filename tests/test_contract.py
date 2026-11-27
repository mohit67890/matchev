"""The guarantees in docs/api.md: every documented example holds, and every guarantee catches a break."""
import copy
import json
import re
from pathlib import Path

import pytest

from matchev.contract import RequestError, check_answers, validate_request

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _blocks(name):
    blocks = []
    for b in re.findall(r"```json\n(.*?)```", (DOCS / name).read_text(), re.S):
        b = b.strip()
        blocks.append(json.loads(b if b.startswith("{") else "{" + b + "}"))
    return blocks


API = _blocks("api.md")
QUICK_REQ, QUICK_RESP, FULL_REQ, FULL_RESP = API


@pytest.mark.parametrize("req,resp", [(QUICK_REQ, QUICK_RESP), (FULL_REQ, FULL_RESP)], ids=["quickstart", "full"])
def test_documented_examples_pass(req, resp):
    assert check_answers(req, resp) == []


@pytest.mark.parametrize("spec", [s for block in _blocks("recipes.md") for s in block.items()], ids=lambda s: s[0])
def test_recipes_are_valid_specs(spec):
    mid, m = spec
    validate_request({"model": "matchev-latest", "sets": {m["from"]: [], m["to"]: []}, "matches": {mid: m}})


def _group(resp, pay):
    return next(g for g in resp["answers"]["cash"]["groups"] if g["from"] == [pay])


def _edit_resp(fn):
    def apply(req, resp):
        fn(resp)
    return apply


def _edit_req(fn):
    def apply(req, resp):
        fn(req["matches"]["cash"])
    return apply


BREAKS = {
    "residual misreported": (_edit_resp(lambda r: _group(r, "PAY-9").update(residual=5)), "`residual` is 5"),
    "withholding over limit": (_edit_resp(lambda r: _group(r, "PAY-9")["adjustments"][0].update(amount=12000)),
                               "over its max_pct"),
    "unknown adjustment type": (_edit_resp(lambda r: _group(r, "PAY-9")["adjustments"][2].update(type="goodwill")),
                                "not in the request"),
    "record in two groups": (_edit_resp(lambda r: _group(r, "PAY-14").update(to=["INV-102"])), "is in 2 groups"),
    "record dropped": (_edit_resp(lambda r: r["answers"]["cash"]["unmatched"].update({"from": []})),
                       "'PAY-15' is in no group"),
    "invented id": (_edit_resp(lambda r: _group(r, "PAY-9")["to"].append("INV-999")), "unknown id 'INV-999'"),
    "cardinality": (_edit_req(lambda m: m.update(cardinality="1:1")), "breaks cardinality 1:1"),
    "rejected pair": (_edit_req(lambda m: m.update(rejected=[{"from": ["PAY-9"], "to": ["INV-101"]}])),
                      "rejected pair"),
    "confirmed group changed": (_edit_req(lambda m: m.update(confirmed=[{"from": ["PAY-9"], "to": ["INV-101"]}])),
                                "confirmed group"),
    "open without allow_partial": (_edit_req(lambda m: m.update(allow_partial=False)), "`open` needs allow_partial"),
    "rule broken": (_edit_req(lambda m: m.update(rules=["from.currency != to.currency"])), "breaks rule"),
    "p out of range": (_edit_resp(lambda r: _group(r, "PAY-9").update(p=1.2)), "`p` must be"),
}


@pytest.mark.parametrize("name", BREAKS)
def test_each_guarantee_catches_its_break(name):
    edit, expected = BREAKS[name]
    req, resp = copy.deepcopy(FULL_REQ), copy.deepcopy(FULL_RESP)
    edit(req, resp)
    errs = check_answers(req, resp)
    assert any(expected in e for e in errs), errs


BAD_REQUESTS = {
    "amount adjustment without a limit": lambda m, r: m["adjustments"].update(bank_fee={"instructions": "Fee."}),
    "unparseable money string": lambda m, r: (r["sets"]["payments"][0].update(amount="1,61,97x"),
                                              r.update(schema={"payments": {"amount": "money"}})),
    "duplicate id": lambda m, r: r["sets"]["payments"].append(dict(r["sets"]["payments"][0])),
    "unknown set": lambda m, r: m.update(to="bills"),
    "unreadable rule": lambda m, r: m.update(rules=["currency must match"]),
    "allow_partial without balance": lambda m, r: m.pop("balance") and m.pop("adjustments"),
    "max_pct without of": lambda m, r: m["adjustments"]["fx_difference"].pop("of"),
}


@pytest.mark.parametrize("name", BAD_REQUESTS)
def test_bad_requests_are_errors(name):
    req = copy.deepcopy(FULL_REQ)
    BAD_REQUESTS[name](req["matches"]["cash"], req)
    with pytest.raises(RequestError):
        validate_request(req)


def test_typed_money_strings_parse():
    req = copy.deepcopy(FULL_REQ)
    for p in req["sets"]["payments"]:
        p["amount"] = f"{p['amount']:,}"
    req["schema"] = {"payments": {"amount": "money"}}
    assert check_answers(req, FULL_RESP) == []
