"""match(): every documented request and in-scope recipe runs end to end and the response keeps every guarantee (match()
raises if the checker finds a break), with no model and with a stand-in chooser on the model path."""
import copy

import pytest
from test_contract import FULL_REQ, QUICK_REQ, _blocks

from matchev.api import match
from matchev.generate import generate

RECIPES = {mid: m for block in _blocks("recipes.md") for mid, m in block.items()}
FIXTURES = {   # a few records per in-scope recipe (v0.1: identity and cash; three-way, intercompany, screening are not in it)
    "bank_rec": {"bank_lines": [{"id": "B-1", "date": "2026-10-03", "currency": "EUR", "amount": 1940.5,
                                 "narration": "CARD SETTLEMENT ACME SHOP 0310"},
                                {"id": "B-2", "date": "2026-10-04", "currency": "EUR", "amount": 300,
                                 "narration": "TRF FROM ORION LTD INV 77"}],
                 "ledger": [{"id": "L-1", "date": "2026-10-02", "currency": "EUR", "amount": 1000, "memo": "Acme shop sales"},
                            {"id": "L-2", "date": "2026-10-02", "currency": "EUR", "amount": 1000, "memo": "Acme shop sales"},
                            {"id": "L-3", "date": "2026-10-01", "currency": "EUR", "amount": 300, "memo": "Orion Ltd invoice 77"}]},
    "vendor_dedupe": {"vendors": [{"id": "V-1", "name": "Acme Pvt Ltd", "tax_id": "27AAACA1234F1Z5", "address": "1 MG Road, Pune"},
                                  {"id": "V-2", "name": "ACME PRIVATE LIMITED", "tax_id": "27AAACA1234F1Z5", "address": "1 M.G. Rd, Pune"},
                                  {"id": "V-3", "name": "Orion Traders", "tax_id": None, "address": "4 Link Road, Surat"}]},
    "sku_map": {"supplier_items": [{"id": "S-1", "title": "Logitech MX Master 3S mouse graphite", "mpn": "910-006559"},
                                   {"id": "S-2", "title": "Anker 65W USB-C charger", "mpn": "A2668"}],
                "catalogue": [{"id": "C-1", "title": "MX Master 3S Wireless Mouse (Graphite)", "brand": "Logitech", "mpn": "910-006559"},
                              {"id": "C-2", "title": "MX Master 3S Wireless Mouse (Pale Grey)", "brand": "Logitech", "mpn": "910-006560"},
                              {"id": "C-3", "title": "Anker 735 Charger 65W", "brand": "Anker", "mpn": "A2668"}]},
}
REQUESTS = [("quickstart", QUICK_REQ), ("full", FULL_REQ)] + [
    (mid, {"model": "matchev-latest", "sets": sets, "matches": {mid: RECIPES[mid]}}) for mid, sets in FIXTURES.items()] + [
    (c["id"] + kw, c["request"]) for kw, cs in [("", generate("settlement", 2, seed=4, size=30)),
                                                ("-varied", generate("settlement", 2, seed=4, size=30, varied=True)),
                                                ("-identity", generate("identity", 2, seed=4, size=30))] for c in cs]


class FirstOption:
    """A stand-in for the model: always the first option, at p 0.9."""
    def choose(self, q):
        return (0, 0.9) if q["options"] else (None, None)


@pytest.mark.parametrize("name,req", REQUESTS, ids=[n for n, _ in REQUESTS])
@pytest.mark.parametrize("chooser", [None, FirstOption()], ids=["code", "model-path"])
def test_match_runs_end_to_end_and_keeps_every_guarantee(name, req, chooser):
    resp = match(copy.deepcopy(req), chooser)
    assert resp["model"] == "matchev-0.1.0" and set(resp["answers"]) == set(req["matches"])


def test_bank_line_with_a_card_fee_is_matched_to_both_ledger_entries():
    req = {"model": "matchev-latest", "sets": FIXTURES["bank_rec"], "matches": {"bank_rec": RECIPES["bank_rec"]}}
    groups = match(req)["answers"]["bank_rec"]["groups"]
    assert any(g["from"] == ["B-1"] and sorted(g["to"]) == ["L-1", "L-2"] for g in groups)


@pytest.mark.parametrize("chooser", [None, FirstOption()], ids=["code", "model-path"])
def test_confirmed_groups_are_kept_and_rejected_pairs_never_return(chooser):
    req = copy.deepcopy(QUICK_REQ)
    req["matches"]["cash"] |= {"confirmed": [{"from": ["PAY-2"], "to": ["INV-103"]}],
                               "rejected": [{"from": ["PAY-1"], "to": ["INV-101"]}]}
    groups = match(req, chooser)["answers"]["cash"]["groups"]
    assert {"from": ["PAY-2"], "to": ["INV-103"]}.items() <= next(g for g in groups if g["from"] == ["PAY-2"]).items()
    assert not any(g["from"] == ["PAY-1"] and "INV-101" in g["to"] for g in groups)


def test_a_confirmed_part_payment_is_kept_with_its_open_amount():
    """A reviewer approves a group as returned (here a part payment, 9,000 left open); the next call keeps it as given,
    and the same group sent back without its open amount is a typed request error, never a crash."""
    from matchev.contract import RequestError
    req = copy.deepcopy(FULL_REQ)
    group = next(g for g in match(copy.deepcopy(req))["answers"]["cash"]["groups"] if g["from"] == ["PAY-14"])
    req["matches"]["cash"]["confirmed"] = [group]
    kept = match(copy.deepcopy(req))["answers"]["cash"]["groups"]
    assert any(g["from"] == ["PAY-14"] and g["open"] == group["open"] and g["p"] == 1.0 for g in kept)
    req["matches"]["cash"]["confirmed"] = [{"from": ["PAY-14"], "to": ["INV-103"]}]
    with pytest.raises(RequestError, match="unexplained"):
        match(copy.deepcopy(req))
