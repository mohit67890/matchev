"""The business scenarios are valid requests and their expected answers name records that exist."""
from matchev.contract import validate_request
from matchev.scenarios import SCENARIOS, variants


def test_every_scenario_and_flip_is_a_valid_request_with_real_expected_ids():
    for sc in SCENARIOS:
        for label, req, expect in variants(sc):
            validate_request(req)
            ids = {r["id"] for rs in req["sets"].values() for r in rs}
            assert all(i in ids for g in expect["groups"] for i in g), (sc["id"], label)
            assert all(any(rid in g for g in expect["groups"]) for rid in expect.get("types", {})), (sc["id"], label)
