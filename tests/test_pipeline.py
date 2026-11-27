"""Solver, baseline and metrics: the parts every eval number passes through."""
import copy
from decimal import Decimal

from matchev.baselines import rules, search, terms
from matchev.block import candidates
from matchev.contract import check_answers, validate_request
from matchev.generate import generate
from matchev.metrics import score
from matchev.solve import select


def test_solver_picks_the_best_consistent_set():
    cands = [
        {"from": ["f1"], "to": ["t1"], "p": 0.9},
        {"from": ["f1"], "to": ["t1", "t2"], "p": 0.8},   # overlaps both others
        {"from": ["f2"], "to": ["t2"], "p": 0.95},
        {"from": ["f3"], "to": ["t3"], "p": 0.4},         # never worth choosing
    ]
    assert sorted(select(cands)) == [0, 2]


def test_rules_and_search_baselines_obey_the_contract():
    cases = [c for kind in ("settlement", "identity") for c in generate(kind, 40, seed=2)]
    cases += generate("settlement", 20, seed=2, varied=True)
    for baseline in (rules, search, terms):
        for case in cases:
            v = validate_request(case["request"])
            resp = baseline(case["request"], v, {mid: candidates(v, mid) for mid in v["specs"]})
            assert check_answers(case["request"], resp) == [], (baseline.__name__, case["id"])


def _kinds(cases):
    return {c["id"]: {mid: {a: s["adjustments"][a]["kind"] for a in s["adjustments"]}
                      for mid, s in validate_request(c["request"])["specs"].items()} for c in cases}


def test_metrics_score_truth_perfect_and_a_missing_group_lower():
    cases = generate("settlement", 10, seed=5)
    perfect = score(cases, [{"answers": c["truth"]} for c in cases], _kinds(cases))
    assert (perfect["precision"], perfect["recall"], perfect["explanation_accuracy"]) == (1.0, 1.0, 1.0)

    damaged = [{"answers": copy.deepcopy(c["truth"])} for c in cases]
    damaged[0]["answers"]["cash"]["groups"].pop()
    worse = score(cases, damaged, _kinds(cases))
    assert worse["precision"] == 1.0 and worse["recall"] < 1.0


def test_a_different_split_of_the_same_adjustments_earns_type_credit_only():
    case = next(c for c in generate("settlement", 40, seed=5) if any(g["family"] == "combo" for g in c["truth"]["cash"]["groups"]))
    resp = {"answers": copy.deepcopy(case["truth"])}
    g = next(g for g in resp["answers"]["cash"]["groups"] if g["family"] == "combo")
    wht = [a for a in g["adjustments"] if a["type"] == "withholding_tax"]
    wht[0]["amount"] = str(Decimal(str(wht[0]["amount"])) + 1)
    wht[1]["amount"] = str(Decimal(str(wht[1]["amount"])) - 1)
    m = score([case], [resp], _kinds([case]))
    assert m["explanation_accuracy"] < 1.0 and m["explanation_type_accuracy"] == 1.0


def test_pairwise_scores_labelled_pairs_by_shared_group():
    from matchev.metrics import pairwise
    groups = [{"from": ["L-1"], "to": ["R-1", "R-2"]}]
    pairs = [("L-1", "R-1", True), ("L-1", "R-2", False), ("L-3", "R-3", True)]
    assert pairwise(pairs, groups) == {"pairs": 3, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_candidates_do_not_depend_on_the_hash_seed():
    """Eval runs must repeat exactly: candidate order once followed set order, so results changed with PYTHONHASHSEED."""
    import os
    import subprocess
    import sys
    code = ("import json; from matchev.generate import generate; from matchev.block import candidates; "
            "from matchev.contract import validate_request; "
            "v = validate_request(generate('settlement', 1, 0, 'test', 120, varied=True)[0]['request']); "
            "print(json.dumps(candidates(v, 'cash'), sort_keys=True))")
    runs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout for h in ("1", "2")}
    assert len(runs) == 1


def test_every_proposal_passes_the_checker_on_its_own():
    """The chooser design rests on this: whatever option the model picks, the group is valid."""
    from matchev.baselines import proposals
    case = generate("settlement", 1, seed=3, size=40, varied=True)[0]
    req, v = case["request"], validate_request(case["request"])
    s = v["specs"]["cash"]
    props = [g for gs in proposals(s, v, candidates(v, "cash")).values() for g in gs]
    assert len(props) > 40
    for g in props[::3]:
        un = {side: [{"id": r, "reason": "no_match"} for r in v["sets"][s[side]] if r not in g[side]] for side in ("from", "to")}
        resp = {"answers": {"cash": {"type": "match", "groups": [{**g, "alternatives": []}], "unmatched": un}}}
        assert check_answers(req, resp) == [], g
