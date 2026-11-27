"""The generator's promises: its ground truth obeys the contract, held-out families stay out of train, and seeds reproduce."""
import pytest

from matchev.contract import check_answers
from matchev.generate import HELDOUT, generate


@pytest.mark.parametrize("kind", ["settlement", "identity"])
@pytest.mark.parametrize("split", ["train", "test"])
def test_ground_truth_passes_the_checker(kind, split):
    for case in generate(kind, 150, seed=1, split=split):
        assert check_answers(case["request"], {"answers": case["truth"]}) == [], case["id"]


@pytest.mark.parametrize("kind", ["settlement", "identity"])
def test_heldout_families_never_reach_train(kind):
    train = {f for c in generate(kind, 300, split="train") for f in c["families"]}
    test = {f for c in generate(kind, 300, split="test") for f in c["families"]}
    assert not train & HELDOUT
    assert test & HELDOUT


def test_seeds_reproduce_and_differ():
    assert generate("settlement", 5, seed=3) == generate("settlement", 5, seed=3)
    assert generate("settlement", 5, seed=3) != generate("settlement", 5, seed=4)


_CH_ZIP = "companies-house/BasicCompanyDataAsOneFile-2026-11-01.zip"


def test_real_rename_cases_pass_the_checker_and_keep_train_and_test_companies_apart():
    from matchev import public
    if not (public.RAW / "public" / _CH_ZIP).exists():
        pytest.skip("Companies House file not downloaded")
    test = generate("identity", 20, seed=1, split="test", real_names=True)
    assert any("rebrand" in c["families"] for c in test)
    for c in test:
        assert check_answers(c["request"], {"answers": c["truth"]}) == [], c["id"]
    names = lambda split: {r["new"] for r in public.renames(split)}
    assert not names("train") & names("test")


@pytest.mark.parametrize("split", ["train", "test"])
def test_varied_settlement_truth_passes_the_checker_and_late_discounts_stay_out_of_train(split):
    cases = generate("settlement", 150, seed=1, split=split, varied=True)
    for case in cases:
        assert check_answers(case["request"], {"answers": case["truth"]}) == [], case["id"]
    families = {f for c in cases for f in c["families"]}
    assert ("late_discount" in families) == (split == "test")
    assert len({c["request"]["matches"]["cash"]["balance"]["from"] for c in cases}) > 1   # the request really varies


@pytest.mark.parametrize("split", ["train", "test"])
def test_messy_settlement_truth_passes_the_checker_and_heldout_styles_stay_out_of_train(split):
    import json
    from matchev import public
    if not (public.RAW / "public" / _CH_ZIP).exists():
        pytest.skip("Companies House file not downloaded")
    cases = generate("settlement", 60, seed=1, split=split, messy=True)
    for case in cases:
        assert check_answers(case["request"], {"answers": case["truth"]}) == [], case["id"]
    text = json.dumps([c["request"]["sets"] for c in cases])
    assert ("UPI/" in text) == ("net 30" in text) == (split == "test")   # MESSY_HELDOUT styles
    assert "renamed_payer" in {t for c in cases for g in c["truth"]["cash"]["groups"] for t in g.get("tags", [])}
