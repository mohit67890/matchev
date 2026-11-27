"""Held-out public data: never loadable for training, and its converted ground truth obeys the contract."""
import pytest

from matchev import public
from matchev.contract import check_answers


TRAINING = {"gleif-duplicates-train", "gleif-companies-house-train", "usaspending-contracts-train", "wdc-computers-train", "wdc-cameras-train", "wdc-watches-train", "wdc-shoes-train"}


def test_only_the_chosen_sets_are_admitted_to_training_and_the_rest_refuse():
    assert {n for n, s in public.REGISTRY.items() if s["training_admitted"]} == TRAINING
    for name in set(public.REGISTRY) - TRAINING:
        with pytest.raises(PermissionError):
            public.load(name, for_training=True)


def test_gleif_train_half_shares_no_record_with_the_test_half():
    built = public.RAW / "public"
    if not (built / "gleif-duplicates.json.gz").exists() or not (built / "gleif-duplicates-train.json.gz").exists():
        pytest.skip("GLEIF halves not built; run public.load on both")
    import gzip
    import json
    halves = [set(json.load(gzip.open(built / f"{n}.json.gz", "rt"))["leis"])
              for n in ("gleif-duplicates", "gleif-duplicates-train")]
    assert halves[0] and halves[1] and not halves[0] & halves[1]


def test_companies_house_halves_share_no_company():
    built = public.RAW / "public"
    paths = [built / f"gleif-companies-house{s}.json.gz" for s in ("", "-train")]
    if not all(p.exists() for p in paths):
        pytest.skip("Companies House link not built; run public.load('gleif-companies-house')")
    import gzip
    import json
    halves = [set(json.load(gzip.open(p, "rt"))["numbers"]) for p in paths]
    assert halves[0] and halves[1] and not halves[0] & halves[1]


@pytest.mark.parametrize("name", sorted(public.REGISTRY))
def test_converted_truth_passes_the_checker(name):
    if not public._zip_path(name).exists():
        pytest.skip(f"{name} not downloaded; run: python -m matchev.public download {name}")
    case = public.load(name)
    assert check_answers(case["request"], {"answers": case["truth"]}) == []
