from matchev import fast
from matchev.block import candidates, shortlist
from matchev.contract import validate_request
from matchev.generate import generate


def test_questions_label_the_true_options_and_skip_multi_record_groups():
    for kind in ("settlement", "identity"):
        for case in generate(kind, 3, 0, "test"):
            v = validate_request(case["request"])
            for mid in v["specs"]:
                full, short = candidates(v, mid), shortlist(v, mid, fast.OPTIONS)
                assert all(len(short[f]) <= fast.OPTIONS and set(short[f]) <= set(full[f]) for f in full)
            for q in fast.questions(case):
                ids = [o[0] for o in q["options"]]
                assert q["answers"] == [i for i, t in enumerate(ids) if t in q["true"]]
                if kind == "settlement":   # groups needing several `to` records are group questions
                    assert len(q["true"]) <= 1
                text, codes = fast.prompt(q)
                assert len(codes) == len(ids) + 1 and text.endswith(f"{codes[-1]}: {fast.NONE}")


def test_score_counts_a_missed_match_answered_none_as_wrong():
    qs = [{"true": ["a"], "answers": [0]}, {"true": ["b"], "answers": []}, {"true": [], "answers": []}]
    m = fast.score(qs, [({"a"}, 0.99), (set(), 0.9), (set(), 0.8)])
    assert m["accuracy"] == round(2 / 3, 4) and m["accuracy_with_match"] == 0.5 and m["accuracy_no_match"] == 1.0
    assert m["shortlist_recall"] == 0.5
    assert m["auto_accept_at_99_precision"]["share_of_matched_records"] == 0.5


def test_contrast_twins_hide_every_true_option_and_keep_the_option_count(tmp_path):
    import gzip, json
    src, out = tmp_path / "train.jsonl.gz", tmp_path / "contrast.jsonl.gz"
    with gzip.open(src, "wt") as f:
        for kind in ("settlement", "identity"):
            for case in generate(kind, 3, 0, "train"):
                for q in fast.questions(case):
                    f.write(json.dumps({"source": kind, **q}) + "\n")
    fast.contrast(src, out, share=1.0)
    rows = [json.loads(l) for l in gzip.open(out, "rt")]
    originals = {(q["source"], q["case"], q["match"], q["id"]): q for q in rows if not q.get("contrast")}
    twins = [q for q in rows if q.get("contrast")]
    assert twins and len(originals) == sum(1 for _ in gzip.open(src, "rt"))
    for t in twins:
        o = originals[(t["source"], t["case"], t["match"], t["id"])]
        assert fast.fold(t) == "train" and o["answers"] and not t["answers"] and not t["true"]
        assert len(t["options"]) == len(o["options"]) and not {i for i, _ in t["options"]} & set(o["true"])
        assert [x for i, x in enumerate(t["options"]) if i not in o["answers"]] == [x for i, x in enumerate(o["options"]) if i not in o["answers"]]
    by_id = {(q["case"], q["match"], q["id"]): q for q in originals.values()}
    for q in originals.values():   # a record and its counterparts share a group, so never split across folds
        if q["dedupe"]:
            assert all(by_id[(q["case"], q["match"], t)]["group"] == q["group"] for t in q["true"] if (q["case"], q["match"], t) in by_id)
    shared = {}
    for q in originals.values():
        if not q["dedupe"]:
            for t in q["true"]:
                shared.setdefault((q["case"], q["match"], t), set()).add(q["group"])
    assert shared and all(len(g) == 1 for g in shared.values())
