"""README visuals: demo/visuals.html, every number computed here from the stored reports (nothing typed by hand), then
screenshot in light and dark by demo/shots.mjs.

    python demo/build_visuals.py && node demo/shots.mjs      # node needs puppeteer-core and Chrome
"""
import json
import statistics
from pathlib import Path

from matchev.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
GROUPS = ["settlement-test-seed0-size300-messy-groups", "settlement-test-seed0-size300-varied-groups"]
UNSOUND = {"deepmatcher-beer", "deepmatcher-itunes-amazon", "deepmatcher-dirty-itunes-amazon"}
GPU_USD_PER_HOUR, WORKERS = 8.78, 4   # the step 7 scoring run: 2xH100 secure, four workers


def ok(q):
    pick, true = set(q["pick"]), set(q["true"])
    return (bool(pick) and pick <= true) or (not pick and not true)


def questions(prefix, sets):
    return [q for s in sets if (R / f"{prefix}{s}.json").exists() for q in json.load(open(R / f"{prefix}{s}.json"))["questions"]]


def summary(qs, t=0.95):
    with_match = sum(bool(q["true"]) for q in qs)
    auto = [ok(q) for q in qs if q["pick"] and q["p"] is not None and q["p"] >= t]
    return {"accuracy": sum(map(ok, qs)) / len(qs), "auto_share": len(auto) / with_match,
            "auto_right": sum(auto) / len(auto),
            "split": {"right": sum(auto) / len(qs), "wrong": (len(auto) - sum(auto)) / len(qs),
                      "person": 1 - len(auto) / len(qs)}}


def cost_per_1000(prefix, sets):
    reports = [json.load(open(R / f"{prefix}{s}.json")) for s in sets if (R / f"{prefix}{s}.json").exists()]
    return 1000 * max(r["config"]["usd_so_far"] for r in reports) / sum(len(r["questions"]) for r in reports)


def main():
    sets = sorted(p.name[len("qwen4b-ft2-r1-"):-5] for p in (R / "fast").glob("qwen4b-ft2-r1-*.json"))
    records = [s for s in sets if s not in UNSOUND and s not in GROUPS]
    spq = statistics.median(json.load(open(R / "fast" / f"qwen4b-ft2-r1-{s}.json"))["metrics"]["seconds_per_question"] for s in sets)
    judges = [
        {"name": "Matchev 0.1", "note": "self-hosted, 2×H100, unbatched",
         "cost": 1000 * GPU_USD_PER_HOUR / 3600 * spq / WORKERS, "groups": summary(questions("fast/qwen4b-ft2-r1-", GROUPS))},
        {"name": "Jev 1.14", "note": "TypeSafe API", "cost": cost_per_1000("external/jev-", sets),
         "groups": summary(questions("external/jev-", GROUPS))},
        {"name": "Haiku 5.5", "note": "Anthropic API", "cost": cost_per_1000("external/claude-haiku-5-5-", sets),
         "groups": summary(questions("external/claude-haiku-5-5-", GROUPS))},
        {"name": "Sonnet 5.5", "note": "Anthropic API", "cost": cost_per_1000("external/claude-sonnet-5-5-", GROUPS),
         "groups": summary(questions("external/claude-sonnet-5-5-", GROUPS))},
    ]
    data = {
        "request": json.load(open(R / "readme" / "cash-request.json")),
        "response": json.load(open(R / "readme" / "cash-response-matchev-0.1.json")),
        "code": json.load(open(R / "readme" / "cash-response-code.json")),
        "judges": judges,
        "automation": {"Payment groups": summary(questions("fast/qwen4b-ft2-r1-", GROUPS)),
                       "Record matching": summary(questions("fast/qwen4b-ft2-r1-", records))},
        "counts": {"groups": len(questions("fast/qwen4b-ft2-r1-", GROUPS)), "records": len(questions("fast/qwen4b-ft2-r1-", records))},
        "scenarios": SCENARIOS,   # the business use cases, with matchev-0.1's and code's stored answers for every flip
        "scenario_results": {tag: json.load(open(R / "scenarios" / f"{tag}.json"))["results"] for tag in ("matchev-0.1", "code")},
    }
    html = (ROOT / "demo" / "visuals_template.html").read_text()
    (ROOT / "demo" / "visuals.html").write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    for j in judges:
        g = j["groups"]
        print(f"{j['name']:12} ${j['cost']:.3f}/1k  groups acc {g['accuracy']:.3f}  auto {g['auto_share']:.0%} at {g['auto_right']:.1%}")
    for k, v in data["automation"].items():
        print(k, {a: round(b, 3) for a, b in v["split"].items()})


if __name__ == "__main__":
    main()
