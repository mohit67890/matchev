"""Speed at volume: match() end to end with per-layer seconds, with a zero-cost stand-in judge (the exact layers alone)
or a model (--adapter). Fixed seeds, so a rerun measures the same requests.

    python -m matchev.scale settlement 10000          # one generated case (messy settlement), about 27k records
    python -m matchev.scale identity 1000
    python -m matchev.scale gleif                     # GLEIF duplicates, real records (CC0)
    python -m matchev.scale joined                    # five 10k-payment matches in one request, about 136k records
    python -m matchev.scale settlement 1000 --adapter A
"""
from __future__ import annotations

import argparse
import copy
import json

from .api import match
from .generate import generate


class StandIn:
    """No model: the first option at p 0.9, so only the exact layers cost time."""
    def choose(self, q):
        return (0, 0.9) if q["options"] else (None, None)


def request(workload, size):
    if workload == "gleif":
        from . import public
        return public.load("gleif-duplicates")["request"]
    if workload == "joined":   # past the generator's name pool: five independent cases as five matches in one request
        req = {"model": "matchev-latest", "sets": {}, "matches": {}}
        for i in range(5):
            c = generate("settlement", 1, seed=20 + i, split="test", size=10000, messy=True)[0]["request"]
            req["sets"] |= {f"c{i}_{name}": rows for name, rows in c["sets"].items()}
            req["matches"] |= {f"c{i}_{mid}": dict(m, **{"from": f"c{i}_{m['from']}", "to": f"c{i}_{m['to']}"})
                               for mid, m in c["matches"].items()}
        return req
    return generate(workload, 1, seed=11, split="test", size=size, real_names=workload == "identity" and size <= 1000,
                    messy=workload == "settlement")[0]["request"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workload", choices=["settlement", "identity", "gleif", "joined"])
    ap.add_argument("size", type=int, nargs="?", default=1000)
    ap.add_argument("--adapter", help="trained adapter (MLX: run `fast merge` first); default: the stand-in judge")
    args = ap.parse_args(argv)
    chooser = StandIn()
    if args.adapter:
        from .fast import chooser as make
        chooser = make(argparse.Namespace(backend="mlx", adapter=args.adapter, size_model="4b", rotations=1))
    req = request(args.workload, args.size)
    n = sum(len(rows) for rows in req["sets"].values())
    u = match(copy.deepcopy(req), chooser)["usage"]
    print(json.dumps({"workload": args.workload, "size": args.size, "records": n, "records_per_second": round(n / u["seconds"]),
                      "judge": args.adapter or "stand-in", **u}))


if __name__ == "__main__":
    main()
