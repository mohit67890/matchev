"""USAspending contract actions to contracts: a real settlement set (US government work, public domain).

Each FY2024 contract action (an obligation, or a negative de-obligation) belongs to one contract, and a contract's actions
sum exactly to its FY2024 obligated total. Shown on the action side: the vendor name as submitted (`recipient_name_raw`),
date, amount, free-text description, modification number and office; the contract number is withheld, as when a payment
arrives without a usable reference. Shown on the contract side: the cleaned vendor name, parent company, purpose, office,
industry and product codes, start date and FY2024 total. About a tenth of contracts are left out, so their actions have
nothing to match. Zero-amount actions are dropped: they would fit any contract's sum. Train and test halves are split by a
hash of the contract key.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import random
import zipfile
from collections import defaultdict
from decimal import Decimal

INSTRUCTIONS = ("Match each contract action in `obligations` (an obligation or a negative de-obligation) to the contract "
                "in `contracts` it belongs to. A contract's actions sum exactly to its `obligated_fy2024`. Contract "
                "numbers are withheld; vendor names are as submitted and may differ from the contract's cleaned name. "
                "Some contracts are missing, so some actions have no match.")
SCHEMA = {"obligations": {"amount": "money", "date": "date"},
          "contracts": {"obligated_fy2024": "money", "start_date": "date"}}
DROP = 0.10   # share of contracts left out


def _half(key):
    return "test" if hashlib.sha256(key.encode()).digest()[0] % 2 == 0 else "train"


def _rows(paths):
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                yield from csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8", newline=""))


def _clean(d):
    return {k: v.strip() for k, v in d.items() if v and v.strip()}


def build(paths, out_paths, seed=0):
    by_award = defaultdict(list)
    for x in _rows(paths):
        amt = Decimal(x["federal_action_obligation"] or "0")
        if amt:
            by_award[x["contract_award_unique_key"]].append((x, amt))
    rng = random.Random(f"usaspending:{seed}")
    stats = {}
    for half, out in out_paths.items():
        keys = sorted(k for k in by_award if _half(k) == half)
        dropped = set(rng.sample(keys, round(DROP * len(keys))))
        actions, contracts, pairs = [], {}, defaultdict(list)
        for k in keys:
            rows = sorted(by_award[k], key=lambda r: (r[0]["action_date"], r[0]["modification_number"]))
            last = rows[-1][0]
            if k not in dropped:
                contracts[k] = _clean({
                    "vendor": last["recipient_name"], "vendor_parent": last["recipient_parent_name"],
                    "vendor_dba": last["recipient_doing_business_as_name"],
                    "vendor_location": ", ".join(v for v in (last["recipient_city_name"], last["recipient_state_code"]) if v),
                    "purpose": last["prime_award_base_transaction_description"],
                    "agency": last["awarding_agency_name"], "office": last["awarding_office_name"],
                    "industry": last["naics_description"], "product": last["product_or_service_code_description"],
                    "start_date": last["period_of_performance_start_date"],
                    "obligated_fy2024": str(sum(a for _, a in rows))})
            for x, amt in rows:
                actions.append((k, _clean({
                    "vendor_as_submitted": x["recipient_name_raw"], "date": x["action_date"], "amount": str(amt),
                    "description": x["transaction_description"], "modification": x["modification_number"],
                    "office": x["awarding_office_name"]})))
        rng.shuffle(actions)
        ckeys = sorted(contracts)
        rng.shuffle(ckeys)
        cid = {k: f"K-{i}" for i, k in enumerate(ckeys)}
        obligations = []
        for i, (k, a) in enumerate(actions):
            obligations.append({"id": f"A-{i}", **a})
            if k in cid:
                pairs[cid[k]].append(f"A-{i}")
        families = {cid[k]: _family(by_award[k], contracts[k]) for k in ckeys}
        case = {"obligations": obligations, "contracts": [{"id": cid[k], **contracts[k]} for k in ckeys],
                "groups": [{"to": c, "from": sorted(a), "family": families[c]} for c, a in sorted(pairs.items())],
                "keys": keys,   # not shown to models
                "stats": {"obligations": len(obligations), "contracts": len(ckeys),
                          "unmatched_obligations": sum(1 for k, _ in actions if k not in cid)}}
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(case, f, ensure_ascii=False)
        stats[half] = case["stats"]
    return stats


def _family(rows, contract):
    n = len(rows)
    if any(a < 0 for _, a in rows):
        return "with_deobligation"
    if any(x["recipient_name_raw"].strip().upper() != contract.get("vendor", "").upper() for x, _ in rows):
        return "vendor_name_differs"
    return "single_action" if n == 1 else "multi_action"
