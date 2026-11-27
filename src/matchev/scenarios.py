"""Business scenarios: real tasks written as v1 requests, each with one-field flips and the answer a careful analyst would
give, written down before any model run. `run` answers every scenario and flip with the model and with code alone (the
`terms` rules engine) and keeps every result, misses included; `page` renders all reports as one static page.

    python -m matchev.scenarios run --adapter A --tag matchev-0.1   # reports/scenarios/<tag>.json
    python -m matchev.scenarios run --code                          # reports/scenarios/code.json (match() with no model)
    python -m matchev.scenarios run --baseline rules                # reports/scenarios/rules.json
    python -m matchev.scenarios page                                # demo/index.html

Graded two ways: `right` (the groups returned at p >= 0.5 are exactly the expected ones, with the expected adjustment
types), and, on the page, what an app would auto-post at a threshold the viewer picks. Records and companies are
invented; product names are real catalogue items.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .api import VERSION, match
from .baselines import BASELINES
from .block import candidates
from .contract import check_answers, validate_request

ROOT = Path(__file__).resolve().parents[2]
IST = timezone(timedelta(hours=5, minutes=30))

CASH_SPEC = {
    "from": "payments", "to": "invoices", "cardinality": "N:M",
    "instructions": "Match each bank payment to the invoices it settles. `customer_parents` lists known parent companies.",
    "criteria": {"same_party": "Payer is the invoiced customer, its parent or subsidiary, or a known alias.",
                 "dates": "Payment is on or after the invoice date, unless `ref` marks it as an advance.",
                 "reference": "If `ref` names invoices, prefer those; references can be partial or mistyped."},
    "rules": ["from.currency = to.currency"],
    "balance": {"from": "amount", "to": "total"},
    "adjustments": {"withholding_tax": {"instructions": "Tax deducted at source on the invoice `base`.", "per": "to",
                                        "max_pct": 0.10, "of": "base"},
                    "bank_fee": {"instructions": "Flat charge deducted by the bank.", "max": 50},
                    "fx_difference": {"instructions": "Rounding or exchange-rate difference.", "sign": "either",
                                      "max_pct": 0.005, "of": "total"}},
    "allow_partial": True, "tolerance": 1}

SCENARIOS = [
    {
        "id": "cash", "match": "cash", "title": "Cash application",
        "who": "Accounting and ERP software, B2B payment platforms",
        "problem": "Customers pay late, in part, for several invoices at once, from a parent company's account, with tax "
                   "deducted at source and a bank charge taken out. Every one of these lands in a person's queue.",
        "request": {"model": "matchev-latest", "sets": {
            "invoices": [
                {"id": "INV-101", "customer": "Acme Pvt Ltd", "date": "2026-10-02", "currency": "INR", "base": 100000, "total": 118000},
                {"id": "INV-102", "customer": "Acme Pvt Ltd", "date": "2026-10-09", "currency": "INR", "base": 50000, "total": 59000},
                {"id": "INV-103", "customer": "Beta Traders", "date": "2026-10-12", "currency": "INR", "base": 50000, "total": 59000}],
            "payments": [
                {"id": "PAY-9", "payer": "ACME HOLDINGS LTD", "date": "2026-10-28", "currency": "INR", "amount": 161975, "ref": "INV101/102"},
                {"id": "PAY-14", "payer": "BETA TRADERS", "date": "2026-10-30", "currency": "INR", "amount": 50000, "ref": "INV-103 part"},
                {"id": "PAY-15", "payer": "GAMMA LLP", "date": "2026-10-31", "currency": "INR", "amount": 12000, "ref": ""}],
            "customer_parents": [{"id": "CP-1", "child": "Acme Pvt Ltd", "parent": "Acme Holdings Ltd"}]},
            "matches": {"cash": CASH_SPEC}},
        "expect": {"groups": [["PAY-9", "INV-101", "INV-102"], ["PAY-14", "INV-103"]],
                   "types": {"PAY-9": ["withholding_tax", "bank_fee"], "PAY-14": []},
                   "why": "The parent company paid two invoices less 10% TDS on each base and a ₹25 bank charge; Beta "
                          "Traders paid part of INV-103 (₹9,000 left open); Gamma LLP has no invoice."},
        "flips": [
            {"label": "Reference left blank", "edits": [["payments", "PAY-9", "ref", ""]],
             "expect": {"groups": [["PAY-9", "INV-101", "INV-102"], ["PAY-14", "INV-103"]],
                        "types": {"PAY-9": ["withholding_tax", "bank_fee"]},
                        "why": "No reference, but the parent link and the amounts still tell the same story."}},
            {"label": "Unknown payer", "edits": [["payments", "PAY-9", "payer", "ZENITH EXPORTS"]],
             "expect": {"groups": [["PAY-14", "INV-103"]],
                        "why": "The sums still work, but nobody links Zenith Exports to Acme: a person should look."}},
            {"label": "Paid in full", "edits": [["payments", "PAY-14", "amount", 59000], ["payments", "PAY-14", "ref", "INV-103"]],
             "expect": {"groups": [["PAY-9", "INV-101", "INV-102"], ["PAY-14", "INV-103"]], "types": {"PAY-14": []},
                        "why": "Beta Traders now pays the whole invoice: nothing left open."}},
        ],
    },
    {
        "id": "bank", "match": "bank_rec", "title": "Bank reconciliation",
        "who": "Accounting software, card and payment processors, treasury tools",
        "problem": "The card processor pays out two days of sales in one deposit, less its fee. Transfers name an invoice, "
                   "sometimes. Two ledger entries for the same customer and amount differ only in their invoice number.",
        "request": {"model": "matchev-latest", "sets": {
            "bank_lines": [
                {"id": "B-1", "date": "2026-10-03", "currency": "EUR", "amount": 1940.5, "narration": "CARD SETTLEMENT ACME SHOP 0310"},
                {"id": "B-2", "date": "2026-10-04", "currency": "EUR", "amount": 300, "narration": "TRF FROM ORION LTD INV 77"}],
            "ledger": [
                {"id": "L-1", "date": "2026-10-01", "currency": "EUR", "amount": 1000, "memo": "Acme shop card sales 1 Oct"},
                {"id": "L-2", "date": "2026-10-02", "currency": "EUR", "amount": 1000, "memo": "Acme shop card sales 2 Oct"},
                {"id": "L-3", "date": "2026-10-01", "currency": "EUR", "amount": 300, "memo": "Orion Ltd invoice 77"},
                {"id": "L-4", "date": "2026-10-02", "currency": "EUR", "amount": 300, "memo": "Orion Ltd invoice 78"}]},
            "matches": {"bank_rec": {
                "from": "bank_lines", "to": "ledger", "cardinality": "N:M",
                "instructions": "Match each bank statement line to the ledger entries it records.",
                "criteria": {"description": "The bank narration refers to the same counterparty or reference as the ledger entry.",
                             "timing": "The bank date is within a few business days of the ledger date."},
                "rules": ["from.currency = to.currency", "from.date within 10d of to.date"],
                "balance": {"from": "amount", "to": "amount"},
                "adjustments": {"bank_fee": {"instructions": "Charge deducted by the bank or card processor.", "max_pct": 0.03, "of": "amount"},
                                "fx_rounding": {"instructions": "Rounding on currency conversion.", "sign": "either", "max": 5}},
                "tolerance": 0.01}}},
        "expect": {"groups": [["B-1", "L-1", "L-2"], ["B-2", "L-3"]], "types": {"B-1": ["bank_fee"], "B-2": []},
                   "why": "One card payout for two days of sales less a 2.98% fee; the transfer names invoice 77, not 78."},
        "flips": [
            {"label": "Invoice number missing", "edits": [["bank_lines", "B-2", "narration", "TRF FROM ORION LTD"]],
             "expect": {"groups": [["B-1", "L-1", "L-2"]],
                        "why": "Without the number, invoice 77 and 78 are equally likely: a person should pick."}},
            {"label": "Narration names 78", "edits": [["bank_lines", "B-2", "narration", "ORION LTD REF 78"]],
             "expect": {"groups": [["B-1", "L-1", "L-2"], ["B-2", "L-4"]],
                        "why": "The reference now points at the other invoice."}},
            {"label": "No card fee", "edits": [["bank_lines", "B-1", "amount", 2000]],
             "expect": {"groups": [["B-1", "L-1", "L-2"], ["B-2", "L-3"]], "types": {"B-1": []},
                        "why": "The payout equals the sales: no fee to explain."}},
        ],
    },
    {
        "id": "vendors", "match": "vendor_dedupe", "title": "Vendor master clean-up",
        "who": "ERP and procurement software, spend analytics, data quality tools",
        "problem": "The same supplier is entered twice with different spellings, a supplier renamed itself, a parent and "
                   "its subsidiary look alike, and two unrelated firms share a common name. Duplicates get paid twice.",
        "request": {"model": "matchev-latest", "sets": {"vendors": [
            {"id": "V-1", "name": "Acme Pvt Ltd", "tax_id": "27AAACA1234F1Z5", "address": "1 MG Road, Pune", "notes": ""},
            {"id": "V-2", "name": "ACME PRIVATE LIMITED", "tax_id": "27AAACA1234F1Z5", "address": "1 M.G. Rd, Pune", "notes": ""},
            {"id": "V-3", "name": "Acme Holdings Ltd", "tax_id": "27AAACH5678K1Z2", "address": "9 Nariman Point, Mumbai", "notes": "Parent of Acme Pvt Ltd"},
            {"id": "V-4", "name": "Zenith Logistics Pvt Ltd", "tax_id": "29AABCZ4321M1Z8", "address": "22 Residency Rd, Bengaluru", "notes": "Formerly Orbit Freight Pvt Ltd"},
            {"id": "V-5", "name": "Orbit Freight Pvt Ltd", "tax_id": "29AABCZ4321M1Z8", "address": "22 Residency Road, Bangalore", "notes": ""},
            {"id": "V-6", "name": "Orion Traders", "tax_id": None, "address": "4 Link Road, Surat", "notes": ""},
            {"id": "V-7", "name": "Orion Traders", "tax_id": "24AAFFO9876Q1Z3", "address": "17 Ring Road, Rajkot", "notes": ""}]},
            "matches": {"vendor_dedupe": {
                "from": "vendors", "to": "vendors",
                "instructions": "Group the records in `vendors` that are the same legal entity.",
                "criteria": {"same_entity": "Same registered business; a matching `tax_id` is strong evidence, a shared surname alone is not."},
                "adjustments": {"renamed": {"instructions": "Name written differently or changed (abbreviation, legal suffix, rebrand).", "field": "name"},
                                "moved": {"instructions": "Address changed or written differently.", "field": "address"}}}}},
        "expect": {"groups": [["V-1", "V-2"], ["V-4", "V-5"]],
                   "why": "Same GSTIN twice; Zenith is Orbit renamed; the parent is a separate company; the two Orion "
                          "Traders are in different cities with different registrations."},
        "flips": [
            {"label": "Renamed vendor has no GSTIN", "edits": [["vendors", "V-5", "tax_id", None]],
             "expect": {"groups": [["V-1", "V-2"], ["V-4", "V-5"]],
                        "why": "The note 'Formerly Orbit Freight' and the address still tie them."}},
            {"label": "Same name, same address", "edits": [["vendors", "V-7", "address", "4 Link Road, Surat"], ["vendors", "V-7", "tax_id", None]],
             "expect": {"groups": [["V-1", "V-2"], ["V-4", "V-5"], ["V-6", "V-7"]],
                        "why": "Same name at the same address and no registration to tell them apart: one supplier."}},
        ],
    },
    {
        "id": "catalogue", "match": "sku_map", "title": "Product catalogue mapping",
        "who": "Marketplaces, e-commerce platforms, retail and price-intelligence tools",
        "problem": "A supplier's feed has to be mapped onto your catalogue. Titles are written differently, part numbers "
                   "are sometimes missing, and the wrong colour or size is a different product.",
        "request": {"model": "matchev-latest", "sets": {
            "supplier_items": [
                {"id": "S-1", "title": "Logitech MX Master 3S mouse graphite", "mpn": "910-006559"},
                {"id": "S-2", "title": "Anker 65W USB-C charger", "mpn": "A2668"},
                {"id": "S-3", "title": "Samsung 980 PRO 2TB NVMe M.2 internal SSD", "mpn": ""},
                {"id": "S-4", "title": "Apple USB-C to Lightning Cable (1 m)", "mpn": ""}],
            "catalogue": [
                {"id": "C-1", "title": "MX Master 3S Wireless Mouse (Graphite)", "brand": "Logitech", "mpn": "910-006559"},
                {"id": "C-2", "title": "MX Master 3S Wireless Mouse (Pale Grey)", "brand": "Logitech", "mpn": "910-006560"},
                {"id": "C-3", "title": "Anker 735 Charger 65W", "brand": "Anker", "mpn": "A2668"},
                {"id": "C-4", "title": "980 PRO PCIe 4.0 NVMe SSD 1TB", "brand": "Samsung", "mpn": "MZ-V8P1T0BW"},
                {"id": "C-5", "title": "980 PRO PCIe 4.0 NVMe SSD 2TB", "brand": "Samsung", "mpn": "MZ-V8P2T0BW"},
                {"id": "C-6", "title": "USB-C to Lightning Cable (2 m)", "brand": "Apple", "mpn": "MQGH2"}]},
            "matches": {"sku_map": {
                "from": "supplier_items", "to": "catalogue", "cardinality": "1:1",
                "instructions": "Match each supplier item to the catalogue product that is the same item.",
                "criteria": {"same_item": "Same product, brand and model. A different size, colour, pack count or edition is a different item.",
                             "identifiers": "GTIN, MPN or model numbers agree when both records have them."}}}},
        "expect": {"groups": [["S-1", "C-1"], ["S-2", "C-3"], ["S-3", "C-5"]],
                   "why": "Part numbers settle the mouse and charger; the SSD is the 2TB one; the 1 m cable is not in "
                          "the catalogue (only the 2 m one is)."},
        "flips": [
            {"label": "Supplier lists 1TB", "edits": [["supplier_items", "S-3", "title", "Samsung 980 PRO 1TB NVMe M.2 internal SSD"]],
             "expect": {"groups": [["S-1", "C-1"], ["S-2", "C-3"], ["S-3", "C-4"]], "why": "Now it is the 1TB drive."}},
            {"label": "Cable is 2 m", "edits": [["supplier_items", "S-4", "title", "Apple USB-C to Lightning Cable (2 m)"]],
             "expect": {"groups": [["S-1", "C-1"], ["S-2", "C-3"], ["S-3", "C-5"], ["S-4", "C-6"]], "why": "Same length: the same cable."}},
            {"label": "No part number, pale grey", "edits": [["supplier_items", "S-1", "title", "Logitech MX Master 3S - Pale Grey"], ["supplier_items", "S-1", "mpn", ""]],
             "expect": {"groups": [["S-1", "C-2"], ["S-2", "C-3"], ["S-3", "C-5"]], "why": "Only the colour tells the two mice apart."}},
        ],
    },
    {
        "id": "kyb", "match": "kyb", "title": "Business onboarding (KYB)",
        "who": "Fintechs, B2B marketplaces, lenders, KYC and onboarding providers",
        "problem": "A new business customer signs up. Before onboarding, you confirm which registered company it is. "
                   "Names change, look-alike names exist, and some applicants are not in the register at all.",
        "request": {"model": "matchev-latest", "sets": {
            "applicants": [
                {"id": "A-1", "name": "Lumen Analytics Ltd", "address": "12 Baker Street, London W1U 3BW", "company_number": ""},
                {"id": "A-2", "name": "Bluefin Data Ltd", "address": "Unit 4, Quay House, Bristol BS1 4QA", "company_number": ""},
                {"id": "A-3", "name": "Heron Bikes Ltd", "address": "3 Mill Lane, York YO1 7HB", "company_number": ""}],
            "register": [
                {"id": "R-1", "name": "LUMEN ANALYTICS LIMITED", "company_number": "09876543", "address": "12 BAKER STREET, LONDON, W1U 3BW", "status": "active", "previous_names": ""},
                {"id": "R-2", "name": "LUMEN ANALYTICA LTD", "company_number": "11223344", "address": "8 PARK ROW, LEEDS, LS1 5HD", "status": "dissolved", "previous_names": ""},
                {"id": "R-3", "name": "SEAGULL DATA LIMITED", "company_number": "08765432", "address": "UNIT 4 QUAY HOUSE, BRISTOL, BS1 4QA", "status": "active", "previous_names": "BLUEFIN DATA LTD (until 2024)"},
                {"id": "R-4", "name": "HERON BICYCLE IMPORTS LIMITED", "company_number": "07654321", "address": "40 HIGH STREET, CARDIFF, CF10 1PU", "status": "active", "previous_names": ""}]},
            "matches": {"kyb": {
                "from": "applicants", "to": "register", "cardinality": "1:1",
                "instructions": "Match each applicant to the register entry for the same company, or none.",
                "criteria": {"same_company": "Same registered company: the name or a previous name, and the address, agree. A similar name alone is not enough."}}}},
        "expect": {"groups": [["A-1", "R-1"], ["A-2", "R-3"]],
                   "why": "Lumen is registered at the same address; Bluefin renamed itself Seagull Data in 2024; Heron "
                          "Bikes in York is not Heron Bicycle Imports in Cardiff."},
        "flips": [
            {"label": "Applicant gives a Leeds address", "edits": [["applicants", "A-1", "address", "8 Park Row, Leeds LS1 5HD"]],
             "expect": {"groups": [["A-2", "R-3"]],
                        "why": "The name is Lumen Analytics but the address is the dissolved look-alike's: a person should check."}},
            {"label": "Register has no previous name", "edits": [["register", "R-3", "previous_names", ""]],
             "expect": {"groups": [["A-1", "R-1"]],
                        "why": "Only the address links Bluefin to Seagull Data: not enough to onboard on."}},
        ],
    },
]


def variants(sc):
    """(label, request, expect) for the scenario as written and each flip."""
    yield "As written", sc["request"], sc["expect"]
    for f in sc["flips"]:
        req = copy.deepcopy(sc["request"])
        for set_name, rid, field, value in f["edits"]:
            next(r for r in req["sets"][set_name] if r["id"] == rid)[field] = value
        yield f["label"], req, f["expect"]


def _groups(answer):
    out = []
    for g in answer["groups"]:
        ids = g["ids"] if "ids" in g else g["from"] + g["to"]
        if len(ids) > 1:
            out.append({"ids": ids, "p": round(float(g["p"]), 4), "adjustments": g.get("adjustments", []),
                        "open": g.get("open", {}), "residual": g.get("residual")})
    return out


def grade(expect, groups):
    """Right when the groups at p >= 0.5 are exactly the expected ones and carry the expected adjustment types."""
    got = {frozenset(g["ids"]): g for g in groups if g["p"] >= 0.5}
    if set(got) != {frozenset(e) for e in expect["groups"]}:
        return False
    for rid, types in expect.get("types", {}).items():
        g = next(g for k, g in got.items() if rid in k)
        if sorted({a["type"] for a in g["adjustments"]}) != sorted(types):
            return False
    return True


def _baseline(name, req):
    """A code baseline answering the whole request, checked like match() is."""
    v = validate_request(req)
    resp = BASELINES[name](req, v, {mid: candidates(v, mid, 30) for mid in v["specs"]})
    errors = check_answers(req, resp)
    if errors:
        raise RuntimeError(f"{name} broke the contract: {errors[:3]}")
    return resp


def run(chooser, tag, baseline=None):
    results = []
    for sc in SCENARIOS:
        for label, req, expect in variants(sc):
            t0 = time.perf_counter()
            try:
                resp = _baseline(baseline, copy.deepcopy(req)) if baseline else match(copy.deepcopy(req), chooser)
            except ValueError as e:   # a baseline that cannot answer: Splink on amounts, or its fit failing on a few records
                results.append({"scenario": sc["id"], "variant": label, "right": None, "no_answer": str(e)})
                continue
            ans = resp["answers"][sc["match"]]
            groups = _groups(ans)
            results.append({"scenario": sc["id"], "variant": label, "right": grade(expect, groups), "groups": groups,
                            "unmatched": ans.get("unmatched"), "seconds": round(time.perf_counter() - t0, 2)})
            print(f"{tag} {sc['id']} / {label}: {'right' if results[-1]['right'] else 'MISS'} "
                  f"{[(g['ids'], g['p']) for g in groups]}", flush=True)
    src = Path(__file__).read_bytes()
    return {"tag": tag, "model": VERSION, "created_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
            "scenarios_sha256": hashlib.sha256(src).hexdigest(), "right": sum(bool(r["right"]) for r in results),
            "total": sum(r["right"] is not None for r in results), "results": results}


def page(out):
    reports = [json.loads(p.read_text()) for p in sorted((ROOT / "reports" / "scenarios").glob("*.json"))]
    html = (ROOT / "demo" / "template.html").read_text()
    brand = ROOT / "docs" / "assets" / "brand"
    html = html.replace("<!--LOGO-->", "".join(f'<span class="logo-{t}">{(brand / f"logo-{t}.svg").read_text().strip()}</span>'
                                               for t in ("light", "dark")))
    data = json.dumps({"scenarios": SCENARIOS, "reports": reports}, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(html.replace("/*DATA*/null", data))
    print(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--adapter", help="trained adapter directory (MLX: run `fast merge` first)")
    r.add_argument("--code", action="store_true", help="no model: match() answers with the terms rules engine")
    r.add_argument("--baseline", choices=sorted(BASELINES), help="a code baseline on its own (rules, splink, ...)")
    r.add_argument("--tag")
    r.add_argument("--rotations", type=int, default=1)
    r.add_argument("--chooser", choices=["jev", "claude-haiku-5-5", "claude-sonnet-5-5"],
                   help="a measured outside model in the judgment layer (matchev.external; measurement only, never training)")
    sub.add_parser("page")
    args = ap.parse_args(argv)
    if args.cmd == "page":
        return page(ROOT / "demo" / "index.html")
    chooser, tag = None, args.tag or args.baseline or args.chooser or "code"
    if args.chooser:
        from .external import Claude, Jev
        chooser = Jev() if args.chooser == "jev" else Claude(args.chooser, "low")
    elif not args.code and not args.baseline:
        from .fast import chooser as make
        chooser = make(argparse.Namespace(backend="mlx", adapter=args.adapter, size_model="4b", rotations=args.rotations))
    report = run(chooser, tag, args.baseline)
    if args.chooser:
        from .external import cost
        report |= {"usage": dict(chooser.usage), "cost_usd": round(cost(args.chooser, chooser.usage), 4)}
        print(f"{tag}: ${report['cost_usd']} ({dict(chooser.usage)})")
    path = ROOT / "reports" / "scenarios" / f"{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print(f"{tag}: {report['right']} of {report['total']} right -> {path}")


if __name__ == "__main__":
    main()
