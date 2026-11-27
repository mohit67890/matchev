"""Synthetic record sets with known answers: the generator.

A case is one request (one match spec) plus its ground truth, shaped like a response so the checker can verify it. A family is
one kind of mess. HELDOUT families never appear in the train split: they test generalisation to unseen kinds of mess.

Every amount is built in Decimal and amounts are kept apart on purpose (base >= 20,000, so a bank fee <= 50, an FX gap
<= 0.5%, a discount >= 1% and withholding >= 5% of base can't explain the same gap). Combined families can still be ambiguous.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal

VERSION = "gen-0.2.0"
MODEL = "matchev-latest"
SETTLEMENT = ["exact", "multi_invoice", "withholding", "bank_fee", "fx", "partial", "ref_typo", "twin", "combo",
              "unapplied", "parent_payer", "early_discount"]
IDENTITY = ["typo", "suffix", "case_punct", "moved", "missing_tax_id", "shared_surname", "abbrev", "sibling"]
HELDOUT = {"parent_payer", "early_discount", "abbrev", "sibling", "late_discount"}
# Opt-in (generate(..., varied=True), settlement only): a request drawn per case (limits that let adjustment sizes overlap,
# currency, field names) and per-customer terms in a `customer_terms` set, so a gap's size no longer names its type and
# a bounded search over amounts alone is not enough. `late_discount` (a discount taken after its window: a short payment,
# left open) exists only there.
VARIED_FAMILIES = ["late_discount"]
# Revision of the varied request's wording (criteria and adjustment text name the renamed fields since .1). Recorded in
# `generator`; not in the seed, so records stay identical across revisions.
VARIED_REVISION = "varied.1"
# Opt-in (generate(..., messy=True), settlement only; implies varied): the party and the terms become messy text, as in
# real bank statements and customer masters. Real company names (Companies House renames: the train split from one half
# of companies, dev and test from the other); payments carry one bank narration (payer name abbreviated and cut short,
# reference inside) instead of payer and ref fields; some customers still pay under their former name, stated only in a
# free-text `customer_notes` row; half the customers have their terms in such a note rather than in `customer_terms`.
# MESSY_HELDOUT styles never appear in the train split: the UPI narration format and the "2/10 net 30" terms notation.
MESSY_HELDOUT = {"upi", "net_notation"}
NARRATION_FIELDS = ["narration", "description", "particulars", "details"]
_ABBR = {"LIMITED": "LTD", "PRIVATE": "PVT", "HOLDINGS": "HLDGS", "INDUSTRIES": "INDS", "ENGINEERING": "ENGG",
         "SERVICES": "SERV", "INTERNATIONAL": "INTL", "COMPANY": "CO", "TECHNOLOGIES": "TECH", "SOLUTIONS": "SOLN",
         "MANAGEMENT": "MGMT", "AND": "&", "GROUP": "GRP", "TRADING": "TRDG"}


def _bank_name(rng, name):
    """A payer name as a bank narration writes it: upper case, words abbreviated, legal suffix often dropped, cut short."""
    words = [_ABBR.get(w, w) if rng.random() < 0.7 else w for w in name.upper().replace(".", "").split()]
    if len(words) > 1 and words[-1] in ("LTD", "LIMITED", "LLP", "PLC") and rng.random() < 0.4:
        words = words[:-1]
    return " ".join(words)[:rng.choice([14, 18, 22, 30])].strip()


def _narration(rng, name, ref, train):
    """(format, narration) for a payment from `name` with reference text `ref`."""
    fmts = ["neft", "rtgs", "imps", "trf", "clg"] + ([] if train else ["upi"])
    fmt = rng.choice(fmts)
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    bank = rng.choice(["HDFC", "ICIC", "SBIN", "UTIB", "KKBK"])
    n = _bank_name(rng, name)
    text = {"neft": f"NEFT/{bank}N{digits(12)}/{n}/{ref}", "rtgs": f"RTGS-{bank}R{digits(14)}-{n}-{ref}",
            "imps": f"IMPS/P2A/{digits(12)}/{n}/{ref}", "trf": f"BY TRF {n} {ref}", "clg": f"CLG CHQ {digits(6)} {n} {ref}",
            "upi": f"UPI/{digits(12)}/{n.replace(' ', '')}/{ref or 'NA'}"}[fmt]
    return fmt, text.rstrip("/- ")


def _pct(r):
    return f"{float(r) * 100:g}"


def _terms_note(rng, c, train):
    """(style, sentence) stating a customer's withholding rate and discount terms in words."""
    w, d, n = _pct(c["wh"]), _pct(c["disc"]), c["days"]
    styles = ["tds", "wht", "plain"] + ([] if train else ["net_notation"])
    style = rng.choice(styles)
    return style, {"tds": f"Deducts TDS at {w}% of taxable value. {d}% discount if paid within {n} days.",
                   "wht": f"Pays net of {w}% WHT. Prompt-payment discount {d}% ({n} days).",
                   "plain": f"Withholding tax: {w}%. Early payment: {d}% off within {n} days of invoice date.",
                   "net_notation": f"Terms {d}/{n} net 30; withholds {w}% on the taxable value."}[style]
# Opt-in (generate(..., real_names=True)): a real company rename from Companies House, old and new name at the real
# registered address. Not in IDENTITY, so default cases and the generator version stay unchanged.
REAL_NAME_FAMILIES = ["rebrand"]
# Families whose records must stay ungrouped; the rest each produce one truth group.
DECOYS = {"unapplied", "twin", "shared_surname", "sibling"}

BRANDS = ["Acme", "Orion", "Zenith", "Sapphire", "Nimbus", "Vertex", "Lotus", "Everest", "Indus", "Banyan", "Peacock",
          "Meridian", "Saffron", "Cobalt", "Kaveri", "Horizon", "Granite", "Monsoon", "Tusker", "Coral", "Pinnacle",
          "Aravali", "Sterling", "Neel", "Kesar", "Trident", "Vista", "Harbor", "Quartz", "Summit"]
TRADES = ["Industries", "Textiles", "Logistics", "Pharma", "Foods", "Engineering", "Polymers", "Steel", "Electricals",
          "Agro", "Packaging", "Chemicals", "Motors", "Exports", "Infra", "Paper", "Ceramics", "Systems"]
SUFFIXES = {"Pvt Ltd": "Private Limited", "Private Limited": "Pvt Ltd", "Ltd": "Limited", "Limited": "Ltd", "LLP": "L.L.P."}
FIRST = ["Arun", "Vijay", "Suresh", "Ramesh", "Anil", "Deepak", "Sanjay", "Rajesh", "Mahesh", "Prakash", "Kiran", "Ashok"]
SURNAMES = ["Kumar", "Sharma", "Patel", "Shah", "Gupta", "Mehta", "Iyer", "Reddy", "Nair", "Singh", "Joshi", "Rao"]
FIRMS = ["& Sons", "Brothers", "Enterprises", "Traders", "& Co"]
STREETS = ["MG Road", "Station Road", "Ring Road", "Link Road", "Nehru Nagar", "Industrial Area", "Market Yard", "Civil Lines"]
CITIES = ["Pune", "Mumbai", "Delhi", "Ahmedabad", "Chennai", "Bengaluru", "Hyderabad", "Jaipur", "Surat", "Indore"]
START = date(2026, 9, 1)

CASH_SPEC = {
    "from": "payments",
    "to": "invoices",
    "cardinality": "N:M",
    "instructions": "Match each bank payment to the invoices it settles. `customer_parents` lists known parent companies.",
    "criteria": {
        "same_party": "Payer is the invoiced customer, its parent or subsidiary, or a known alias.",
        "dates": "Payment is on or after the invoice date, unless `ref` marks it as an advance.",
        "reference": "If `ref` names invoices, prefer those; references can be partial or mistyped.",
    },
    "rules": ["from.currency = to.currency"],
    "balance": {"from": "amount", "to": "total"},
    "adjustments": {
        "withholding_tax": {"instructions": "Tax deducted at source on the invoice `base`.", "per": "to",
                            "max_pct": 0.10, "of": "base"},
        "bank_fee": {"instructions": "Flat charge deducted by the bank.", "max": 50},
        "fx_difference": {"instructions": "Rounding or exchange-rate difference.", "sign": "either",
                          "max_pct": 0.005, "of": "total"},
        "early_payment_discount": {"instructions": "Discount for paying within terms.", "per": "to",
                                   "max_pct": 0.02, "of": "total"},
    },
    "allow_partial": True,
    "tolerance": 1,
}

DEDUPE_SPEC = {
    "from": "vendors",
    "to": "vendors",
    "instructions": "Group the records in `vendors` that are the same legal entity.",
    "criteria": {"same_entity": "Same registered business; a matching `tax_id` is strong evidence, a shared surname "
                                "alone is not."},
    "adjustments": {
        "renamed": {"instructions": "Name written differently or changed (abbreviation, legal suffix, rebrand).",
                    "field": "name"},
        "moved": {"instructions": "Address changed or written differently.", "field": "address"},
    },
}


def num(d: Decimal):
    """Decimal -> JSON number, exact to 2 places."""
    d = d.quantize(Decimal("0.01"))
    return int(d) if d == d.to_integral_value() else float(d)


def cents(rng, low, high):
    return Decimal(rng.randrange(int(low * 100), int(high * 100))) / 100


class _Names:
    """Unique company names and tax ids within one case, so ground truth never merges two real entities by accident."""

    def __init__(self, rng):
        self.rng, self.used, self.tax_ids = rng, set(), set()

    def _unique(self, make):
        for _ in range(1000):
            name = make()
            key = "".join(ch for ch in name.lower() if ch.isalnum())
            if key not in self.used:
                self.used.add(key)
                return name
        raise RuntimeError("ran out of unique names")

    def company(self, suffix=None):
        r = self.rng
        return self._unique(lambda: f"{r.choice(BRANDS)} {r.choice(TRADES)} {suffix or r.choice(list(SUFFIXES))}")

    def firm(self, surname=None):
        r = self.rng
        return self._unique(lambda: f"{r.choice(FIRST)} {surname or r.choice(SURNAMES)} {r.choice(FIRMS)}")

    def tax_id(self):
        r = self.rng
        letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        while True:
            t = (f"{r.randrange(1, 37):02d}" + "".join(r.choice(letters) for _ in range(5))
                 + f"{r.randrange(10000):04d}" + r.choice(letters) + "1Z" + r.choice(letters + "0123456789"))
            if t not in self.tax_ids:
                self.tax_ids.add(t)
                return t


# ----------------------------------------------------------------------------------------------- settlement (cash application)

def _varied_spec(rng, messy=False):
    """(request spec, record field names, limits) for one varied case."""
    cfg = {"currency": rng.choice(["INR", "USD", "EUR", "GBP", "AED"]), "fee_max": rng.choice([25, 50, 100, 250, 500]),
           "fx_pct": rng.choice([0.002, 0.005, 0.01, 0.02]), "disc_max": rng.choice([0.02, 0.03]),
           "wh_max": rng.choice([0.05, 0.10]), "base_low": 2_000}
    f = {"amount": rng.choice(["amount", "amt", "credit", "value"]), "ref": rng.choice(["ref", "reference", "narration", "memo"]),
         "payer": rng.choice(["payer", "remitter", "from_name"]), "total": rng.choice(["total", "gross", "amount_due"]),
         "base": rng.choice(["base", "net", "taxable_value"])}
    if messy:
        f["ref"] = rng.choice(NARRATION_FIELDS)
    spec = {**CASH_SPEC,
            "instructions": "Match each bank payment to the invoices it settles. `customer_parents` lists known parent "
                            "companies; `customer_terms` gives each customer's withholding rate and early-payment terms.",
            "criteria": {**CASH_SPEC["criteria"],
                         "dates": f"Payment is on or after the invoice date, unless `{f['ref']}` marks it as an advance.",
                         "reference": f"If `{f['ref']}` names invoices, prefer those; references can be partial or mistyped.",
                         "terms": "Withholding is the customer's `withholding_rate` of the invoice base. A discount is allowed "
                                  "only if the payment date is within `discount_days` of the invoice date; a discount taken "
                                  "later is a short payment and stays open on the invoice."},
            "balance": {"from": f["amount"], "to": f["total"]},
            "adjustments": {
                "withholding_tax": {**CASH_SPEC["adjustments"]["withholding_tax"], "max_pct": cfg["wh_max"], "of": f["base"],
                                    "instructions": f"Tax deducted at source on the invoice `{f['base']}`."},
                "bank_fee": {**CASH_SPEC["adjustments"]["bank_fee"], "max": cfg["fee_max"]},
                "fx_difference": {**CASH_SPEC["adjustments"]["fx_difference"], "max_pct": cfg["fx_pct"], "of": f["total"]},
                "early_payment_discount": {**CASH_SPEC["adjustments"]["early_payment_discount"], "max_pct": cfg["disc_max"],
                                           "of": f["total"]}}}
    if messy:
        spec["instructions"] = ("Match each bank payment to the invoices it settles. The payment's `" + f["ref"] + "` is the "
                                "bank's narration: it holds the payer's name, often abbreviated or cut short, and any "
                                "reference. `customer_parents` lists known parent companies; `customer_terms` and the "
                                "free-text `customer_notes` give each customer's withholding rate, early-payment terms and "
                                "former names.")
        spec["criteria"] = {**spec["criteria"],
                            "same_party": "Payer is the invoiced customer (also under a former name stated in "
                                          "`customer_notes`), its parent or subsidiary, or a known alias.",
                            "terms": "Withholding is the customer's withholding rate of the invoice base, from "
                                     "`customer_terms` or `customer_notes`. A discount is allowed only if the payment date "
                                     "is within the customer's discount days of the invoice date; a discount taken later is "
                                     "a short payment and stays open on the invoice."}
    return spec, f, cfg


def _settlement_case(rng, families, varied=False, messy=None):
    """messy: (real rename pool, train split?) or None."""
    names = _Names(rng)
    spec, fields, cfg = _varied_spec(rng, bool(messy)) if varied else (CASH_SPEC, None, None)

    def real_company():
        for _ in range(1000):
            r = rng.choice(messy[0])
            keys = {"".join(ch for ch in r[k].lower() if ch.isalnum()) for k in ("new", "old")}
            if not keys & names.used:
                names.used |= keys
                return r
        raise RuntimeError("ran out of unique real names")
    cur = cfg["currency"] if cfg else "INR"
    customers = [{"name": names.company(), "parent": None} for _ in range(max(rng.randint(5, 9), len(families) // 6))]
    if messy:   # real names; some customers renamed, paying under the old name; half with their terms only in a note
        for c in customers:
            r = real_company()
            c |= {"name": r["new"], "old": r["old"] if rng.random() < 0.3 else None, "changed": r["changed"][:4],
                  "in_notes": rng.random() < 0.5}
    if cfg:
        for c in customers:
            c["wh"] = rng.choice([r for r in (Decimal("0.01"), Decimal("0.02"), Decimal("0.05"), Decimal("0.10"))
                                  if r <= Decimal(str(cfg["wh_max"]))])
            c["disc"] = rng.choice([r for r in (Decimal("0.01"), Decimal("0.015"), Decimal("0.02"), Decimal("0.03"))
                                    if r <= Decimal(str(cfg["disc_max"]))])
            c["days"] = rng.choice([7, 10, 15])
    invoices, payments, parents, groups, singles = [], [], [], [], []
    old_of = {c["name"]: c["old"] for c in customers if messy and c["old"]}
    pay_meta = {}
    parent_of_brand = {}
    inv_no, pay_no = iter(range(rng.randrange(1000, 8000), 10**6)), iter(range(rng.randrange(10, 900), 10**6))

    def invoice(cust, base=None, when=None):
        low = cfg["base_low"] if cfg else 20_000
        base = base if base is not None else Decimal(rng.randrange(low, 400_000, rng.choice([1, 10, 100, 1000])))
        tax = (base * Decimal("0.18")).quantize(Decimal("0.01"))
        when = when or START + timedelta(days=rng.randrange(0, 45))
        inv = {"id": f"INV-{next(inv_no)}", "customer": cust["name"], "date": when.isoformat(), "currency": cur,
               "base": num(base), "tax": num(tax), "total": num(base + tax)}
        invoices.append(inv)
        return inv, base + tax

    def payer(name):
        core = name.rsplit(" ", 2)[0] if name.endswith(("Pvt Ltd", "Private Limited")) else name.rsplit(" ", 1)[0]
        return rng.choice([name.upper(), core.upper(), name, f"M/S {core.upper()}"])

    def payment(name, amount, invs, ref, after=None):
        last = max(date.fromisoformat(i["date"]) for i in invs) if invs else START + timedelta(days=30)
        if messy:
            fmt, ref = _narration(rng, old_of.get(name, name), ref, messy[1])
            pay = {"id": f"PAY-{next(pay_no)}"}
            pay_meta[pay["id"]] = {"fmt": fmt, "renamed": name in old_of}
        else:
            pay = {"id": f"PAY-{next(pay_no)}", "payer": payer(name)}   # payer before date: keeps gen-0.2.0's draws
        after = after if after is not None else rng.randrange(3, 40)
        pay |= {"date": (last + timedelta(days=after)).isoformat(), "currency": cur, "amount": num(amount), "ref": ref}
        payments.append(pay)
        return pay

    def ref_for(invs):
        ids = [i["id"] for i in invs]
        if len(ids) == 1:
            return rng.choice([ids[0], ids[0].replace("-", ""), f"Payment {ids[0]}", ""])
        return "INV" + "/".join(i.split("-")[1] for i in ids)

    def group(fam, pay, invs, adjustments=(), open_=None):
        groups.append({"from": [pay["id"]], "to": [i["id"] for i in invs], "p": 1.0, "adjustments": list(adjustments),
                       "open": open_ or {}, "residual": 0, "alternatives": [], "family": fam})
        if messy:   # what makes this group hard, for per-slice scores
            m, c = pay_meta[pay["id"]], next(c for c in customers if c["name"] == invs[0]["customer"])
            groups[-1]["tags"] = [m["fmt"]] + (["renamed_payer"] if m["renamed"] else []) + (
                ["terms_in_notes"] if c["in_notes"] and (adjustments or open_) else [])

    for fam in families:
        cust = rng.choice(customers)
        if fam in ("exact", "ref_typo", "parent_payer"):
            inv, total = invoice(cust)
            ref = ref_for([inv])
            if fam == "ref_typo":
                digits = list(inv["id"].split("-")[1])
                k = rng.randrange(len(digits) - 1)
                digits[k], digits[k + 1] = digits[k + 1], digits[k]
                ref = rng.choice(["INV", "INV-", "Inv "]) + "".join(digits if digits != list(inv["id"][4:]) else digits[:-1])
            name = cust["name"]
            if fam == "parent_payer":
                if cust["parent"] is None:
                    brand = cust["name"].split()[0]
                    if brand not in parent_of_brand:  # sister companies share one parent
                        parent_of_brand[brand] = names._unique(lambda: f"{brand} Holdings {rng.choice(['Ltd', 'Limited'])}")
                    cust["parent"] = parent_of_brand[brand]
                    parents.append({"id": f"CP-{len(parents) + 1}", "child": cust["name"], "parent": cust["parent"]})
                name, ref = cust["parent"], rng.choice(["", ref])
            group(fam, payment(name, total, [inv], ref), [inv])
        elif fam == "multi_invoice":
            pairs = [invoice(cust) for _ in range(rng.randint(2, 3))]
            invs = [i for i, _ in pairs]
            group(fam, payment(cust["name"], sum(t for _, t in pairs), invs, ref_for(invs)), invs)
        elif fam == "withholding":
            inv, total = invoice(cust)
            rate = cust["wh"] if cfg else rng.choice([Decimal("0.05"), Decimal("0.10")])
            w = (Decimal(str(inv["base"])) * rate).quantize(Decimal("0.01"))
            pay = payment(cust["name"], total - w, [inv], ref_for([inv]))
            group(fam, pay, [inv], [{"type": "withholding_tax", "on": inv["id"], "amount": num(w)}])
        elif fam == "bank_fee":
            inv, total = invoice(cust)
            fee = cents(rng, 1, cfg["fee_max"]) if cfg else Decimal(rng.choice(["5", "10", "15", "17.70", "25", "29.50", "50"]))
            group(fam, payment(cust["name"], total - fee, [inv], ref_for([inv])), [inv],
                  [{"type": "bank_fee", "amount": num(fee)}])
        elif fam == "fx":
            inv, total = invoice(cust)
            gap = (cents(rng, 1, total * Decimal(str(cfg["fx_pct"]))) if cfg else cents(rng, 51, total * Decimal("0.004"))) * rng.choice([1, -1])
            group(fam, payment(cust["name"], total - gap, [inv], ref_for([inv])), [inv],
                  [{"type": "fx_difference", "amount": num(gap)}])
        elif fam in ("early_discount", "late_discount"):
            inv, total = invoice(cust)
            rate = cust["disc"] if cfg else rng.choice([Decimal("0.01"), Decimal("0.015"), Decimal("0.02")])
            d = (total * rate).quantize(Decimal("0.01"), rounding=ROUND_DOWN)  # rounding up could pass the 2% limit
            if fam == "late_discount":   # taken after the window: a short payment, open on the invoice
                group(fam, payment(cust["name"], total - d, [inv], ref_for([inv]), cust["days"] + rng.randrange(3, 30)),
                      [inv], open_={inv["id"]: num(d)})
            else:
                after = rng.randrange(1, cust["days"] + 1) if cfg else None
                group(fam, payment(cust["name"], total - d, [inv], ref_for([inv]), after), [inv],
                      [{"type": "early_payment_discount", "on": inv["id"], "amount": num(d)}])
        elif fam == "partial":
            inv, total = invoice(cust)
            paid = (total * Decimal(rng.randrange(30, 80)) / 100).quantize(Decimal("1"))
            ref = rng.choice([f"{inv['id']} part", f"Part payment {inv['id']}", "on account"])
            group(fam, payment(cust["name"], paid, [inv], ref), [inv], open_={inv["id"]: num(total - paid)})
        elif fam == "combo":
            rate = cust["wh"] if cfg else rng.choice([Decimal("0.05"), Decimal("0.10")])
            pairs = [invoice(cust) for _ in range(rng.randint(2, 3))]
            invs = [i for i, _ in pairs]
            adj = [{"type": "withholding_tax", "on": i["id"],
                    "amount": num((Decimal(str(i["base"])) * rate).quantize(Decimal("0.01")))} for i in invs]
            fee = cents(rng, 1, cfg["fee_max"]) if cfg else Decimal(rng.choice(["10", "25", "50"]))
            adj.append({"type": "bank_fee", "amount": num(fee)})
            paid = sum(t for _, t in pairs) - sum(Decimal(str(a["amount"])) for a in adj)
            group(fam, payment(cust["name"], paid, invs, ref_for(invs)), invs, adj)
        elif fam == "twin":
            when = START + timedelta(days=rng.randrange(0, 30))
            inv, total = invoice(cust, when=when)
            twin, _ = invoice(cust, base=Decimal(str(inv["base"])), when=when + timedelta(days=rng.randrange(7, 15)))
            group(fam, payment(cust["name"], total, [inv], inv["id"]), [inv])
            singles.append({"side": "to", "id": twin["id"], "family": fam})
        elif fam == "unapplied":
            pay = payment(real_company()["new"] if messy else names.company(), Decimal(rng.randrange(5_000, 200_000)), [],
                          rng.choice(["", "advance"]))
            singles.append({"side": "from", "id": pay["id"], "family": fam})
        else:
            raise ValueError(f"unknown settlement family {fam!r}")
    for _ in range(max(rng.randint(2, 5), len(families) // 4)):
        inv, _ = invoice(rng.choice(customers))
        singles.append({"side": "to", "id": inv["id"], "family": "open_invoice"})
    rng.shuffle(invoices)
    rng.shuffle(payments)

    unmatched = {"from": [], "to": []}
    for s in singles:
        unmatched[s["side"]].append({"id": s["id"], "reason": "no_match"})
    sets = {"invoices": invoices, "payments": payments, "customer_parents": parents}
    if cfg:
        rename = {"amount": fields["amount"], "ref": fields["ref"], "payer": fields["payer"]}
        sets["payments"] = [{rename.get(k, k): v for k, v in r.items()} for r in payments]
        rename = {"total": fields["total"], "base": fields["base"]}
        sets["invoices"] = [{rename.get(k, k): v for k, v in r.items()} for r in invoices]
        sets["customer_terms"] = [{"id": f"CT-{i + 1}", "customer": c["name"], "withholding_rate": float(c["wh"]),
                                   "discount_pct": float(c["disc"]), "discount_days": c["days"]} for i, c in enumerate(customers)
                                  if not (messy and c["in_notes"])]
        if messy:
            notes = []
            for c in customers:
                text = []
                if c["in_notes"]:
                    c["note_style"], sentence = _terms_note(rng, c, messy[1])
                    text.append(sentence)
                if c["old"]:
                    text.append(rng.choice([f"Formerly {c['old']}.", f"Previously {c['old']}; renamed {c['changed']}.",
                                            f"Name changed from {c['old']} in {c['changed']}."]))
                if text:
                    notes.append({"id": f"CN-{len(notes) + 1}", "customer": c["name"], "note": " ".join(text)})
            sets["customer_notes"] = notes
            style = {c["name"]: c.get("note_style") for c in customers}
            customer_of = {i["id"]: i["customer"] for i in invoices}
            for g in groups:   # the note phrasing behind a terms_in_notes group ("net_notation" is held out of train)
                if "terms_in_notes" in g["tags"]:
                    g["tags"].append(f"note:{style[customer_of[g['to'][0]]]}")
    request = {"model": MODEL, "sets": sets, "matches": {"cash": spec}}
    truth = {"cash": {"type": "match", "groups": groups, "unmatched": unmatched, "singles": singles}}
    return request, truth


# ------------------------------------------------------------------------------------------------------- identity (dedupe)

def _typo(rng, text):
    letters = [i for i, ch in enumerate(text) if ch.isalpha()]
    i = rng.choice(letters)
    op = rng.choice(["swap", "drop", "double"])
    if op == "swap" and i + 1 < len(text) and text[i + 1].isalpha():
        return text[:i] + text[i + 1] + text[i] + text[i + 2:]
    if op == "drop":
        return text[:i] + text[i + 1:]
    return text[:i] + text[i] + text[i:]


def _swap_suffix(name):
    for old, new in SUFFIXES.items():
        if name.endswith(" " + old):
            return name[: -len(old)] + new
    return name.replace("&", "and") if "&" in name else name + " Ltd"


def _address(rng):
    return f"{rng.randrange(1, 400)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"


def _identity_case(rng, families, renames=None):
    names = _Names(rng)
    vendors, groups, singles = [], [], []
    vid = iter(range(rng.randrange(100, 900), 10**6))

    def vendor(name, tax_id, address):
        v = {"id": f"V-{next(vid)}", "name": name, "tax_id": tax_id, "address": address}
        vendors.append(v)
        return v

    for fam in families:
        if fam == "rebrand":
            r = rng.choice(renames)
            base = vendor(r["old"], names.tax_id(), r["address"])
            d = vendor(r["new"], base["tax_id"] if rng.random() < 0.5 else None, r["address"])
            groups.append({"ids": [base["id"], d["id"]], "p": 1.0, "alternatives": [], "family": fam,
                           "adjustments": [{"type": "renamed", "field": "name", "on": d["id"]}]})
            continue
        person = fam in ("shared_surname",) or (fam == "abbrev" and rng.random() < 0.5)
        base = vendor(names.firm() if person else names.company(), names.tax_id(), _address(rng))
        if fam == "shared_surname":
            surname = base["name"].split()[1]
            city = base["address"].rsplit(", ", 1)[1]
            d = vendor(names.firm(surname=surname), names.tax_id(), f"{rng.randrange(1, 400)} {rng.choice(STREETS)}, {city}")
            singles.append({"side": "ids", "id": d["id"], "family": fam})
            continue
        if fam == "sibling":
            brand = base["name"].split()[0]
            d = vendor(names._unique(lambda: f"{brand} {rng.choice(TRADES)} {rng.choice(list(SUFFIXES))}"),
                       names.tax_id(), base["address"])
            singles.append({"side": "ids", "id": d["id"], "family": fam})
            continue
        name, address, adj = base["name"], base["address"], []
        tax_id = None if (fam == "missing_tax_id" or rng.random() < 0.5) and fam != "moved" else base["tax_id"]
        if fam == "typo":
            name = _typo(rng, name)
        elif fam in ("suffix", "missing_tax_id"):
            name = _swap_suffix(name)
        elif fam == "case_punct":
            name = rng.choice([name.upper(), "M/s. " + name, name.upper().replace("PVT LTD", "PVT. LTD.")])
        elif fam == "abbrev":
            words = name.split()
            name = (f"{words[0][0]}. " + " ".join(words[1:])) if person else \
                " ".join([words[0], words[1][:3] + "."] + words[2:])
        elif fam == "moved":
            address = _address(rng)
        else:
            raise ValueError(f"unknown identity family {fam!r}")
        if name != base["name"]:
            adj.append({"type": "renamed", "field": "name"})
        if address != base["address"]:
            adj.append({"type": "moved", "field": "address"})
        d = vendor(name, tax_id, address)
        for a in adj:
            a["on"] = d["id"]
        groups.append({"ids": [base["id"], d["id"]], "p": 1.0, "adjustments": adj, "alternatives": [], "family": fam})
    for _ in range(max(rng.randint(4, 8), len(families) // 2)):
        v = vendor(names.company(), names.tax_id(), _address(rng))
        singles.append({"side": "ids", "id": v["id"], "family": "distinct"})
    rng.shuffle(vendors)
    request = {"model": MODEL, "sets": {"vendors": vendors}, "matches": {"vendor_dedupe": DEDUPE_SPEC}}
    truth = {"vendor_dedupe": {"type": "dedupe", "groups": groups, "singles": singles}}
    return request, truth


BUILDERS = {"settlement": (SETTLEMENT, _settlement_case), "identity": (IDENTITY, _identity_case)}


def generate(kind: str, n: int, seed: int = 0, split: str = "test", size: int | None = None, real_names: bool = False,
             varied: bool = False, messy: bool = False):
    """n cases of one kind. The train split never draws a HELDOUT family; test draws from all of them.

    `size` is the number of families per case (default 6-12). Customers, open invoices and distinct vendors grow with it,
    so large cases have many look-alike records, as real ledgers do. `real_names` adds the `rebrand` family (identity
    only), drawn from real Companies House renames: the train split from one half of companies, dev and test from the other.
    `varied` (settlement only) draws the request per case and adds customer terms; see VARIED_FAMILIES. `messy` (implies
    varied) makes the party and the terms messy text; see MESSY_HELDOUT.
    """
    if split not in ("train", "dev", "test"):
        raise ValueError("split must be train, dev or test")
    families, build = BUILDERS[kind]
    version = label = VERSION
    if messy:
        if kind != "settlement":
            raise ValueError("messy applies to settlement cases")
        from .public import renames
        pool = (renames("train" if split == "train" else "test"), split == "train")
        families = families + VARIED_FAMILIES
        version = label = f"{VERSION}+messy.1"
        build = lambda rng, drawn, _b=build: _b(rng, drawn, varied=True, messy=pool)
    elif varied:
        if kind != "settlement":
            raise ValueError("varied applies to settlement cases")
        families = families + VARIED_FAMILIES
        version = f"{VERSION}+varied"
        label = f"{VERSION}+{VARIED_REVISION}"
        build = lambda rng, drawn, _b=build: _b(rng, drawn, varied=True)
    allowed = [f for f in families if split != "train" or f not in HELDOUT]
    if real_names:
        if kind != "identity":
            raise ValueError("real_names applies to identity cases")
        from .public import renames
        pool = renames("train" if split == "train" else "test")
        allowed += REAL_NAME_FAMILIES
        version = label = f"{VERSION}+companies-house"
        build = lambda rng, drawn, _b=build: _b(rng, drawn, pool)
    cases = []
    for i in range(n):
        rng = random.Random(f"{version}:{kind}:{split}:{seed}:{i}")
        drawn = [rng.choice(allowed) for _ in range(size or rng.randint(6, 12))]
        request, truth = build(rng, drawn)
        cases.append({"id": f"{kind}-{split}-{seed}-{i}", "kind": kind, "split": split, "generator": label, "size": size,
                      "families": sorted(set(drawn)), "request": request, "truth": truth})
    return cases
