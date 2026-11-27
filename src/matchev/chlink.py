"""GLEIF to UK Companies House: a real cross-registry link with the company number as hidden truth.

GLEIF records registered with Companies House (RA000585) carry the company number. Both sides are shown without it, as in
matching a company list to the official register. Real drift does the rest: about half the GLEIF records are lapsed, so
their names and addresses can be years old, while the register shows the current ones and the previous names. The free
Companies House file holds live companies only, so a GLEIF entity dissolved since has nothing to match: `no_match` is then
the right answer.

Hard negatives from the register: companies sharing the GLEIF name's rarest word, companies at the same postcode
(formation agents host thousands), and companies whose previous name is the GLEIF name. Train and test halves are split by
a hash of the company number on both sides, so they share no record.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter

from .gleif import _csv, _record, _words

INSTRUCTIONS = ("Match each entity in `gleif` (a registration in a global register of legal entities) to its record in "
                "`companies_house`, the UK company register, if it has one. Company numbers are withheld on both sides. "
                "GLEIF records can be years out of date; the register shows current names and previous names. Companies "
                "dissolved since are missing from the register.")
_NORM = re.compile(r"[^0-9a-z]+")


def _number(raw):
    raw = (raw or "").strip().upper().replace(" ", "")
    return raw.zfill(8) if raw.isdigit() else raw


def _half(number):
    return "test" if hashlib.sha256(number.encode()).digest()[0] % 2 == 0 else "train"


def _postcode(p):
    return (p or "").upper().replace(" ", "")


def _ch_rows(zip_path):
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
        head = [h.strip() for h in next(r)]
        for row in r:
            if len(row) == len(head):   # the file has a few blank or broken lines
                yield dict(zip(head, row))


def _ch_record(row):
    previous = [f"{row[f'PreviousName_{i}.CompanyName']} (until {_date(row[f'PreviousName_{i}.CONDATE'])})"
                for i in range(1, 11) if row.get(f"PreviousName_{i}.CompanyName", "").strip()]
    rec = {"name": row["CompanyName"], "care_of": row["RegAddress.CareOf"], "po_box": row["RegAddress.POBox"],
           "address": row["RegAddress.AddressLine1"], "address_2": row["RegAddress.AddressLine2"],
           "town": row["RegAddress.PostTown"], "county": row["RegAddress.County"], "country": row["RegAddress.Country"],
           "postcode": row["RegAddress.PostCode"], "category": row["CompanyCategory"], "status": row["CompanyStatus"],
           "incorporated": _date(row["IncorporationDate"]),
           "sic": [row[f"SICCode.SicText_{i}"] for i in range(1, 5) if row.get(f"SICCode.SicText_{i}", "").strip()],
           "previous_names": previous}
    return {k: v.strip() if isinstance(v, str) else v for k, v in rec.items() if v and (not isinstance(v, str) or v.strip())}


def _date(d):
    d = (d or "").strip()
    return f"{d[6:10]}-{d[3:5]}-{d[0:2]}" if len(d) == 10 and d[2] == "/" else d


def build(entity_zip, ch_zip, out_paths, sizes, seed=0):
    """out_paths/sizes: {"test": ..., "train": ...}. One pass over each source builds both halves."""
    rng = random.Random(f"chlink:{seed}")
    # 1. GLEIF entities registered with Companies House; one per company number, no duplicates or sole proprietors.
    by_number, seen = {}, Counter()
    for row in _csv(entity_zip):
        if (row["Entity.RegistrationAuthority.RegistrationAuthorityID"] != "RA000585"
                or row["Registration.RegistrationStatus"] in ("DUPLICATE", "ANNULLED")
                or row["Entity.EntityCategory"] == "SOLE_PROPRIETOR"):
            continue
        n = _number(row["Entity.RegistrationAuthority.RegistrationAuthorityEntityID"])
        if n:
            seen[n] += 1
            by_number[n] = _record(row)
    numbers = {"test": [], "train": []}
    for n in sorted(by_number):
        if seen[n] == 1:
            numbers[_half(n)].append(n)
    sample = {h: set(rng.sample(numbers[h], min(sizes[h], len(numbers[h])))) for h in numbers}
    gleif = {n: by_number[n] for h in sample for n in sample[h]}
    del by_number

    # 2. One pass over the register: true records, and reservoir picks per (half, key) for each kind of hard negative.
    words = {n: sorted(_words(gleif[n].get("name"))) for n in gleif}
    vocab = {w for ws in words.values() for w in ws}
    postcodes = {_postcode(r.get("postcode")) for r in gleif.values()} - {""}
    names = {_NORM.sub("", (r.get("name") or "").lower()) for r in gleif.values()} - {""}
    truth, df, count, pick = {}, Counter(), Counter(), {}
    wanted = set(gleif)

    def offer(key, number):
        count[key] += 1
        if rng.random() < 1 / count[key]:
            pick[key] = number

    for row in _ch_rows(ch_zip):
        n = _number(row["CompanyNumber"])
        if n in wanted:
            truth[n] = _ch_record(row)
            continue
        h = _half(n)
        for w in _words(row["CompanyName"]) & vocab:
            df[w] += 1
            offer((h, "word", w), n)
        pc = _postcode(row["RegAddress.PostCode"])
        if pc in postcodes:
            offer((h, "postcode", pc), n)
        for i in range(1, 11):
            prev = _NORM.sub("", row.get(f"PreviousName_{i}.CompanyName", "").lower())
            if prev and prev in names:
                offer((h, "previous", prev), n)
    # 3. Negatives per GLEIF record, then one more pass to fetch their register rows.
    negatives = {h: set() for h in sample}
    for h in sample:
        for n in sorted(sample[h]):
            r = gleif[n]
            keys = [(h, "word", w) for w in sorted(words[n], key=lambda w: (df[w], w))[:2]]
            keys += [(h, "postcode", _postcode(r.get("postcode"))), (h, "previous", _NORM.sub("", (r.get("name") or "").lower()))]
            negatives[h] |= {pick[k] for k in keys if k in pick and pick[k] != n}
    want_neg = set().union(*negatives.values()) - set(truth)
    neg_records = {}
    for row in _ch_rows(ch_zip):
        n = _number(row["CompanyNumber"])
        if n in want_neg:
            neg_records[n] = _ch_record(row)

    stats = {}
    for h, out in out_paths.items():
        g_numbers = sorted(sample[h])
        c_numbers = sorted({n for n in g_numbers if n in truth} | (negatives[h] & set(neg_records)))
        rng.shuffle(g_numbers)
        rng.shuffle(c_numbers)
        gid = {n: f"G-{i}" for i, n in enumerate(g_numbers)}
        cid = {n: f"C-{i}" for i, n in enumerate(c_numbers)}
        ch = {**truth, **neg_records}
        case = {
            "gleif": [{"id": gid[n], **{k: v for k, v in gleif[n].items() if not k.startswith("_") and k != "registry_id"}}
                      for n in g_numbers],
            "companies_house": [{"id": cid[n], **ch[n]} for n in c_numbers],
            "pairs": [[gid[n], cid[n]] for n in g_numbers if n in truth],
            "numbers": g_numbers,   # not shown to models
            "stats": {"gleif": len(g_numbers), "companies_house": len(c_numbers),
                      "matched": sum(n in truth for n in g_numbers)},
        }
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(case, f, ensure_ascii=False)
        stats[h] = case["stats"]
    return stats


def extract_renames(ch_zip, out_path, per_half=20000, seed=0):
    """Real renames from the register: (old name, new name, date, registered address) per company, at most one per
    company, split into halves by company number. Skips changes of legal suffix or punctuation only."""
    suffix = re.compile(r"\b(limited|ltd|plc|llp|company|co)\b")
    pools = {"test": [], "train": []}
    for row in _ch_rows(ch_zip):
        old = row.get("PreviousName_1.CompanyName", "").strip()
        new = row["CompanyName"].strip()
        if not old or suffix.sub("", _NORM.sub(" ", old.lower())).split() == suffix.sub("", _NORM.sub(" ", new.lower())).split():
            continue
        address = ", ".join(v.strip() for v in (row["RegAddress.AddressLine1"], row["RegAddress.PostTown"],
                                                  row["RegAddress.PostCode"]) if v.strip())
        pools[_half(_number(row["CompanyNumber"]))].append(
            {"old": old, "new": new, "changed": _date(row["PreviousName_1.CONDATE"]), "address": address})
    rng = random.Random(f"renames:{seed}")
    out = {h: rng.sample(v, min(per_half, len(v))) for h, v in pools.items()}
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return {h: len(v) for h, v in pools.items()}
