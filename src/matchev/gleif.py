"""GLEIF duplicate registrations as a real dedupe benchmark (CC0 1.0, GLEIF Golden Copy).

When one legal entity ends up with two LEIs, GLEIF marks the extra one DUPLICATE and points it at the surviving LEI. Those
pairs are the ground truth: real records, typed by different registration agents, with names, addresses and registry
numbers written differently (renamed funds, S.R.L. to S.P.A., transliterations, `559062-2725` vs `5590622725`).

Each cluster brings real hard negatives: entities under the same direct parent, sub-funds of the same umbrella, branches of
the same head office, the parent itself, and same-country entities sharing the cluster's rarest name word.

What a model sees: names, other names, legal and headquarters addresses, registry number, jurisdiction, legal form code,
category and dates. Withheld, because they give the answer away: the LEI, registration status, successor, managing agent
and last-update date. Sole proprietors (natural persons) are left out. Clusters are split in half by a hash of the
surviving LEI: `test` is held out, `train` is for training and excludes every record the test half uses.

Known noise: GLEIF only flags duplicates it has found, so a hard negative can be an unflagged duplicate.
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
from collections import Counter, defaultdict

_WORD = re.compile(r"[0-9a-z]+")
_GENERIC = {"the", "of", "and", "de", "la", "le", "fund", "funds", "limited", "ltd", "llc", "inc", "plc", "gmbh", "ag",
            "sa", "srl", "spa", "bv", "nv", "ab", "as", "oy", "co", "company", "corporation", "corp", "trust", "sicav"}
_SIBLING = {"IS_DIRECTLY_CONSOLIDATED_BY", "IS_SUBFUND_OF", "IS_INTERNATIONAL_BRANCH_OF"}
_COLS = {
    "LEI": "lei", "Entity.LegalName": "name", "Entity.LegalAddress.FirstAddressLine": "address",
    "Entity.LegalAddress.City": "city", "Entity.LegalAddress.PostalCode": "postcode",
    "Entity.LegalAddress.Country": "country", "Entity.HeadquartersAddress.FirstAddressLine": "hq_address",
    "Entity.HeadquartersAddress.City": "hq_city", "Entity.HeadquartersAddress.Country": "hq_country",
    "Entity.RegistrationAuthority.RegistrationAuthorityEntityID": "registry_id",
    "Entity.LegalJurisdiction": "jurisdiction", "Entity.LegalForm.EntityLegalFormCode": "legal_form",
    "Entity.EntityCategory": "category", "Entity.EntityCreationDate": "created",
    "Registration.InitialRegistrationDate": "registered",
    "Registration.RegistrationStatus": "_status", "Entity.SuccessorEntity.1.SuccessorLEI": "_successor",
    **{f"Entity.OtherEntityNames.OtherEntityName.{i}": f"_other{i}" for i in range(1, 6)},
    **{f"Entity.TransliteratedOtherEntityNames.TransliteratedOtherEntityName.{i}": f"_translit{i}" for i in range(1, 6)},
}
INSTRUCTIONS = ("Group the records in `entities` that are the same legal entity. Each record is a registration in a "
                "global register of legal entities; one entity can be registered twice by different agents, with its "
                "name, address and registry number written differently. Sub-funds of one umbrella, branches, "
                "subsidiaries and parents are separate entities.")


def _csv(zip_path):
    csv.field_size_limit(10 ** 8)
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline=""))


def _record(row):
    r = {v: row[k].strip() for k, v in _COLS.items() if row.get(k, "").strip()}
    others = [r.pop(k) for k in list(r) if k.startswith(("_other", "_translit"))]
    if others:
        r["other_names"] = sorted(set(others) - {r.get("name")})
    for k in ("created", "registered"):
        if k in r:
            r[k] = r[k][:10]
    return r


def _words(name):
    return {w for w in _WORD.findall((name or "").lower()) if len(w) > 2 and w not in _GENERIC}


def _half(lei):
    return "test" if hashlib.sha256(lei.encode()).digest()[0] % 2 == 0 else "train"


def build(entity_zip, relationship_zip, out_path, seed=0, half="test", exclude=frozenset()):
    """Streams the entity file (3.5M rows) four times and the relationships once; writes one gzipped JSON case.
    `half` picks the clusters by a hash of the surviving LEI; `exclude` keeps every record of another build out."""
    # 1. Duplicate edges -> clusters (union-find, since a survivor can itself be a duplicate).
    parent, sole = {}, set()

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in _csv(entity_zip):
        if row["Registration.RegistrationStatus"] == "DUPLICATE" and row["Entity.SuccessorEntity.1.SuccessorLEI"]:
            parent[find(row["LEI"])] = find(row["Entity.SuccessorEntity.1.SuccessorLEI"])
        if row["Entity.EntityCategory"] == "SOLE_PROPRIETOR":
            sole.add(row["LEI"])
    tainted = set(parent) | set(exclude)   # duplicates, survivors and the other build: never used as a negative
    clusters = defaultdict(set)
    for x in tainted:
        clusters[find(x)].add(x)
    clusters = {r: m for r, m in clusters.items() if _half(r) == half and not m & sole and not m & set(exclude)}
    member_of = {x: r for r, m in clusters.items() for x in m}

    # 2. Relationships: parents of members and every child of those parents.
    parents_of, children = defaultdict(set), defaultdict(set)
    for row in _csv(relationship_zip):
        if row["Relationship.RelationshipType"] in _SIBLING and row["Relationship.RelationshipStatus"] == "ACTIVE":
            child, par = row["Relationship.StartNode.NodeID"], row["Relationship.EndNode.NodeID"]
            children[par].add(child)
            if child in member_of:
                parents_of[child].add(par)
    related = {p for ps in parents_of.values() for p in ps}
    related |= {c for p in list(related) for c in children[p]}

    # 3. Member records and related records (slim).
    records = {}
    for row in _csv(entity_zip):
        if row["LEI"] in member_of or row["LEI"] in related:
            records[row["LEI"]] = _record(row)
    words = {r: set().union(*(_words(records[x].get("name")) for x in m if x in records)) for r, m in clusters.items()}
    vocab = set().union(*words.values())

    # 4. Same-country records sharing a cluster word: document frequency and one reservoir pick per (word, country).
    want = {(w, records[x].get("country")) for r, m in clusters.items() for x in m if x in records for w in words[r]}
    df, seen, pick = Counter(), Counter(), {}
    rng = random.Random(f"gleif:{seed}")
    for row in _csv(entity_zip):
        lei = row["LEI"]
        if lei in tainted or lei in sole:
            continue
        for w in _words(row["Entity.LegalName"]) & vocab:
            df[w] += 1
            key = (w, row["Entity.LegalAddress.Country"])
            if key in want:
                seen[key] += 1
                if rng.random() < 1 / seen[key]:
                    pick[key] = lei

    negatives = set()
    for r in sorted(clusters):
        m = [x for x in clusters[r] if x in records]
        if len(m) < 2:
            continue
        pars = sorted({p for x in m for p in parents_of.get(x, ())} - tainted - sole)
        sibs = sorted({c for p in pars for c in children[p]} - tainted - sole)
        negatives |= {p for p in pars[:1] if p in records}
        sibs = [x for x in sibs if x in records]
        negatives |= set(rng.sample(sibs, min(2, len(sibs))))
        country = records[m[0]].get("country")
        for w in sorted(words[r], key=lambda w: (df[w], w))[:2]:
            if (w, country) in pick:
                negatives.add(pick[(w, country)])
    missing = negatives - set(records)
    if missing:   # 5. records picked by name that weren't loaded yet
        for row in _csv(entity_zip):
            if row["LEI"] in missing:
                records[row["LEI"]] = _record(row)

    groups = [sorted(x for x in clusters[r] if x in records) for r in sorted(clusters)]
    groups = [g for g in groups if len(g) >= 2]
    grouped = {x for g in groups for x in g}
    leis = sorted(grouped | negatives)
    rng.shuffle(leis)
    opaque = {lei: f"E-{i}" for i, lei in enumerate(leis)}
    entities = [{"id": opaque[lei], **{k: v for k, v in records[lei].items() if not k.startswith("_") and k != "lei"}}
                for lei in leis]
    case = {
        "entities": entities,
        "groups": [[opaque[x] for x in g] for g in groups],
        "singles": [opaque[x] for x in leis if x not in grouped],
        "stats": {"clusters": len(groups), "records": len(entities), "negatives": len(negatives)},
        "leis": leis,   # not shown to models: lets another build exclude these records
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(case, f, ensure_ascii=False)
    return case["stats"]
