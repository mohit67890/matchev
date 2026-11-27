"""Public entity-resolution datasets, converted to Matchev requests with ground truth. Held-out evaluation only.

Every source here is `training_admitted: False`: its records were scraped by the dataset authors from shops and libraries,
so Matchev never trains on them. They test zero-shot matching on data the generator didn't make. Whole datasets are held
out, so the train/test entity leaks in DeepMatcher's splits don't apply.

Licences: GLEIF data is CC0 1.0. Leipzig sets carry CC-BY-4.0 from their provider. DeepMatcher and WDC state no licence:
they are downloaded from the source, pinned, never stored in git and never redistributed.

Training (owner's decision, 2026-11-25: any data may be trained on). A dataset is either trained on or tested on, never both.
Admitted: the GLEIF train half (record-disjoint from the test half) and the WDC 2017 training sets (official protocol: test
products also appear in training, so WDC 2017 test scores are in-distribution). Never trained on, so they measure matching
on unseen datasets: Leipzig, DeepMatcher, WDC Products 2022.

Record ids are replaced with opaque, shuffled letter ids (`L-r`, `R-pm`): some source ids give the answer away (Company pairs
`Q7956130_wiki` with `Q7956130_official`) or carry facts like author and year.

    python -m matchev.public download leipzig-abt-buy
"""
from __future__ import annotations

import csv
import hashlib
import io
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

_LEIPZIG = {
    "licence": "CC-BY-4.0, as stated by the Leipzig database group (Prof. Erhard Rahm), January 2019",
    "attribution": "Köpcke, Thor, Rahm: Evaluation of entity resolution approaches on real-world match problems. "
                   "PVLDB 3(1), 2010. https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution",
    "training_admitted": False, "format": "leipzig",
    "truth_note": "complete mapping between the two tables",
}

_DEEPMATCHER = {
    "licence": "none stated by the authors; evaluation only, downloaded from the authors' server, not redistributed",
    "attribution": "Mudgal et al.: Deep Learning for Entity Matching: A Design Space Exploration. SIGMOD 2018. "
                   "https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md",
    "training_admitted": False, "format": "deepmatcher",
    "truth_note": "labelled pairs only: positives from train+valid+test; unlabelled pairs are assumed non-matches",
}
_DM = "http://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/"
_DIRTY = " Values may sit in the wrong field."


def _dm(path, sha256, left, right, domain, instructions):
    return {**_DEEPMATCHER, "url": _DM + path, "sha256": sha256, "left": (left, "tableA.csv"),
            "right": (right, "tableB.csv"), "domain": domain, "instructions": instructions}


_GLEIF = "https://goldencopy.gleif.org/storage/golden-copy-files/2026/11/25/"
_WDC = "https://huggingface.co/datasets/wdc/products-2017/resolve/bee4f71ca1bcfc51eb8fc41d65720fb6f487df9d/"


def _wdc_train(category, sha_train, sha_valid):
    files = [(f"wdc/{category}-{split}_xlarge.json.gz", _WDC + f"{category}/{split}_xlarge.json.gz", sha)
             for split, sha in (("train", sha_train), ("valid", sha_valid))]
    return {**_wdc(category, sha_train), "training_admitted": True, "url": files[0][1], "files": files,
            "truth_note": "weak labels from shared product identifiers (train and valid xlarge); test pairs excluded"}


def _wdc(category, sha256):
    return {
        "licence": "none stated (Hugging Face card: unknown); downloaded from the source, never redistributed; the train "
                   "and valid splits are trained on (owner's decision 2026-11-25, risk accepted), the test splits never",
        "attribution": "Primpeli, Peeters, Bizer: The WDC training dataset and gold standard for large-scale product "
                       "matching. WWW 2019 Companion. LSPC v2 (2017), https://huggingface.co/datasets/wdc/products-2017",
        "training_admitted": False, "format": "wdc", "domain": f"product offers ({category})",
        "url": _WDC + f"{category}/test.json.gz", "sha256": sha256,
        "files": [(f"wdc/{category}-test.json.gz", _WDC + f"{category}/test.json.gz", sha256)],
        "left": ("offers_a", None), "right": ("offers_b", None),
        "instructions": f"Match each {category} offer in `offers_a` to the offers in `offers_b` for the same product. "
                        "Offers come from different web shops; values are raw web markup.",
        "truth_note": "the hand-checked test pairs only; unlabelled pairs are assumed non-matches",
    }

REGISTRY = {
    "wdc-products-2022-multi": {
        "licence": "none stated; unofficial third-party mirror (willcb/wdc-products-multi) of the WDC Products 2022 "
                   "multi-class splits, whose official site was unreachable; evaluation only, not redistributed",
        "attribution": "Peeters, Der, Bizer: WDC Products: A Multi-Dimensional Entity Matching Benchmark. EDBT 2024. "
                       "Mirror: https://huggingface.co/datasets/willcb/wdc-products-multi",
        "training_admitted": False, "format": "wdc-multi", "domain": "product offers",
        "url": "https://huggingface.co/datasets/willcb/wdc-products-multi/resolve/"
               "6ee115460d90865999c9841916331194b490d42a/data/train-00000-of-00001.parquet",
        "sha256": "808e04138c4452c6bfb7f68fb2075bd3f767a81eb666b97cdb380eab15ffb4a8",
        "files": [("wdc/products-2022-multi.parquet",
                   "https://huggingface.co/datasets/willcb/wdc-products-multi/resolve/"
                   "6ee115460d90865999c9841916331194b490d42a/data/train-00000-of-00001.parquet",
                   "808e04138c4452c6bfb7f68fb2075bd3f767a81eb666b97cdb380eab15ffb4a8")],
        "truth_note": "complete product clusters, but train, validation and test splits are merged in the mirror, so "
                      "scores do not compare with published per-split results",
    },
    "wdc-computers-train": _wdc_train("computers", "d19055be29b211d7c7efd08413e1180c91fa4f7180c4d01572af9479ac31609a",
                                      "ce4789d79d228fd3cbe6c4a8de4027119c7c7c9332ceb73d014cd6b79c61ed96"),
    "wdc-cameras-train": _wdc_train("cameras", "c23f4bea284e030bcc6bf67b143a0252b9a88baa1868ae4b91647d1f51684072",
                                    "b9c0527d4275b87e8ca2d13d93059407dfb78117b5941d0c9b349394dde33dfd"),
    "wdc-watches-train": _wdc_train("watches", "265a1a8729a69ffcb20564ffe50bae14eb86dcce8f96ad36d1fb74ab084275a5",
                                    "8c8dc012317e2b1df8ad01e4b3adecbc07ab4387e0b2259b9d55c86c7cb089df"),
    "wdc-shoes-train": _wdc_train("shoes", "1718653a3b4a8dcd47b5c1f55d7fae4e3fcf3c04af13e4446cf49a4b48f7f504",
                                  "461e37861da72d786ce11da3b78033fe0785969bf41df0b49ef27d6e7e5f0f27"),
    "wdc-computers": _wdc("computers", "daeee50fc827d32838365da9963239917f621e367f8944ec9c90196ee529c46b"),
    "wdc-cameras": _wdc("cameras", "bce167650dbf6c993e848baa9e2759ec91f4e0147c7032cec938eb0f6c777f2c"),
    "wdc-watches": _wdc("watches", "d632c71bf50f7d127068e496acd8755247157b016a098d6b79a8c787c5b13ca4"),
    "wdc-shoes": _wdc("shoes", "cb5fb369bea226e8abc6d0fefcbbb74f4d4fb262774c6a9ecc3686d42c640683"),
    "gleif-duplicates": {
        "licence": "CC0 1.0, GLEIF LEI Data Terms of Use (https://www.gleif.org/en/meta/lei-data-terms-of-use)",
        "attribution": "GLEIF Golden Copy, 2026-11-25 publication (Level 1 LEI-CDF 3.1 and Level 2 RR-CDF)",
        "training_admitted": False, "format": "gleif", "domain": "legal entities",
        "url": _GLEIF + "1305242/20261125-0000-gleif-goldencopy-lei2-golden-copy.csv.zip",
        "sha256": "2dbd9afef40b6ac6b3f32aaf4af0f19d7d674f26d017716cb2d4a423835cc59a",
        "files": [("gleif/20261125-0000-gleif-goldencopy-lei2-golden-copy.csv.zip",
                   _GLEIF + "1305242/20261125-0000-gleif-goldencopy-lei2-golden-copy.csv.zip",
                   "2dbd9afef40b6ac6b3f32aaf4af0f19d7d674f26d017716cb2d4a423835cc59a"),
                  ("gleif/20261125-0000-gleif-goldencopy-rr-golden-copy.csv.zip",
                   _GLEIF + "1305287/20261125-0000-gleif-goldencopy-rr-golden-copy.csv.zip",
                   "8c6306e3a5591b4685bcfefd4fc64417514e466b589d939a0ccc334ff79bd435")],
        "truth_note": "GLEIF's own DUPLICATE flags (test half by hash of the surviving LEI); unflagged duplicates "
                      "among the hard negatives count as non-matches",
    },
    "leipzig-abt-buy": {
        **_LEIPZIG, "domain": "products",
        "url": "https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip",
        "sha256": "b9ff2937d97371b7a00b0a97033213bfbdee24e8f1a0718a41ea8364472a8ff8",
        "left": ("abt", "Abt.csv"), "right": ("buy", "Buy.csv"), "mapping": "abt_buy_perfectMapping.csv",
        "instructions": "Match each product listed by the shop in `abt` to the listings in `buy` for the same product.",
    },
    "leipzig-amazon-google": {
        **_LEIPZIG, "domain": "software products",
        "url": "https://dbs.uni-leipzig.de/files/datasets/Amazon-GoogleProducts.zip",
        "sha256": "fcd72e223d51ce5b0d6b1d68034a438ba95cf2940431e209a57910b067cc4811",
        "left": ("amazon", "Amazon.csv"), "right": ("google", "GoogleProducts.csv"),
        "mapping": "Amzon_GoogleProducts_perfectMapping.csv",
        "instructions": "Match each product in `amazon` to the listings in `google` for the same product and edition.",
    },
    "leipzig-dblp-acm": {
        **_LEIPZIG, "domain": "bibliographic",
        "url": "https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip",
        "sha256": "e37e7ed8e06722499e6d9e94583fdec279207b13ce6270a37595b6a5d594bc40",
        "left": ("dblp", "DBLP2.csv"), "right": ("acm", "ACM.csv"), "mapping": "DBLP-ACM_perfectMapping.csv",
        "instructions": "Match each paper in `dblp` to the records in `acm` for the same publication.",
    },
    "leipzig-dblp-scholar": {
        **_LEIPZIG, "domain": "bibliographic",
        "url": "https://dbs.uni-leipzig.de/files/datasets/DBLP-Scholar.zip",
        "sha256": "80b9ddbe89d6b78ab583f801e86a8c451e94dbf1a57ba88dfbd180245cff138b",
        "left": ("dblp", "DBLP1.csv"), "right": ("scholar", "Scholar.csv"), "mapping": "DBLP-Scholar_perfectMapping.csv",
        "instructions": "Match each paper in `dblp` to the records in `scholar` for the same publication.",
    },
    "deepmatcher-walmart-amazon": _dm(
        "Structured/Walmart-Amazon/walmart_amazon_exp_data.zip",
        "d6604b0562c2ef3afec8186d7b43e8bdd82d68325bb98b75bbd01f468d4aa57e", "walmart", "amazon", "products",
        "Match each product in `walmart` to the listings in `amazon` for the same product."),
    "deepmatcher-itunes-amazon": _dm(
        "Structured/iTunes-Amazon/itunes_amazon_exp_data.zip",
        "0fe437aa85a3bf97f494844f8f2ffab5f8e42a10492b8678ba1be45ea7c04af8", "itunes", "amazon", "music",
        "Match each song in `itunes` to the records in `amazon` for the same song release."),
    "deepmatcher-beer": _dm(
        "Structured/Beer/beer_exp_data.zip",
        "13bf56f9ef8c55b6ec4a3dedb0f621b0ac6e0ae353b2a39109081c66129b8da4", "beer_advocate", "rate_beer", "beers",
        "Match each beer in `beer_advocate` to the records in `rate_beer` for the same beer."),
    "deepmatcher-fodors-zagat": _dm(
        "Structured/Fodors-Zagats/fodors_zagat_exp_data.zip",
        "36b02498f4333d9fd7728d414d246df94c3976ed2f858794088f928a47a2e991", "fodors", "zagat", "restaurants",
        "Match each restaurant in `fodors` to the records in `zagat` for the same restaurant."),
    "deepmatcher-company": _dm(
        "Textual/Company/company_exp_data.zip",
        "c94703162be528e2341458b4d194042a705148bb62c5e8eba34425c4a4dd72c1", "wikipedia", "websites", "companies",
        "Match each company described in `wikipedia` to the text of its own official website in `websites`."),
    "deepmatcher-dirty-walmart-amazon": _dm(
        "Dirty/Walmart-Amazon/dirty_walmart_amazon_exp_data.zip",
        "a5b79f3bb7d1593e79070792f2bb003b656f7bd670477023bb9eae8e901a6eb5", "walmart", "amazon", "products",
        "Match each product in `walmart` to the listings in `amazon` for the same product." + _DIRTY),
    "deepmatcher-dirty-itunes-amazon": _dm(
        "Dirty/iTunes-Amazon/dirty_itunes_amazon_exp_data.zip",
        "b62294f9a3c51d3779f749783f127d63992c0110381f5ec525b353c7242529b5", "itunes", "amazon", "music",
        "Match each song in `itunes` to the records in `amazon` for the same song release." + _DIRTY),
    "deepmatcher-dirty-dblp-acm": _dm(
        "Dirty/DBLP-ACM/dirty_dblp_acm_exp_data.zip",
        "835c2dc4b38397b46a536de72a7d8ed9c499d9134dda7ee863d48a547de6dc2e", "dblp", "acm", "bibliographic",
        "Match each paper in `dblp` to the records in `acm` for the same publication." + _DIRTY),
    "deepmatcher-dirty-dblp-scholar": _dm(
        "Dirty/DBLP-GoogleScholar/dirty_dblp_scholar_exp_data.zip",
        "9037a5aa00e031e4fe8389fea906a1e4718faa006d7c2c674ae23c36b125aeee", "dblp", "scholar", "bibliographic",
        "Match each paper in `dblp` to the records in `scholar` for the same publication." + _DIRTY),
}


_CH_FILE = ("companies-house/BasicCompanyDataAsOneFile-2026-11-01.zip",
            "https://download.companieshouse.gov.uk/BasicCompanyDataAsOneFile-2026-11-01.zip",
            "c64fb0b5538d9b7a1e1ae4d8388f9c414b550270645f7f71837708c718ed78cb")
for _name, _admitted, _note in (("gleif-companies-house", False, "test half"),
                                ("gleif-companies-house-train", True, "train half; shares no record with the test half")):
    REGISTRY[_name] = {
        "licence": "GLEIF: CC0 1.0. Companies House Free Company Data Product: no formal licence; Companies House states "
                   "use is unrestricted (not under the OGL); owner approved use, including training",
        "attribution": "GLEIF Golden Copy 2026-11-25; Companies House Free Company Data Product, snapshot 2026-11-01",
        "training_admitted": _admitted, "format": "chlink", "domain": "UK companies across two registries",
        "url": _CH_FILE[1], "sha256": _CH_FILE[2],
        "files": [REGISTRY["gleif-duplicates"]["files"][0], _CH_FILE],
        "truth_note": f"company numbers GLEIF records carry for Companies House (RA000585), withheld from both sides; "
                      f"{_note}",
    }
CHLINK_SIZES = {"test": 3000, "train": 20000}   # GLEIF records per half

_USA = "https://files.usaspending.gov/award_data_archive/"
_USA_FILES = [(f"usaspending/FY2024_{code}_Contracts_Full_20261106.zip", _USA + f"FY2024_{code}_Contracts_Full_20261106.zip", sha)
              for code, sha in (("014", "5754ac323f97b4ebc9eeb52d378f0290d34410f6a15f4fbfc7861dab058e1c23"),
                                ("049", "35be38e60ca49592ff0252b27b17464d9b5981f2efe172a587399e75392ebcdf"),
                                ("068", "5b27fd3ca74420947cda582008d2cb91595381ffed1b4f27e2d98e5d998b1725"),
                                ("086", "f5abb8a2a23e8b8e3d13505ca4ddf9acc56cb8ea0b55f9d447dae992551f9599"),
                                ("091", "8ace61bac23dd73c1d2c0539ff294bbc1a61cda8143f329796805f7d5c12e07d"))]
for _name, _admitted, _note in (("usaspending-contracts", False, "test half"),
                                ("usaspending-contracts-train", True, "train half; shares no contract with the test half")):
    REGISTRY[_name] = {
        "licence": "US government work, public domain (17 U.S.C. 105); USAspending API repository is CC0",
        "attribution": "USAspending.gov award data archive, FY2024 contracts, 2026-11-06 (Interior, NSF, EPA, HUD, "
                       "Education)",
        "training_admitted": _admitted, "format": "usaspending", "domain": "federal contract actions to contracts",
        "url": _USA_FILES[0][1], "sha256": _USA_FILES[0][2], "files": _USA_FILES,
        "truth_note": f"each action's own contract key, withheld; {_note}",
    }

REGISTRY["gleif-duplicates-train"] = {
    **REGISTRY["gleif-duplicates"], "training_admitted": True,
    "truth_note": "GLEIF's own DUPLICATE flags, train half; shares no record with gleif-duplicates"}


def _zip_path(name):
    src = REGISTRY[name]
    return RAW / "public" / (src["files"][-1][0] if "files" in src else f"{name}.zip")


def _fetch(path, url, sha256):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != sha256:
        path.unlink()
        raise RuntimeError(f"{path.name}: sha256 {h.hexdigest()} does not match the pinned {sha256}; file removed")
    return path


def download(name):
    src = REGISTRY[name]
    if "files" in src:
        return [_fetch(RAW / "public" / rel, url, sha) for rel, url, sha in src["files"]]
    return _fetch(_zip_path(name), src["url"], src["sha256"])


def _load_gleif(name, src):
    import gzip
    import json

    from . import gleif
    built = RAW / "public" / f"{name}.json.gz"
    if not built.exists():
        if name.endswith("-train"):
            test_built = RAW / "public" / "gleif-duplicates.json.gz"
            _load_gleif("gleif-duplicates", REGISTRY["gleif-duplicates"])   # builds the test half first if needed
            with gzip.open(test_built, "rt", encoding="utf-8") as f:
                exclude = frozenset(json.load(f)["leis"])
            gleif.build(*download(name), built, half="train", exclude=exclude)
        else:
            gleif.build(*download(name), built)
    with gzip.open(built, "rt", encoding="utf-8") as f:
        case = json.load(f)
    spec = {"from": "entities", "to": "entities", "instructions": gleif.INSTRUCTIONS}
    groups = [{"ids": g, "p": 1.0, "adjustments": [], "alternatives": [], "family": name} for g in case["groups"]]
    singles = [{"side": "ids", "id": i, "family": f"{name}-negative"} for i in case["singles"]]
    return {"id": name, "kind": "public", "split": "heldout", "generator": None, "families": [name],
            "source": {k: src[k] for k in ("url", "sha256", "licence", "attribution", "training_admitted", "truth_note")},
            "request": {"model": "matchev-latest", "sets": {"entities": case["entities"]}, "matches": {"dedupe": spec}},
            "truth": {"dedupe": {"type": "dedupe", "groups": groups, "singles": singles}}, "test_pairs": None}


def _rows(zf, filename):
    member = next(n for n in zf.namelist() if n.endswith(filename))
    raw = zf.read(member)
    try:
        text = raw.decode("utf-8-sig")  # -sig: Scholar.csv starts with a byte-order mark
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return list(csv.DictReader(io.StringIO(text)))


def renames(half):
    """Real company renames from Companies House for the generator: `train` for the train split, `test` otherwise."""
    import gzip
    import json

    from . import chlink
    path = RAW / "public" / "companies-house-renames.json.gz"
    if not path.exists():
        chlink.extract_renames(_fetch(RAW / "public" / _CH_FILE[0], _CH_FILE[1], _CH_FILE[2]), path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)[half]


def _load_usaspending(name, src):
    import gzip
    import json

    from . import usaspending
    paths = {"test": RAW / "public" / "usaspending-contracts.json.gz",
             "train": RAW / "public" / "usaspending-contracts-train.json.gz"}
    if not all(p.exists() for p in paths.values()):
        usaspending.build(download(name), paths)
    with gzip.open(paths["train" if name.endswith("-train") else "test"], "rt", encoding="utf-8") as f:
        case = json.load(f)
    groups = [{"from": g["from"], "to": [g["to"]], "p": 1.0, "adjustments": [], "open": {}, "residual": 0,
               "alternatives": [], "family": g["family"]} for g in case["groups"]]
    grouped = {a for g in case["groups"] for a in g["from"]}
    singles = [{"side": "from", "id": a["id"], "family": "no_contract"} for a in case["obligations"] if a["id"] not in grouped]
    spec = {"from": "obligations", "to": "contracts", "cardinality": "N:1", "instructions": usaspending.INSTRUCTIONS,
            "balance": {"from": "amount", "to": "obligated_fy2024"}, "tolerance": 0}
    return {"id": name, "kind": "public", "split": "heldout", "generator": None, "families": sorted({g["family"] for g in groups}),
            "source": {k: src[k] for k in ("url", "sha256", "licence", "attribution", "training_admitted", "truth_note")},
            "request": {"model": "matchev-latest", "schema": usaspending.SCHEMA,
                        "sets": {"obligations": case["obligations"], "contracts": case["contracts"]},
                        "matches": {"match": spec}},
            "truth": {"match": {"type": "match", "groups": groups,
                                "unmatched": {"from": [{"id": s["id"], "reason": "no_match"} for s in singles], "to": []},
                                "singles": singles}},
            "test_pairs": None}


_NORM_NAME = re.compile(r"[^0-9a-z]+")


def _load_chlink(name, src):
    import gzip
    import json

    from . import chlink
    paths = {"test": RAW / "public" / "gleif-companies-house.json.gz",
             "train": RAW / "public" / "gleif-companies-house-train.json.gz"}
    if not all(p.exists() for p in paths.values()):
        chlink.build(*download(name), paths, CHLINK_SIZES)
    with gzip.open(paths["train" if name.endswith("-train") else "test"], "rt", encoding="utf-8") as f:
        case = json.load(f)
    gl = {r["id"]: r for r in case["gleif"]}
    reg = {r["id"]: r for r in case["companies_house"]}

    def family(g, c):
        norm = lambda x: _NORM_NAME.sub("", (x or "").lower())
        if norm(gl[g].get("name")) == norm(reg[c].get("name")):
            return "same_name"
        previous = {norm(p.rsplit(" (until ", 1)[0]) for p in reg[c].get("previous_names", [])}
        return "renamed" if norm(gl[g].get("name")) in previous else "name_differs"
    groups = [{"from": [g], "to": [c], "p": 1.0, "adjustments": [], "alternatives": [], "family": family(g, c)}
              for g, c in case["pairs"]]
    matched_g, matched_c = {g for g, _ in case["pairs"]}, {c for _, c in case["pairs"]}
    singles = ([{"side": "from", "id": r["id"], "family": "not_on_register"} for r in case["gleif"]
                if r["id"] not in matched_g]
               + [{"side": "to", "id": r["id"], "family": "register_negative"} for r in case["companies_house"]
                  if r["id"] not in matched_c])
    unmatched = {side: [{"id": s["id"], "reason": "no_match"} for s in singles if s["side"] == side]
                 for side in ("from", "to")}
    spec = {"from": "gleif", "to": "companies_house", "cardinality": "1:1", "instructions": chlink.INSTRUCTIONS}
    return {"id": name, "kind": "public", "split": "heldout", "generator": None,
            "families": ["same_name", "renamed", "name_differs"],
            "source": {k: src[k] for k in ("url", "sha256", "licence", "attribution", "training_admitted", "truth_note")},
            "request": {"model": "matchev-latest",
                        "sets": {"gleif": case["gleif"], "companies_house": case["companies_house"]},
                        "matches": {"match": spec}},
            "truth": {"match": {"type": "match", "groups": groups, "unmatched": unmatched, "singles": singles}},
            "test_pairs": None}


def _load_wdc_multi(name, src):
    """One dedupe over all offers; groups are the product clusters. `cluster_id` and source ids are withheld."""
    import pyarrow.parquet as pq
    rows = pq.read_table(download(name)[0]).to_pylist()
    random.Random(name).shuffle(rows)
    offers, clusters = [], {}
    for i, r in enumerate(rows):
        oid = f"O-{i}"
        clusters.setdefault(r["cluster_id"], []).append(oid)
        offers.append(_clean({"id": oid, **{k: r[k] for k in ("title", "brand", "description", "price", "priceCurrency")
                                           if r.get(k) is not None}}))
    groups = [{"ids": ids, "p": 1.0, "adjustments": [], "alternatives": [], "family": name}
              for ids in clusters.values() if len(ids) > 1]
    singles = [{"side": "ids", "id": ids[0], "family": f"{name}-single"} for ids in clusters.values() if len(ids) == 1]
    spec = {"from": "offers", "to": "offers",
            "instructions": "Group the offers in `offers` that are for the same product. Offers come from different web "
                            "shops; values are raw web markup and can sit in the wrong field."}
    return {"id": name, "kind": "public", "split": "heldout", "generator": None, "families": [name],
            "source": {k: src[k] for k in ("url", "sha256", "licence", "attribution", "training_admitted", "truth_note")},
            "request": {"model": "matchev-latest", "sets": {"offers": offers}, "matches": {"dedupe": spec}},
            "truth": {"dedupe": {"type": "dedupe", "groups": groups, "singles": singles}}, "test_pairs": None}


_WDC_FIELDS = ("title", "brand", "description", "price", "specTableContent", "category")


def _wdc_rows(paths):
    """Offers on each side of the labelled pairs. `cluster_id` is dropped: it is the answer."""
    import gzip
    import json
    left, right, test = {}, {}, []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                for side, table in (("left", left), ("right", right)):
                    rid = str(r[f"id_{side}"])
                    table[rid] = _clean({"id": rid, **{k: r[f"{k}_{side}"] for k in _WDC_FIELDS
                                                       if r.get(f"{k}_{side}") is not None}})
                test.append((str(r["id_left"]), str(r["id_right"]), r["label"] == 1))
    return list(left.values()), list(right.values()), {"test": test}


def _clean(row):
    return {k: v.strip() for k, v in row.items() if k and v is not None and v.strip() != ""}


_OPAQUE = re.compile(r"^([A-Z])-(\d+)$")


def _letters(i):
    out = ""
    while True:
        i, r = divmod(i, 26)
        out = "abcdefghijklmnopqrstuvwxyz"[r] + out
        if not i:
            return out


def _letter_ids(case):
    """Opaque ids as letters (`R-1995` -> `R-cxt`): blocking links a record to every id whose digits its text mentions
    (a payment naming an invoice), so digit ids matched years and numbers in public records and put unrelated records
    first in shortlists. Only `id` fields, truth and test pairs are rewritten; record text is untouched."""
    ids = {r["id"]: f"{m.group(1)}-{_letters(int(m.group(2)))}" for rs in case["request"]["sets"].values() for r in rs
           if isinstance(r["id"], str) and (m := _OPAQUE.match(r["id"]))}
    swap = lambda x: [swap(v) for v in x] if isinstance(x, list) else {k: swap(v) for k, v in x.items()} \
        if isinstance(x, dict) else ids.get(x, x) if isinstance(x, str) else x
    case["request"]["sets"] = {k: [{**r, "id": ids.get(r["id"], r["id"])} for r in rs]
                               for k, rs in case["request"]["sets"].items()}
    case["truth"] = swap(case["truth"])
    if case.get("test_pairs"):
        case["test_pairs"] = [(ids.get(a, a), ids.get(b, b), y) for a, b, y in case["test_pairs"]]
    return case


def load(name, for_training=False):
    """One case: {"id", "request", "truth", ...}, shaped like generate.generate() output, with letter ids."""
    src = REGISTRY[name]
    if for_training and not src["training_admitted"]:
        raise PermissionError(f"{name} is held-out evaluation data and never admitted to training")
    return _letter_ids(_load(name, src))


def _load(name, src):
    if src["format"] == "gleif":
        return _load_gleif(name, src)
    if src["format"] == "wdc-multi":
        return _load_wdc_multi(name, src)
    if src["format"] == "chlink":
        return _load_chlink(name, src)
    if src["format"] == "usaspending":
        return _load_usaspending(name, src)
    test_pairs = None
    if src["format"] == "wdc":
        left, right, labelled = _wdc_rows(download(name))
        pairs = [(a, b) for a, b, y in labelled["test"] if y]
        (lname, _), (rname, _) = src["left"], src["right"]
    else:
        with zipfile.ZipFile(download(name)) as zf:
            (lname, lfile), (rname, rfile) = src["left"], src["right"]
            left = [_clean(r) for r in _rows(zf, lfile)]
            right = [_clean(r) for r in _rows(zf, rfile)]
            if src["format"] == "leipzig":
                pairs = [tuple(v.strip() for v in r.values()) for r in _rows(zf, src["mapping"])]
            else:
                labelled = {split: [(r["ltable_id"], r["rtable_id"], r["label"] == "1") for r in _rows(zf, f"{split}.csv")]
                            for split in ("train", "valid", "test")}
                pairs = [(a, b) for split in labelled.values() for a, b, y in split if y]
    rng = random.Random(name)
    rng.shuffle(left)
    rng.shuffle(right)
    lmap = {r["id"]: f"L-{i}" for i, r in enumerate(left)}
    rmap = {r["id"]: f"R-{i}" for i, r in enumerate(right)}
    left = [{**r, "id": lmap[r["id"]]} for r in left]
    right = [{**r, "id": rmap[r["id"]]} for r in right]
    pairs = [(lmap[a], rmap[b]) for a, b in pairs if a in lmap and b in rmap]
    if src["format"] in ("deepmatcher", "wdc"):
        test_pairs = [(lmap[a], rmap[b], y) for a, b, y in labelled["test"] if a in lmap and b in rmap]

    # Groups are connected components of the true pairs, so a record matching two others forms one N:M group.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(("from", a))] = find(("to", b))
    components = {}
    for a, b in pairs:
        for key in (("from", a), ("to", b)):
            components.setdefault(find(key), set()).add(key)
    groups = []
    for members in components.values():
        groups.append({"from": sorted(i for s, i in members if s == "from"),
                       "to": sorted(i for s, i in members if s == "to"),
                       "p": 1.0, "adjustments": [], "alternatives": [], "family": name})
    many_f = any(len(g["from"]) > 1 for g in groups)
    many_t = any(len(g["to"]) > 1 for g in groups)
    cardinality = f"{'N' if many_f else '1'}:{'M' if many_f and many_t else 'N' if many_t else '1'}"
    grouped = {("from", i) for g in groups for i in g["from"]} | {("to", i) for g in groups for i in g["to"]}
    singles = [{"side": side, "id": r["id"], "family": f"{name}-unmatched"}
               for side, records in (("from", left), ("to", right)) for r in records if (side, r["id"]) not in grouped]
    unmatched = {side: [{"id": s["id"], "reason": "no_match"} for s in singles if s["side"] == side]
                 for side in ("from", "to")}
    request = {"model": "matchev-latest", "sets": {lname: left, rname: right},
               "matches": {"match": {"from": lname, "to": rname, "cardinality": cardinality,
                                     "instructions": src["instructions"]}}}
    truth = {"match": {"type": "match", "groups": groups, "unmatched": unmatched, "singles": singles}}
    return {"id": name, "kind": "public", "split": "heldout", "generator": None, "families": [name],
            "source": {k: src[k] for k in ("url", "sha256", "licence", "attribution", "training_admitted", "truth_note")},
            "request": request, "truth": truth, "test_pairs": test_pairs}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "download":
        print(download(sys.argv[2]))
    else:
        sys.exit("usage: python -m matchev.public download <name>")
