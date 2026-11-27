"""Blocking: cheap candidate generation, so nothing scores every pair. Field-agnostic: works on any JSON records.

Channels, unioned per `from` record:
- ids it mentions: `to` records whose id digits appear in its text (a payment ref naming an invoice);
- TF-IDF cosine over the whole record (words + character trigrams, so rare tokens like model numbers count most);
- TF-IDF cosine over short fields only (titles, names), so a long description can't drown out a matching title;
- TF-IDF cosine over each table's most distinctive field (most unique values: a song or product title), so records that
  share everything else (tracks of one album) can't crowd out the right one;
- nearest amount, when the match has a `balance`;
- optionally (`embed=True`), cosine over a small open embedding model of the whole record, for records that share
  meaning more than words (a Wikipedia article and the company's own site) or whose values sit in the wrong fields.
Hard `rules` then drop candidates that break them.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import cache

import numpy as np
from scipy.sparse import csr_matrix

from .contract import amount, rule_holds

_WORD = re.compile(r"[0-9a-z]+")
_DIGITS = re.compile(r"\d{3,}")
SHORT_FIELD = 80     # a field whose values average under this many characters counts as short
_CHUNK = 512         # rows of the similarity matrix computed at once
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # MIT; ONNX via fastembed, CPU, about 200 short records a second


@cache
def _embedder():
    from fastembed import TextEmbedding   # optional dependency: pip install 'matchev[embed]'
    return TextEmbedding(EMBED_MODEL)


def _embed(docs):
    return np.array(list(_embedder().embed(docs, batch_size=64)))   # rows come back L2-normalised


def _leaves(value, skip_long=None, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            if k != "id":
                yield from _leaves(v, skip_long, f"{path}.{k}" if path else k)
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v, skip_long, path)
    elif value is not None and not isinstance(value, bool):
        if skip_long is None or path not in skip_long:
            yield str(value)


def _features(text):
    words = _WORD.findall(text.lower())
    return Counter(words) + Counter(w[i:i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2))


def _long_fields(records):
    lengths = defaultdict(list)
    for r in records:
        for k, v in r.items():
            if k != "id" and isinstance(v, (str, int, float)):
                lengths[k].append(len(str(v)))
    return {k for k, ls in lengths.items() if sum(ls) / len(ls) >= SHORT_FIELD}


def _key_field(records):
    """The text field with the most distinct values (ties: the longer field). None if there is no text field."""
    values = defaultdict(list)
    for r in records:
        for k, v in r.items():
            if k != "id" and isinstance(v, str):
                values[k].append(v)
    if not values:
        return None
    return max(values, key=lambda k: (len(set(values[k])), sum(map(len, values[k]))))


def _tfidf(docs_a, docs_b):
    """L2-normalised TF-IDF rows for two document lists sharing one vocabulary and IDF."""
    feats = [_features(d) for d in docs_a + docs_b]
    df = Counter(f for c in feats for f in c)
    vocab = {f: i for i, f in enumerate(df)}
    idf = np.log((1 + len(feats)) / (1 + np.array([df[f] for f in vocab]))) + 1
    rows, cols, vals = [], [], []
    for r, c in enumerate(feats):
        for f, n in c.items():
            rows.append(r)
            cols.append(vocab[f])
            vals.append((1 + np.log(n)) * idf[vocab[f]])
    m = csr_matrix((vals, (rows, cols)), shape=(len(feats), len(vocab)))
    norms = np.sqrt(m.multiply(m).sum(axis=1)).A1
    norms[norms == 0] = 1
    m = csr_matrix(m.multiply(1 / norms[:, None]))
    return m[: len(docs_a)], m[len(docs_a):]


def _top(a, b, k, same_set):
    """Per row of a: indexes of the k most similar rows of b, best first."""
    out = []
    for start in range(0, a.shape[0], _CHUNK):
        sims = a[start:start + _CHUNK] @ b.T
        sims = sims.toarray() if hasattr(sims, "toarray") else sims   # sparse TF-IDF or dense embeddings
        if same_set:
            for i in range(sims.shape[0]):
                sims[i, start + i] = -1
        kk = min(k, sims.shape[1])
        idx = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        for row, cand in zip(sims, idx):
            out.append([int(j) for j in cand[np.argsort(-row[cand])] if row[j] > 0])
    return out


def _channels(v, mid, k, embed):
    """(from ids, to ids, per-channel ranked to-indexes for each from record, named to-indexes per from record)."""
    s = v["specs"][mid]
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    fids, tids = list(src), list(dst)
    if not fids or not tids:
        return fids, tids, [], [[] for _ in fids]
    ftypes, ttypes = s["types"]
    same = s["dedupe"]
    channels = []
    docs_a, docs_b = [" ".join(_leaves(src[f])) for f in fids], [" ".join(_leaves(dst[t])) for t in tids]
    whole_a, whole_b = _tfidf(docs_a, docs_b)
    channels.append(_top(whole_a, whole_b, k, same))
    if embed:
        dense_a = _embed(docs_a)
        channels.append(_top(dense_a, dense_a if same else _embed(docs_b), k, same))
    long_a, long_b = _long_fields(src.values()), _long_fields(dst.values())
    if long_a or long_b:
        short_a, short_b = _tfidf([" ".join(_leaves(src[f], long_a)) for f in fids],
                                  [" ".join(_leaves(dst[t], long_b)) for t in tids])
        channels.append(_top(short_a, short_b, k, same))
    key_a, key_b = _key_field(src.values()), _key_field(dst.values())
    if key_a and key_b:
        ka, kb = _tfidf([str(src[f].get(key_a, "")) for f in fids], [str(dst[t].get(key_b, "")) for t in tids])
        channels.append(_top(ka, kb, k, same))
    if s["balance"]:
        famt = np.array([float(amount(src[f], s["balance"]["from"], ftypes)) for f in fids])
        tamt = np.array([float(amount(dst[t], s["balance"]["to"], ttypes)) for t in tids])
        kk = min(k, len(tids))
        by_amount = []
        for fa in famt:
            gap = np.abs(tamt - fa) / np.maximum(np.maximum(np.abs(tamt), abs(fa)), 1)
            idx = np.argpartition(gap, kk - 1)[:kk]
            by_amount.append([int(j) for j in idx[np.argsort(gap[idx])]])
        channels.append(by_amount)
    by_digits = defaultdict(list)
    for j, t in enumerate(tids):
        for run in _DIGITS.findall(str(t)):
            by_digits[run].append(j)
    named = [[j for run in dict.fromkeys(_DIGITS.findall(" ".join(_leaves(src[fid])))) for j in by_digits.get(run, [])]   # not set(): its order changes with the hash seed
             for fid in fids]
    return fids, tids, channels, named


def _keep(v, mid, fid, ranked, tids):
    """to ids in rank order, without the record itself (dedupe) or any that break a hard rule."""
    s = v["specs"][mid]
    src, dst = v["sets"][s["from"]], v["sets"][s["to"]]
    ftypes, ttypes = s["types"]
    return [tids[j] for j in ranked if not (s["dedupe"] and tids[j] == fid)
            and all(rule_holds(rule, src[fid], dst[tids[j]], ftypes, ttypes) for rule in s["rules"])]


def candidates(v, mid, k=30, embed=False):
    """{from_id: [to_id, ...]}: mentioned ids, then by whole-record text, short fields and amount (no repeats)."""
    fids, tids, channels, named = _channels(v, mid, k, embed)
    return {fid: _keep(v, mid, fid, dict.fromkeys(named[i] + [j for ch in channels for j in ch[i]]), tids)
            for i, fid in enumerate(fids)}


def shortlist(v, mid, n=23, k=30, embed=False):
    """{from_id: [to_id, ...]}: the same candidates cut to the n best, for the fast tier. Mentioned ids first, then
    reciprocal rank fusion over the channels (sum of 1 / (60 + rank)), so a candidate several channels rank high wins."""
    fids, tids, channels, named = _channels(v, mid, k, embed)
    out = {}
    for i, fid in enumerate(fids):
        fused = defaultdict(float)
        for ch in channels:
            for rank, j in enumerate(ch[i]):
                fused[j] += 1 / (60 + rank)
        ranked = dict.fromkeys(named[i] + sorted(fused, key=lambda j: (-fused[j], j)))
        out[fid] = _keep(v, mid, fid, ranked, tids)[:n]
    return out


def recall(cands, truth_match, dedupe):
    """Share of true from->to pairs (or same-cluster pairs, for a dedupe) that blocking kept."""
    hit = total = 0
    for g in truth_match["groups"]:
        if dedupe:
            ids = g["ids"]
            pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
            found = [b in cands.get(a, []) or a in cands.get(b, []) for a, b in pairs]
        else:
            found = [t in cands.get(f, []) for f in g["from"] for t in g["to"]]
        hit += sum(found)
        total += len(found)
    return hit, total
