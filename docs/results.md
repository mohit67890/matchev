# Results

Every number Matchev publishes, how it was measured and where its raw output is. Measured 26–27 November 2026 with
`matchev-0.1` (Qwen3.5-4B, LoRA r16, one forward pass per question, calibrated `p`).

## The judgment layer, against other judges

Matchev's exact layers built 7,200 questions from 24 test sets (300 each): public entity-resolution sets (Leipzig,
DeepMatcher, WDC Products 2017 and 2022), GLEIF, USAspending, and generated cash application (messy and varied payment
groups). Each judge answered the same questions in the learned layer's place: `matchev-0.1`, Jev 1.14 (TypeSafe API),
Claude Haiku 5.5 and Sonnet 5.5 (Anthropic API, low effort; Sonnet on the 600 payment-group questions only), and the code
baselines. Accuracy: the answer is a right option, or "none" when the record has no match.

| Test set | Matchev 0.1 | Jev 1.14 | Haiku 5.5 | Sonnet 5.5 | rules | Splink | terms |
|---|---:|---:|---:|---:|---:|---:|---:|
| deepmatcher-beer † | 0.547 | 0.487 | 0.407 | – | **0.880** | 0.780 | – |
| deepmatcher-dirty-dblp-acm | 0.763 | **0.990** | 0.977 | – | 0.167 | 0.170 | – |
| deepmatcher-dirty-dblp-scholar | 0.913 | **0.947** | 0.907 | – | 0.107 | 0.200 | – |
| deepmatcher-dirty-itunes-amazon † | 0.603 | 0.327 | 0.263 | – | **0.980** | 0.393 | – |
| deepmatcher-dirty-walmart-amazon | **0.793** | 0.753 | 0.603 | – | 0.650 | 0.390 | – |
| deepmatcher-fodors-zagat | **0.990** | **0.990** | 0.983 | – | 0.963 | 0.827 | – |
| deepmatcher-itunes-amazon † | 0.467 | 0.300 | 0.300 | – | **0.670** | 0.167 | – |
| deepmatcher-walmart-amazon | **0.820** | 0.737 | 0.597 | – | 0.687 | 0.310 | – |
| gleif-companies-house | **0.990** | 0.963 | 0.913 | – | 0.970 | 0.727 | – |
| gleif-duplicates | **0.930** | 0.833 | 0.870 | – | 0.800 | 0.007 | – |
| identity-test-seed0-size300-real-names | 0.933 | 0.967 | **0.970** | – | 0.737 | 0.777 | – |
| leipzig-abt-buy | 0.310 | 0.950 | **0.970** | – | 0.020 | 0.037 | – |
| leipzig-amazon-google | 0.390 | **0.723** | 0.717 | – | 0.187 | 0.183 | – |
| leipzig-dblp-acm | 0.793 | **0.977** | 0.970 | – | 0.917 | 0.973 | – |
| leipzig-dblp-scholar | **0.953** | 0.943 | 0.920 | – | 0.890 | 0.903 | – |
| settlement-test-seed0 | **0.997** | 0.973 | 0.897 | – | 0.483 | – | – |
| settlement-test-seed0-size300-messy-groups | 0.957 | 0.900 | 0.957 | **0.963** | – | – | 0.913 |
| settlement-test-seed0-size300-varied-groups | **0.943** | 0.910 | 0.937 | 0.933 | – | – | 0.920 |
| usaspending-contracts | 0.933 | **0.940** | 0.897 | – | 0.777 | – | – |
| wdc-cameras | 0.303 | 0.313 | **0.340** | – | 0.130 | **0.340** | – |
| wdc-computers | 0.370 | 0.383 | **0.410** | – | 0.163 | 0.293 | – |
| wdc-products-2022-multi | 0.180 | 0.943 | **0.947** | – | 0.000 | 0.000 | – |
| wdc-shoes | 0.313 | 0.287 | 0.287 | – | 0.087 | **0.333** | – |
| wdc-watches | 0.273 | 0.320 | **0.350** | – | 0.150 | 0.333 | – |

<sub>† Labels incomplete: DeepMatcher labels only sampled pairs, and on these three sets all three models independently pick
the same record at p ≥ 0.9 on 79 to 95 of about 292 questions whose truth is "no match"; spot checks show real matches. They
are left out of every pooled number below. Splink cannot reconcile amounts; `terms` is the cash-application rules engine.</sub>

| Pooled | Matchev 0.1 | Jev 1.14 | Haiku 5.5 | Sonnet 5.5 | best code |
|---|---:|---:|---:|---:|---:|
| Payment groups (2 sets, 600): accuracy | 0.950 | 0.905 | 0.947 | 0.948 | 0.917 |
| · answers at p ≥ 0.95: share of matched records / right | 92% / 98% | 23% / 100% | 12% / 100% | 19% / 100% | 60% / 98% |
| Record matching (19 sets, 5,700): accuracy | 0.682 | 0.786 | 0.764 | – | – |
| · answers at p ≥ 0.95: share of matched records / right | 36% / 99% | 65% / 87% | 56% / 83% | – | – |
| Cost per 1,000 questions | about $0.09 (self-hosted, 2×H100, unbatched) | $0.12 | $0.41 | $11.20 | about 0 |

- Matchev's weak spot is record matching on product catalogues it never saw (Abt–Buy, Amazon–Google, WDC 2022): it answers
  "none" when a match exists, for example on 207 of 300 Abt–Buy questions. It rarely picks a wrong record, and its
  confident answers are right 99% of the time.
- No test set, held-out dataset or held-out generator family was trained on. The WDC 2017 test sets follow their official
  protocol, whose products also appear in the training split; Leipzig, DeepMatcher and WDC 2022 were never seen.
- Claude and Jev were measured only; none of their answers were used to train anything.

## Automating at a threshold

| Act when at least… | Payment groups | Record matching |
|---|---|---|
| 80% sure | 96% automated, 97.2% right | 44% automated, 98.0% right |
| 90% sure | 96% automated, 97.4% right | 40% automated, 98.6% right |
| 95% sure | 92% automated, 98.0% right | 36% automated, 98.8% right |
| 99% sure | 71% automated, 99.2% right | 25% automated, 99.8% right |

## Business scenarios

Five tasks, 18 variants with one-field flips; the expected answer for each was written before any model ran. "Right": the
groups at p ≥ 0.5 are exactly the expected ones, with the expected adjustment types. Auto-posting at p ≥ 0.95 (38 correct
groups in all).

| | Right | Auto-posted correctly | Auto-posted wrongly | Cost |
|---|---:|---:|---:|---|
| Matchev 0.1 | 13 / 18 | 37 / 38 | 2 | self-hosted |
| Exact layers + Sonnet 5.5 | 16 / 18 | 18 / 38 | 0 | $0.13 |
| Exact layers + Haiku 5.5 | 13 / 18 | 18 / 38 | 0 | $0.008 |
| Exact layers + Jev 1.14 | 11 / 18 | 28 / 38 | 1 | $0.002 |
| Code alone (`terms`) | 8 / 18 | 10 / 38 | 1 | 0 |
| Rules baseline | 2 / 18 | 5 / 38 | 0 | 0 |

Matchev's two wrong posts: a payment from an unknown payer applied to Acme's invoices because the sums fit, and an
applicant matched to a renamed company on the address alone (both p 0.999). Per-variant answers: `reports/scenarios/`;
the page: `demo/index.html`.

## Speed and scale

Exact layers alone, Mac, one Python process, a zero-cost stand-in judge (`python -m matchev.scale`):

| Workload | Records | Time | Records/s | Model questions |
|---|---|---|---|---|
| 1,000 payments | 2,744 | 2.5 s | 1,103 | 743 |
| 10,000 payments | 27,266 | 32 s | 844 | 7,390 |
| 1,000 identity records | 2,500 | 1.1 s | 2,180 | 2,500 |
| GLEIF duplicates (real) | 11,348 | 14 s | 832 | 11,348 |
| 50,000 payments, one request | 136,500 | 612 s | 223 | 37,800 |

The learned layer while scoring the 7,200 questions on 2×H100 (torch, bf16, one question per forward pass, four workers):
0.148 s a question per worker (median), about 27 questions a second, about $0.09 per 1,000 questions at $8.78 an hour.
Batching is not built yet.

## Training data

The learned layer was trained once, 0.3 epoch, from the base model, on 125,551 questions (one run, 2×H100, 27 Nov 2026):

| Source | Questions (all folds, before twins) | Licence |
|---|---:|---|
| Generated identity and cash-application cases (`gen-0.2.0`, messy and varied modes), held-out families excluded | about 45,000 | generated here |
| GLEIF to Companies House links, train half | 20,000 | GLEIF CC0 1.0; Companies House free data product (no formal licence; use stated as unrestricted) |
| GLEIF duplicate registrations, train half | 11,154 | CC0 1.0 |
| USAspending contract actions, train half | 23,793 | US government work, public domain |
| WDC Products 2017, train and valid splits (cameras, computers, shoes, watches) | 13,886 | none stated |

On top of these, 16,358 "none" twins (14.5% of the training record questions): for a quarter of the training questions that
have a match, a copy with every true option swapped for the most similar record, so the right answer is "none".
No Claude, Jev or other model output is in the training data.

## Reproduce

```sh
python -m matchev.scenarios run --code            # business scenarios, code alone
python -m matchev.scale settlement 10000          # exact layers at volume
python -m matchev.fast eval --dataset gleif-duplicates --from-file data/fast/eval.jsonl.gz --chooser qwen \
  --model 4b --adapter <adapter> --rotations 1    # one test set, after `python -m matchev.fast export-eval`
```
