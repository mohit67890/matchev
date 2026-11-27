<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-dark.svg"><img alt="matchev" src="docs/assets/brand/logo-light.svg" width="300"></picture>
</p>

<h3 align="center">Match and reconcile records at volume.</h3>

<p align="center">A small, fast model that works out which records belong together, and explains every difference between them.<br>
Exact code finds the candidates, does the arithmetic and checks every rule; a small learned layer judges only what code can't.<br>
One forward pass per record, a calibrated <code>p</code>, and nothing unchecked in the output.</p>

<p align="center">
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-111111?style=flat-square"></a>
  <a href="https://huggingface.co/mohit67890/matchev-4b"><img alt="weights" src="https://img.shields.io/badge/weights-matchev--4b-555555?style=flat-square"></a>
  <a href="https://mohit67890.github.io/matchev/"><img alt="business scenarios" src="https://img.shields.io/badge/demo-business%20scenarios-555555?style=flat-square"></a>
</p>

<p align="center">Built by <b>Mohit Garg</b>. I build matching and decision systems for finance, operations and back-office teams:<br>
cash application, bank reconciliation, vendor and catalogue clean-up, onboarding checks. <a href="https://mohitgarg.ai"><b>Work with me → mohitgarg.ai</b></a></p>

<p align="center"><a href="https://mohit67890.github.io/matchev/"><b>Business scenarios</b></a> · <a href="#one-request-groups-and-the-reasons">Example</a> · <a href="#built-for-the-matching-work-teams-still-do-by-hand">Use cases</a> · <a href="#how-it-works-one-model-five-layers">How it works</a> · <a href="#speed-and-cost-at-volume">Speed and cost</a> · <a href="#checked-not-cherry-picked">Checked examples</a> · <a href="#results">Results</a> · <a href="#quickstart">Quickstart</a> · <a href="docs/api.md">API</a> · <a href="docs/recipes.md">Recipes</a></p>

## One request, groups and the reasons

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/request-dark.png"><img alt="One cash-application request: PAY-9 settles INV-101 and INV-102 less withholding tax of ₹10,000 and ₹5,000 and a ₹25 bank fee at p 0.9996; PAY-14 pays part of INV-103, ₹9,000 left open, at p 0.9998; PAY-15 is unmatched. Code alone finds the same groups at p 0.80 and 0.77." src="docs/assets/readme/request-light.png"></picture></p>

Send the record sets once, say what should match in plain words, and name the differences you allow. A parent company pays two
invoices less 10% tax deducted at source and a ₹25 bank charge; another customer pays part of an invoice; a third payment has no
invoice at all.

```json
{
  "model": "matchev-latest",
  "sets": {
    "invoices": [
      { "id": "INV-101", "customer": "Acme Pvt Ltd", "date": "2026-10-02", "currency": "INR", "base": 100000, "total": 118000 },
      { "id": "INV-102", "customer": "Acme Pvt Ltd", "date": "2026-10-09", "currency": "INR", "base": 50000,  "total": 59000 },
      { "id": "INV-103", "customer": "Beta Traders", "date": "2026-10-12", "currency": "INR", "base": 50000,  "total": 59000 }
    ],
    "payments": [
      { "id": "PAY-9",  "payer": "ACME HOLDINGS LTD", "date": "2026-10-28", "currency": "INR", "amount": 161975, "ref": "INV101/102" },
      { "id": "PAY-14", "payer": "BETA TRADERS",      "date": "2026-10-30", "currency": "INR", "amount": 50000,  "ref": "INV-103 part" },
      { "id": "PAY-15", "payer": "GAMMA LLP",         "date": "2026-10-31", "currency": "INR", "amount": 12000,  "ref": "" }
    ],
    "customer_parents": [ { "id": "CP-1", "child": "Acme Pvt Ltd", "parent": "Acme Holdings Ltd" } ]
  },
  "matches": {
    "cash": {
      "from": "payments", "to": "invoices", "cardinality": "N:M",
      "instructions": "Match each bank payment to the invoices it settles. `customer_parents` lists known parent companies.",
      "rules": ["from.currency = to.currency"],
      "balance": { "from": "amount", "to": "total" },
      "adjustments": {
        "withholding_tax": { "instructions": "Tax deducted at source on the invoice `base`.", "per": "to", "max_pct": 0.10, "of": "base" },
        "bank_fee":        { "instructions": "Flat charge deducted by the bank.", "max": 50 }
      },
      "allow_partial": true, "tolerance": 1
    }
  }
}
```

<details><summary>What <code>matchev-0.1</code> returned for exactly this request (<code>p</code> rounded to four places; 1.0 s on a Mac, three model questions)</summary>

```json
{
  "model": "matchev-0.1.0",
  "answers": {
    "cash": {
      "type": "match",
      "groups": [
        { "from": ["PAY-9"], "to": ["INV-101", "INV-102"], "p": 0.9996,
          "adjustments": [ { "type": "withholding_tax", "on": "INV-101", "amount": 10000 },
                           { "type": "withholding_tax", "on": "INV-102", "amount": 5000 },
                           { "type": "bank_fee", "amount": 25 } ],
          "open": {}, "residual": 0, "alternatives": [] },
        { "from": ["PAY-14"], "to": ["INV-103"], "p": 0.9998,
          "adjustments": [], "open": { "INV-103": 9000 }, "residual": 0, "alternatives": [] }
      ],
      "unmatched": { "from": [ { "id": "PAY-15", "reason": "no_match" } ], "to": [] }
    }
  },
  "usage": { "records": 7, "candidates": 9, "settled_by_code": 0, "record_questions": 0, "group_questions": 3,
             "seconds": 0.987,
             "seconds_by_layer": { "candidates": 0.001, "proposals": 0.001, "judgment": 0.985, "assignment": 0.001, "verification": 0 } }
}
```
</details>

Code alone finds the same two groups and the same explanations, at p 0.80 and 0.77: right, but too unsure to post. The learned
layer reads what the arithmetic can't (the parent company behind the payer, "part" in the reference) and is sure. Every total
balances exactly, checked by code before the response leaves; a response that breaks a guarantee is never returned.

## Built for the matching work teams still do by hand

The easy matches (same amount, same reference, same name) are solved. What still lands in someone's queue are the exceptions: a
payment that covers two invoices less tax, a supplier that renamed itself, a feed that lists the wrong size. Matchev is built for
those, inside the software that does this work.

| Team | What gets matched | The exceptions it reads | In 0.1 |
|---|---|---|---|
| **Accounts receivable** | customer payments ↔ open invoices | part payments, one payment for several invoices, tax withheld at source, bank charges, a parent company paying | [checked](#cash-application) |
| **Accounting and treasury** | bank and card statement lines ↔ ledger entries | payouts covering several days of sales, processor fees netted, transfers with or without an invoice number | [checked](#bank-and-card-reconciliation) |
| **Procurement and master data** | vendors ↔ vendors, customers ↔ customers | spelling variants, renamed companies, a parent that is not the subsidiary, two firms with one name | [checked](#vendor-and-customer-clean-up); GLEIF duplicate registrations 0.930 |
| **Marketplaces and e-commerce** | a supplier's feed ↔ your catalogue | titles written differently, missing part numbers, the wrong size or colour | [checked](#product-catalogue-mapping) |
| **Fintech, lending and onboarding** | applicants ↔ a company register | renamed companies, look-alike names, firms not in the register | [checked](#business-onboarding-kyb); GLEIF to Companies House 0.990 |
| **Accounts payable** | purchase orders ↔ goods receipts ↔ invoices | short deliveries, price and quantity differences | [recipe](docs/recipes.md#three-way-match-po-goods-receipt-invoice); not yet measured |
| **Group finance** | one entity's ledger ↔ another's | FX differences, timing | [recipe](docs/recipes.md#intercompany-reconciliation); not yet measured |
| **Compliance** | customers ↔ watchlists | transliteration, aliases | [recipe](docs/recipes.md#kyc-or-watchlist-screening); not yet measured, and every group should go to a person |
| **Logistics, insurance, payroll** | freight bills ↔ shipments, claims ↔ policies, payroll ↔ timesheets | surcharges, consolidated bills, part periods | the request format supports them; not yet measured |

Not matching: ranking or recommendation (jobs to candidates, products to shoppers), which have no single right answer to check.

Below, the five checked use cases with what `matchev-0.1` actually returned. Each was also run with one field flipped; the expected
answers were written before any model ran. Records and companies are invented; product names are real catalogue items.

### Cash application

*Accounting and ERP software, B2B payment platforms.* Customers pay late, in part, for several invoices at once, from a parent
company's account, with tax deducted at source and a bank charge taken out.

- **PAY-9**, ₹1,61,975 from ACME HOLDINGS LTD → **INV-101 + INV-102**, invoiced to its subsidiary: withholding tax ₹10,000 and ₹5,000,
  bank fee ₹25. p 0.9996.
- **PAY-14**, ₹50,000, reference "INV-103 part" → **INV-103**, with ₹9,000 left open. p 0.9998.
- **PAY-15** from GAMMA LLP has no invoice: it goes to a person.

Your app posts both groups, books the tax and the fee, and leaves ₹9,000 open on INV-103. Flipped: paid in full, no open amount
(right); reference left blank, PAY-9 goes to a person (safe; code alone found the group, at p 0.78); unknown payer, **it still applies
the payment because the sums fit (p 0.999)**, so keep a payer check in your code. **2 of 4.**

### Bank and card reconciliation

*Accounting software, payment processors, treasury tools.* The card processor pays out two days of sales in one deposit, less its
fee. Transfers name an invoice, sometimes, and two invoices for the same customer and amount differ only in their number.

- **B-1**, €1,940.50 "CARD SETTLEMENT ACME SHOP" → **L-1 + L-2**, two days of card sales: bank fee €59.50 (2.98%, inside the 3% you
  allowed). p 0.9974.
- **B-2**, €300 "TRF FROM ORION LTD INV 77" → **L-3**, invoice 77, not the identical €300 invoice 78. p 0.9999.

Flipped: the transfer names 78, so L-4 (right); no fee, so no fee adjustment (right); the invoice number gone, it leans to 78 at
p 0.78, below a 0.95 bar, so a person picks (code alone posted it to the wrong invoice at p 0.97). **3 of 4.**

### Vendor and customer clean-up

*ERP and procurement software, spend analytics, data quality tools.* The same supplier is entered twice and gets paid twice.

- **V-1 + V-2**: Acme Pvt Ltd and ACME PRIVATE LIMITED, one GSTIN, each difference named: *renamed* (name) and *moved* (address).
  p 1.00.
- **V-4 + V-5**: Zenith Logistics ("formerly Orbit Freight") and Orbit Freight Pvt Ltd, one GSTIN. p 1.00.
- Kept apart: Acme Holdings, the parent with its own GSTIN, and two "Orion Traders" in different cities.

Flipped: the renamed vendor loses its GSTIN, still joined from the note and the address; the two Orion Traders at one address with
no GSTIN, joined. **3 of 3.**

### Product catalogue mapping

*Marketplaces, e-commerce platforms, price-intelligence tools.* A supplier's feed has to land on your catalogue, where the wrong
size or colour is a different product.

- The mouse and the charger, by part number. p 0.999.
- "Samsung 980 PRO 2TB", no part number → the **2TB** listing, not the 1TB one beside it. p 0.97.
- "Apple USB-C to Lightning Cable (1 m)" → no match: the catalogue only has the 2 m cable.

Flipped: the supplier lists 1TB, so the 1TB item; the cable is 2 m, so matched; no part number and "pale grey", so the pale grey
mouse, which only the colour tells apart (code alone finds nothing). **4 of 4.**

### Business onboarding (KYB)

*Fintechs, B2B marketplaces, lenders, onboarding providers.* Before onboarding a business, confirm which registered company it is.

- Lumen Analytics Ltd → LUMEN ANALYTICS LIMITED at the same address, not the dissolved look-alike LUMEN ANALYTICA in Leeds.
  p 0.9998.
- Bluefin Data Ltd → SEAGULL DATA LIMITED, whose previous name was Bluefin Data. p 0.9999.
- Heron Bikes Ltd in York → not in the register; Heron Bicycle Imports in Cardiff is another company.

Flipped: the applicant gives the look-alike's Leeds address, it hesitates (p 0.57) and a person decides; the register has no
previous name, **it onboards on the address alone (p 0.999)**. **1 of 3**: keep a person on onboarding decisions.

## Running it in your product

Send each batch (a day's payments against open invoices, a supplier feed against the catalogue), post what is sure, queue the rest
for a person, and send their decisions back with the next batch. Nothing is retrained.

```python
import json, urllib.request

def match(request):
    req = urllib.request.Request("http://localhost:8080/v1/match", json.dumps(request).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))

answer = match(request)["answers"]["cash"]
for group in answer["groups"]:
    if group["p"] >= 0.95:
        post(group)       # apply the payment, book each adjustment, leave any open amount on the invoice
    else:
        review(group)     # a person sees the group, its explanation and its alternatives
for record in answer["unmatched"]["from"]:
    review(record)        # e.g. {"id": "PAY-15", "reason": "no_match"}

# next batch: what the reviewer decided goes back in the request
request["matches"]["cash"]["confirmed"] = approved      # groups a person approved, sent back as returned
request["matches"]["cash"]["rejected"] = turned_down    # pairs never to group again, e.g. {"from": ["PAY-9"], "to": ["INV-102"]}
```

`post`, `review`, `approved` and `turned_down` are your application's. Confirmed groups come back unchanged; rejected pairs never
appear together again.

## How it works: one model, five layers

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/layers-dark.png"><img alt="One model, five layers: candidates (exact), proposals (exact), judgment (learned), assignment (exact), verification and calibration (exact). Code settles the easy bulk: 26% of 10,000 generated payments." src="docs/assets/readme/layers-light.png"></picture></p>

Four layers are exact code, because a guarantee must hold every time and enumerating thousands of records is cheap in code and
impossible in one forward pass. One layer is learned, because judgment over messy evidence is what rules can't do. They are trained,
calibrated, versioned and served together as one model.

| Layer | Kind | What it does |
|---|---|---|
| 1. Candidates | exact | Finds the few records worth comparing (ids mentioned in text, TF-IDF over whole records and short fields, nearest amounts, hard rules), so nothing compares every record with every other. |
| 2. Proposals | exact | Lists the options worth judging: the candidates themselves, or every group that balances under the adjustments you allowed (splits, part payments, withholding, fees, FX, discounts), each with its explanation. |
| 3. Judgment | learned | One forward pass per record: picks an option or "none" from option logits, reading names, aliases, parents, references, notes and terms. A Qwen3.5-4B with a LoRA adapter. |
| 4. Assignment | exact | An integer program picks one consistent set of groups: no record is used twice. |
| 5. Verification and calibration | exact | Checks cardinality, rules, limits and sums on the whole response, then calibrates `p` on the final groups. |

**Code settles the easy bulk.** When exactly one candidate group balances to the cent with nothing to explain, from the invoiced
customer or its parent, dated on or before the payment (and, for two invoices, with a reference that names both), code settles
the payment with no model call.
On 10,000 generated payments that is 26% of them; the rest, and every tie, go to the model. The rule was chosen on training data
only, where it is right 99.91% of the time.

## What sets it apart

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/judges-dark.png"><img alt="Cost per 1,000 questions on the same payment-group questions: Matchev 0.1 $0.09 (accuracy 0.950, 92% answered at p ≥ 0.95, 98% of those right), Jev 1.14 $0.12 (0.905, 23%), Haiku 5.5 $0.41 (0.947, 12%), Sonnet 5.5 $11.18 (0.948, 19%)." src="docs/assets/readme/judges-light.png"></picture></p>

- **Sets in, groups out.** One request carries whole record sets (tested to 136,500 records) and returns groups, typed explanations
  of every difference, and leftovers with a reason, not a similarity score per pair.
- **Every difference explained, inside your limits.** Only adjustment types you name appear, each inside its sign and limit; an
  adjustment without a limit is a request error, so no gap is ever explained away.
- **Guarantees, checked by code.** Totals balance within your tolerance, no record is in two groups, `confirmed` groups stay, and
  `rejected` pairs never return. Cardinality and rules always hold.
- **A `p` you can automate on.** Policy stays in your code: post above a threshold you choose, send the rest to a person.
- **Small and cheap to run.** A 4B model, about 27 questions a second on two H100s before any batching, about $0.09 per 1,000
  questions; code settles about a quarter of generated payments for nothing.
- **Corrections without training.** A reviewer's decisions go back as `confirmed` and `rejected` in the next request.

| | **Matchev** | Rules engine | Splink | Jev (TypeSafe) | Frontier LLM as judge |
|---|---|---|---|---|---|
| input | **record sets, one request** | record sets | record sets | one question at a time | one prompt at a time |
| output | **groups, typed explanations, leftovers with reasons** | groups | pair scores and clusters | probability per option | text or JSON |
| amounts that must balance | **yes, checked exactly** | if you write the rules | no | no (your code) | no (your code) |
| messy names, parents, notes | **learned layer** | only what you write down | string similarity | yes | yes |
| cost per 1,000 questions | **about $0.09 (self-hosted, measured)** | about 0 | about 0 | $0.12 (measured) | Haiku 5.5 $0.41, Sonnet 5.5 $11.20 (measured) |

<sub>Jev, Haiku and Sonnet costs are what they cost answering the same 7,200 judgment questions, built by Matchev's exact layers,
on 26–27 Nov 2026. Matchev's is two H100s at $8.78 an hour, unbatched, from the same run.</sub>

## Speed and cost at volume

The exact layers alone, end to end on a Mac, one Python process (`python -m matchev.scale`):

| Workload | Records | Time | Records/s | Model questions |
|---|---|---|---|---|
| 1,000 payments against invoices | 2,744 | 2.5 s | 1,103 | 743 (257 settled by code) |
| 10,000 payments against invoices | 27,266 | 32 s | 844 | 7,390 (26% settled by code) |
| 1,000 identity records (real company names) | 2,500 | 1.1 s | 2,180 | 2,500 |
| GLEIF duplicate registrations (real, CC0) | 11,348 | 14 s | 832 | 11,348 |
| 50,000 payments in one request (five matches) | 136,500 | 612 s | 223 | 37,800 |

The learned layer, measured while scoring 7,200 test questions on two H100s (no batching, one question per forward pass): 0.148 s a
question per worker, about 27 questions a second, **about $0.09 per 1,000 questions** at $8.78 an hour (about $0.055 on community
GPUs). With code settling a quarter of payments, about $0.065 per 1,000 payments. Batching questions on the GPU is not built yet;
it is the next serving step. Every response reports its own `seconds_by_layer`.

## Automate what is clear, route the rest

You choose how sure Matchev must be before your system acts; everything below the bar goes to a person.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/automation-dark.png"><img alt="At p ≥ 0.95, payment groups: 83% posted automatically and right, 1.7% posted wrongly, 15% to a person. Record matching: 25% posted and right, 0.3% wrongly, 74% to a person." src="docs/assets/readme/automation-light.png"></picture></p>

| Act when at least… | Payment groups (600 test questions) | Record matching (5,700 test questions) |
|---|---|---|
| 80% sure | 96% automated, 97.2% right | 44% automated, 98.0% right |
| 90% sure | 96% automated, 97.4% right | 40% automated, 98.6% right |
| 95% sure | 92% automated, 98.0% right | 36% automated, 98.8% right |
| 99% sure | 71% automated, 99.2% right | 25% automated, 99.8% right |

<sub>Share of records that have a match, `matchev-0.1`, one forward pass, calibrated `p`. Measure on a few hundred of your own
reviewed records before choosing.</sub>

## Checked, not cherry-picked

<p align="center"><a href="https://mohit67890.github.io/matchev/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/scenario-catalogue-dark.png"><img alt="The product catalogue scenario with the part number removed and the colour changed to pale grey: Matchev maps the mouse to the pale grey catalogue item and auto-posts all three matches; code alone finds no groups." src="docs/assets/readme/scenario-catalogue-light.png"></picture></a></p>

Five business tasks, each with one-field flips (blank the reference, change the payer, drop the invoice number, change the size),
18 variants in all. The answer a careful analyst would give was written down before any model ran, and every result is kept, misses
included (`python -m matchev.scenarios`; flip them yourself on the [scenarios page](https://mohit67890.github.io/matchev/)).

Per task, `matchev-0.1` got 2 of 4 (cash application), 3 of 4 (bank), 3 of 3 (vendors), 4 of 4 (catalogue) and 1 of 3
(onboarding); the write-ups are [above](#built-for-the-matching-work-teams-still-do-by-hand).

The same 18 variants, through every system, with the auto-post bar at p ≥ 0.95 (38 correct groups in all):

| | Right | Auto-posted correctly | Auto-posted wrongly | Cost |
|---|---:|---:|---:|---|
| **Matchev 0.1** | 13 / 18 | **37 / 38** | 2 | self-hosted |
| Matchev's exact layers + Sonnet 5.5 as the judge | 16 / 18 | 18 / 38 | 0 | $0.13 |
| Matchev's exact layers + Haiku 5.5 as the judge | 13 / 18 | 18 / 38 | 0 | $0.008 |
| Matchev's exact layers + Jev 1.14 as the judge | 11 / 18 | 28 / 38 | 1 | $0.002 |
| Code alone (the rules engine) | 8 / 18 | 10 / 38 | 1 | 0 |
| Rules baseline (exact ids and names) | 2 / 18 | 5 / 38 | 0 | 0 |

Matchev posts almost everything that is right; Sonnet and Haiku make no wrong posts but leave half the work for a person. The
misses worth knowing: Matchev applied a payment from an unknown payer to Acme's invoices because the sums fit (p 0.999), and
onboarded an applicant onto a renamed company on the address alone (p 0.999). Records and companies in the scenarios are invented;
product names are real catalogue items.

## Results

The same 7,200 judgment questions (24 test sets: public entity-resolution sets, GLEIF, USAspending and generated cash
application), built by Matchev's exact layers and answered by each judge in the learned layer's place. No test set, held-out
dataset or held-out generator family was trained on (the WDC 2017 test sets follow their official protocol, whose products also
appear in its training split).

| | **Matchev 0.1** | Jev 1.14 | Haiku 5.5 | Sonnet 5.5 | best code |
|---|---:|---:|---:|---:|---:|
| Payment groups (messy and varied cash application, 600): accuracy | **0.950** | 0.905 | 0.947 | 0.948 | 0.917 |
| · answers at p ≥ 0.95: share / right | **92% / 98%** | 23% / 100% | 12% / 100% | 19% / 100% | 60% / 98% |
| Record matching (19 sets, 5,700): accuracy | 0.682 | **0.786** | 0.764 | – | – |
| · answers at p ≥ 0.95: share / right | 36% / **99%** | 65% / 87% | 56% / 83% | – | – |

- **Payment groups are where it wins:** level with Sonnet on accuracy, and it answers nine in ten confidently, at 98% right.
- **Record matching on catalogues it never saw is its weak spot.** On public product sets (Abt–Buy, Amazon–Google, WDC) it often says
  "none" when a match exists. That fails safe (the record goes to a person), but it automates less there than Jev. When it does
  answer confidently it is right 99% of the time.
- **Three public sets are out of the claims.** DeepMatcher Beer, iTunes–Amazon and Dirty iTunes–Amazon have many true matches the
  dataset never labelled (three models independently agree on 79–95 of about 292 "no match" answers per set); they are scored only
  on their official test pairs.

Every run, its configuration and per-question answers are in `reports/`; tables, method and training data are in
[docs/results.md](docs/results.md).

## Quickstart

```sh
git clone https://github.com/mohit67890/matchev && cd matchev
uv venv -p 3.13 .venv && uv pip install -p .venv -e '.[test]'
.venv/bin/python -m pytest -q                              # every documented example and recipe runs and keeps every guarantee
.venv/bin/python -m matchev.api serve --code --port 8080   # code only: no model, no GPU
```

Then send the request above (saved as `cash.json`):

```sh
curl -s localhost:8080/v1/match -H 'Content-Type: application/json' -d @cash.json
```

With code only, the answer has the same groups and explanations at p 0.80 and 0.77. To serve the model on Apple silicon, install
the `fast` extra, merge the adapter once (the first run downloads the pinned Qwen3.5-4B base, about 8 GB) and serve it:

```sh
uv pip install -p .venv -e '.[fast]'
hf download mohit67890/matchev-4b --local-dir adapters/matchev-4b
.venv/bin/python -m matchev.fast merge --adapter adapters/matchev-4b
.venv/bin/python -m matchev.api serve --adapter adapters/matchev-4b --port 8080
```

The weights and model card: [mohit67890/matchev-4b](https://huggingface.co/mohit67890/matchev-4b) (Apache-2.0).

## For developers

- **Four required fields** in a match: `from`, `to`, `cardinality` and `instructions` (three for a dedupe, where `from` = `to`).
  Everything else (`criteria`, `rules`, `balance`, `adjustments`, `allow_partial`, `tolerance`, `confirmed`, `rejected`) has a safe
  default; add it when your data needs it.
- **Plain words in, typed values out.** Business rules are written the way an analyst would say them; hard rules use one-line forms
  such as `"from.date within 10d of to.date"`. No free text in the response; bad input is a typed error, never a guess.
- **Acting on `p`.** Choose the threshold from your own error costs; send everything below it, and every `unmatched` record, to a
  person; send their decisions back as `confirmed` and `rejected`.
- **`usage`** reports records, candidates, records `settled_by_code`, the `record_questions` and `group_questions` the learned layer
  answered, and `seconds_by_layer`.

The full contract is [docs/api.md](docs/api.md); copy-paste specs for each business case are in [docs/recipes.md](docs/recipes.md).

## Limits

- Weak on product catalogues unlike anything it trained on: it says "none" too often there (safe, but less automation).
- Trusts balancing sums too much when the payer is unknown, and an address alone when a company has renamed: the two confident
  mistakes in the scenarios. Keep a person on onboarding decisions.
- Code-only mode answers matches with a `balance`; for identity matches it returns no groups. Use the model for those.
- Context sets are recognised by name (`customer_parents`, `customer_terms`, `customer_notes`).
- GPU serving is one question per forward pass; batching is not built yet. The numbers above are unbatched.
- Every measurement here is on public or generated data. A small hand-labelled set of real exceptions is the next test.

<sub>Results: [docs/results.md](docs/results.md). Development notes: [docs/development.md](docs/development.md). Licence: [Apache-2.0](LICENSE).</sub>
