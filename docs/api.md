# API spec: request and response format

Built the way Jev is built, so it is just as quick to adopt:
- **One endpoint, four required fields.** Everything else is optional and has a safe default. Add it when your data needs it.
- **Judgment goes in plain words.** There is no system prompt: say what you want in `instructions`, and name the conditions and
  explanations you care about. Instructions can be a string, an object or an array, as in Jev.
- **Typed answers with probabilities, never prose.** What you do with a `p` (post it, queue it for a person) stays in your code.
- **Hard rules are exact.** Matchev is one model in layers: exact layers find candidates, work out the arithmetic and check
  cardinality, rules, limits and totals; a learned layer judges the messy evidence. No guarantee depends on the learned layer
  getting arithmetic right.

Copy-paste specs for common business cases are in **recipes.md**.

## Quickstart

```
POST https://api.<host>/v1/match
Authorization: Bearer <API_KEY>
```

The smallest request: two sets and one match.

```json
{
  "model": "matchev-latest",
  "sets": {
    "payments": [
      { "id": "PAY-1", "payer": "ACME HOLDINGS LTD", "amount": 118000, "date": "2026-10-20" },
      { "id": "PAY-2", "payer": "BETA TRDRS",        "amount": 59000,  "date": "2026-10-21" }
    ],
    "invoices": [
      { "id": "INV-101", "customer": "Acme Pvt Ltd", "total": 118000, "date": "2026-10-02" },
      { "id": "INV-103", "customer": "Beta Traders", "total": 59000,  "date": "2026-10-12" }
    ]
  },
  "matches": {
    "cash": {
      "from": "payments",
      "to": "invoices",
      "cardinality": "1:1",
      "instructions": "Match each payment to the invoice it pays."
    }
  }
}
```

```json
{
  "model": "matchev-0.1.0",
  "answers": {
    "cash": {
      "type": "match",
      "groups": [
        { "from": ["PAY-1"], "to": ["INV-101"], "p": 0.97, "alternatives": [] },
        { "from": ["PAY-2"], "to": ["INV-103"], "p": 0.95, "alternatives": [] }
      ],
      "unmatched": { "from": [], "to": [] }
    }
  },
  "usage": { "records": 4, "candidates": 4, "settled_by_code": 0, "record_questions": 2, "group_questions": 0 }
}
```

The same call from Python. The SDK accepts lists of dicts or a DataFrame, and `id=` names the id column if it isn't `id`:

```python
from matchev import MatchevClient, Match

with MatchevClient() as client:                    # reads MATCHEV_API_KEY
    r = client.match(
        sets={"payments": payments_df, "invoices": (invoices_df, {"id": "invoice_no"})},
        matches={"cash": Match("payments", "invoices", "1:1", "Match each payment to the invoice it pays.")},
    )

for g in r.answers["cash"].groups:
    post(g) if g.p >= 0.95 else review_queue.add(g)
```

`AsyncMatchevClient` has the same call. Helpers on an answer: `accepted(threshold)`, `for_review(threshold)`, `group_of(id)`.

## Add what you need

| If your data has… | Add | Example |
|---|---|---|
| One record matching several | a different `cardinality` | `"N:M"` for one payment settling several invoices |
| Duplicates inside one list | `to` equal to `from` | `"from": "vendors", "to": "vendors"` (dedupe; no `cardinality`) |
| Conditions you want scored | `criteria` | `{ "same_party": "Payer is the customer, its parent or a known alias." }` |
| Rules that must always hold | `rules` | `["from.currency = to.currency"]` |
| Amounts that must add up | `balance` | `{ "from": "amount", "to": "total" }` |
| Known reasons amounts differ | `adjustments` | `{ "bank_fee": { "instructions": "Bank charge.", "max": 50 } }` |
| Part-payments | `allow_partial` | `true`; the unpaid part comes back as `open` |
| Small rounding gaps | `tolerance` | `1` |
| Decisions a person already made | `confirmed`, `rejected` | groups to keep, pairs never to group |
| Lookup lists (aliases, parents) | another set | name it in `instructions`; it is read, not matched |

## Full example: cash application with exceptions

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
    "customer_parents": [
      { "id": "CP-1", "child": "Acme Pvt Ltd", "parent": "Acme Holdings Ltd" }
    ]
  },
  "matches": {
    "cash": {
      "from": "payments",
      "to": "invoices",
      "cardinality": "N:M",
      "instructions": "Match each bank payment to the invoices it settles. `customer_parents` lists known parent companies.",
      "criteria": {
        "same_party": "Payer is the invoiced customer, its parent or subsidiary, or a known alias.",
        "dates": "Payment is on or after the invoice date, unless `ref` marks it as an advance.",
        "reference": "If `ref` names invoices, prefer those; references can be partial or mistyped."
      },
      "rules": ["from.currency = to.currency"],
      "balance": { "from": "amount", "to": "total" },
      "adjustments": {
        "withholding_tax": { "instructions": "Tax deducted at source on the invoice `base`.", "per": "to", "max_pct": 0.10, "of": "base" },
        "bank_fee":        { "instructions": "Flat charge deducted by the bank.", "max": 50 },
        "fx_difference":   { "instructions": "Rounding or exchange-rate difference.", "sign": "either", "max_pct": 0.005, "of": "total" }
      },
      "allow_partial": true,
      "tolerance": 1
    }
  }
}
```

```json
{
  "model": "matchev-0.1.0",
  "answers": {
    "cash": {
      "type": "match",
      "groups": [
        {
          "from": ["PAY-9"],
          "to": ["INV-101", "INV-102"],
          "p": 0.96,
          "criteria": { "same_party": 0.97, "dates": 0.99, "reference": 0.93 },
          "adjustments": [
            { "type": "withholding_tax", "on": "INV-101", "amount": 10000, "p": 0.95 },
            { "type": "withholding_tax", "on": "INV-102", "amount": 5000,  "p": 0.95 },
            { "type": "bank_fee", "amount": 25, "p": 0.88 }
          ],
          "open": {},
          "residual": 0,
          "alternatives": []
        },
        {
          "from": ["PAY-14"],
          "to": ["INV-103"],
          "p": 0.93,
          "criteria": { "same_party": 0.98, "dates": 0.99, "reference": 0.97 },
          "adjustments": [],
          "open": { "INV-103": 9000 },
          "residual": 0,
          "alternatives": []
        }
      ],
      "unmatched": {
        "from": [ { "id": "PAY-15", "reason": "no_candidate" } ],
        "to": []
      }
    }
  },
  "usage": { "records": 7, "candidates": 5, "settled_by_code": 0, "record_questions": 0, "group_questions": 2 }
}
```

How the groups balance:
- PAY-9: 118,000 + 59,000 − 10,000 − 5,000 − 25 = 161,975, so the residual is 0.
- PAY-14: 59,000 − 9,000 open = 50,000. The 9,000 gap is more than the 5,000 withholding limit and `ref` says "part", so it is
  left open, not explained away.

## Request reference

**Required**

| Field | Meaning |
|---|---|
| `model` | Model alias (`matchev-latest`) or pinned version. `GET /v1/models` lists them. |
| `sets` | Named lists of records (any JSON, nested lines allowed). Every record needs an `id` unique within its set. A set no match uses as `from` or `to` is context: it is read when `instructions` name it. |
| `matches` | Map of match ID → match spec. Specs run against the same `sets` and are answered independently. |
| `from`, `to`, `instructions` | In each match spec: the two set names, and what the match is for. Refer to sets and fields in backticks. When `from` equals `to`, the match is a dedupe. |
| `cardinality` | In each match spec except a dedupe: `1:1`, `1:N`, `N:1` or `N:M` (from:to), the allowed shape of one group. Always enforced. |

**Optional** (in each match spec)

| Field | Default | Meaning |
|---|---|---|
| `criteria` | none | Map of name → description: conditions the model scores per group. |
| `rules` | none | Hard rules, checked by code on every from–to pair in a group. Form: `"from.<field> <op> to.<field>"` with `=`, `!=`, `<`, `<=`, `>`, `>=`, or `"from.<field> within <n> of to.<field>"` (`n` in days for dates, units for numbers, e.g. `within 30d`). A group that breaks a rule is never returned. A rule over a missing value fails. In a dedupe, a rule must hold both ways, so use symmetric rules such as `=`. |
| `balance` | none | The amount fields that must reconcile: `{ "from": field, "to": field }`. Without it, groups have no `residual` or `open`. |
| `adjustments` | none | Map of name → allowed explanation for a difference. Only these names appear in answers. **Amount** form (needs `balance`): `instructions`, at least one limit (`max` in balance units, or `max_pct` with `of` a field), `per` (`group`, `to` or `from`; default `group`), `sign` (`deduct`, `add` or `either`; default `deduct`). **Field** form: a string, or `{ "instructions": ..., "field": ... }`, for a non-numeric difference such as a rename. An amount adjustment with no limit is a request error, so a difference can never be explained away without a bound. |
| `allow_partial` | `false` | A group may leave part of a `to` record unpaid, returned as `open` (between 0 and the record's amount). The record is still in only one group; several payments toward one invoice form one group. Next time, send the invoice with its remaining amount. |
| `tolerance` | `0` | Largest unexplained residual for a group to count as balanced. |
| `confirmed` | none | Groups a person approved, as `{ "from": [...], "to": [...] }` (or `{ "ids": [...] }` for a dedupe); with a `balance`, send them back as returned, with their `adjustments` and `open`, so the difference stays explained. Returned unchanged; their records are not reused. A confirmed group that does not balance is a request error. |
| `rejected` | none | Pairs a person turned down, same form. Those records never appear in one group. With `confirmed`, corrections take effect on the next call, with no training. |

**Optional** (top level)

| Field | Meaning |
|---|---|
| `schema` | Field types per set when values are strings: `{ "invoices": { "total": "money", "date": "date" } }`. Types: `text`, `name`, `id`, `address`, `money`, `number`, `date`, `datetime`, `currency`. Fields used by `balance`, `rules` or `of` must be JSON numbers, ISO-8601 dates, or typed here. A value that doesn't parse is a request error, never a guess. |

## Response reference

| Field | Meaning |
|---|---|
| `answers.<id>.type` | `match`, or `dedupe` when `from` equals `to`. |
| `groups[].from`, `groups[].to` | Ids in the group. A dedupe group has `ids` instead. Records left out of every dedupe group are distinct. |
| `p` | Probability that the group is exactly right: same members, nothing missing. Calibrated: across many groups with `p ≈ 0.9`, about 90% are right. |
| `criteria` | Probability that each named condition holds for the group, like Jev's `noul`. Only present when `criteria` was sent. |
| `adjustments[]` | `type` (a name from the request), `on` (the record it applies to, for `per: to/from` and field adjustments), `amount` (amount form; positive = deducted), `field` (field form), `p`. |
| `open` | Unpaid amount per record. Only with `allow_partial`. |
| `residual` | to total − adjustment amounts − open − from total, on the `balance` fields. Only with `balance`. |
| `alternatives` | The next-best groupings of the same records with their `p`, so a reviewer can pick one. |
| `unmatched` | `from` and `to` records in no group, each with a `reason`: `no_candidate` (nothing similar found), `no_match` (similar records judged different), `ambiguous` (two or more groupings too close to call), `over_tolerance` (no allowed explanation closes the gap), `rule_failed`, or `unverified` (no proposal passed the checks). |
| `usage` | `records` sent (context sets included), `candidates` considered, records `settled_by_code` (an exact match code proves, with no model call), the `record_questions` and `group_questions` the learned layer answered (one forward pass each), and `seconds` in all and `seconds_by_layer` (`candidates`, `proposals`, `judgment`, `assignment`, `verification`). |

### Guarantees
- Each key under `answers` is a match ID from the request.
- Every group satisfies its `cardinality` and every rule.
- Within one answer, each record is in at most one group; `confirmed` groups appear unchanged and no
  group holds a `rejected` pair.
- Adjustment types are names from the request, and each amount stays inside its `sign` and limits.
- With a `balance`, `|residual| ≤ tolerance` for every group, and no `open` amount exceeds its record's amount. The exact layers check this, not
  the learned one.
- Ids are never invented. No free text anywhere in the response.

## Using `p`
The API never auto-approves; your code chooses the threshold, as with Jev. Start with the
pattern below and tune the threshold on your own reviewed data:
- `p ≥ 0.95`: post automatically.
- Lower: send to a person with `alternatives` shown, then send their decision back as `confirmed` or `rejected`.
- `unmatched` with `ambiguous` or `over_tolerance`: these are the exceptions worth a person's time first.

## Errors and limits
Same shape as Jev: `400 {"detail": "..."}` for a request that can't be run (unknown set, duplicate id, unparseable typed field,
amount adjustment without a limit), and `422 {"detail": [{ "loc": [...], "msg": "...", "type": "..." }]}` for schema errors.
Limits (records per request, candidates per record) are set from benchmark runs before launch.

## Not in v1
- Consistency across matches. Answers are independent, so one invoice may appear in a payment match and a PO match.
- Groups built from line items. Nested lines are read as context; groups are formed from whole records.
- An async job endpoint for very large sets.
