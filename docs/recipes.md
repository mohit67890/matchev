# Recipes

Copy-paste match specs for common business cases. Each goes under `matches` in a request (see **api.md**). Rename the
sets and fields to yours and adjust the limits to your policy. Then check the thresholds on a few hundred of your own reviewed
records before you automate anything.

## Bank reconciliation
Bank statement lines against ledger entries. One deposit often covers several entries, and fees are netted.

```json
"bank_rec": {
  "from": "bank_lines",
  "to": "ledger",
  "cardinality": "N:M",
  "instructions": "Match each bank statement line to the ledger entries it records.",
  "criteria": {
    "description": "The bank narration refers to the same counterparty or reference as the ledger entry.",
    "timing": "The bank date is within a few business days of the ledger date."
  },
  "rules": ["from.currency = to.currency", "from.date within 10d of to.date"],
  "balance": { "from": "amount", "to": "amount" },
  "adjustments": {
    "bank_fee":   { "instructions": "Charge deducted by the bank or card processor.", "max_pct": 0.03, "of": "amount" },
    "fx_rounding": { "instructions": "Rounding on currency conversion.", "sign": "either", "max": 5 }
  },
  "tolerance": 0.01
}
```

## Cash application
Customer payments against open invoices, with withholding, fees and part-payments. The full example in **api.md** is this
recipe.

## Customer or vendor dedupe
One list that contains the same company or person more than once.

```json
"vendor_dedupe": {
  "from": "vendors",
  "to": "vendors",
  "instructions": "Group the records in `vendors` that are the same legal entity.",
  "criteria": {
    "same_entity": "Same registered business; a matching `tax_id` is strong evidence, a shared surname alone is not."
  },
  "adjustments": {
    "renamed": { "instructions": "Name written differently or changed (abbreviation, legal suffix, rebrand).", "field": "name" },
    "moved":   { "instructions": "Address changed or written differently.", "field": "address" }
  }
}
```

Merging the records is up to your code: the answer only says which records are the same.

## Product or SKU mapping
Your catalogue against a supplier's or a marketplace's.

```json
"sku_map": {
  "from": "supplier_items",
  "to": "catalogue",
  "cardinality": "1:1",
  "instructions": "Match each supplier item to the catalogue product that is the same item.",
  "criteria": {
    "same_item": "Same product, brand and model. A different size, colour, pack count or edition is a different item.",
    "identifiers": "GTIN, MPN or model numbers agree when both records have them."
  }
}
```

## Three-way match (PO, goods receipt, invoice)
Two specs in one request over the same sets. Answers are independent in v1, so check in your code that each invoice and receipt
point to the same PO.

```json
"invoice_to_po": {
  "from": "invoices",
  "to": "purchase_orders",
  "cardinality": "N:1",
  "instructions": "Match each supplier invoice to the purchase order it bills against.",
  "criteria": {
    "items": "Invoice lines correspond to PO lines; same SKU in a different size is a different item.",
    "quantity": "Invoiced quantity does not exceed ordered quantity."
  },
  "rules": ["from.supplier_id = to.supplier_id", "from.currency = to.currency"],
  "balance": { "from": "total", "to": "total" },
  "adjustments": {
    "freight":   { "instructions": "Freight or delivery charge added by the supplier.", "sign": "add", "max": 2000 },
    "price_variance": { "instructions": "Unit price differs from the PO within agreed tolerance.", "sign": "either", "max_pct": 0.02, "of": "total" }
  },
  "allow_partial": true
},
"receipt_to_po": {
  "from": "goods_receipts",
  "to": "purchase_orders",
  "cardinality": "N:1",
  "instructions": "Match each goods receipt to the purchase order it delivers against.",
  "rules": ["from.supplier_id = to.supplier_id"]
}
```

## Intercompany reconciliation
Entries booked by two group companies against each other, often in different currencies.

```json
"intercompany": {
  "from": "entity_a_entries",
  "to": "entity_b_entries",
  "cardinality": "N:M",
  "instructions": "Match each entry booked by entity A to the entries entity B booked for the same transaction.",
  "criteria": {
    "same_transaction": "Same underlying invoice, loan or charge, by reference, description and timing."
  },
  "rules": ["from.date within 31d of to.date"],
  "balance": { "from": "amount_group_currency", "to": "amount_group_currency" },
  "adjustments": {
    "fx_difference": { "instructions": "Difference from booking at different exchange rates or dates.", "sign": "either", "max_pct": 0.02, "of": "amount_group_currency" }
  },
  "allow_partial": true
}
```

## KYC or watchlist screening
Customers against a sanctions or watchlist. Recall matters more than precision here, and a person makes every decision.

```json
"screening": {
  "from": "customers",
  "to": "watchlist",
  "cardinality": "1:N",
  "instructions": "Find the watchlist entries that may be the same person or organisation as each customer.",
  "criteria": {
    "name": "Names agree allowing for transliteration, word order, initials and aliases.",
    "identifiers": "Date of birth, nationality or registration number agree when both records have them."
  },
  "adjustments": {
    "transliterated": { "instructions": "Name spelled differently across scripts or languages.", "field": "name" }
  }
}
```

Send every group to a reviewer, whatever its `p`. Use `p` to order the queue, never to clear a hit automatically.
