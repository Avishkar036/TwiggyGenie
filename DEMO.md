# Twiggy Genie demo guide

## 3–5 minute walkthrough

1. **Set the context (30 seconds).** Explain that the checked-in catalog is
   synthetic and fictional. Show the app in Demo mode and point out that its
   scripted chat and local restaurant/menu/cart panels are not live Commerce
   results.
2. **Show discovery and menu (45 seconds).** Search “pizza in Pune” or filter
   by city/cuisine, open a fictional restaurant, and show its fictional menu.
   Mention that no backend request is made by the frontend Demo browsing
   panels.
3. **Show the authenticated boundary (45 seconds).** In a locally configured
   instance, explicitly create a temporary Dev access identity. Explain that
   it is not a production account and that the token is held in browser memory.
   Switch to Live only when FastAPI, MCP, Groq quota, and the synthetic backend
   catalog are available.
4. **Show catalog-backed chat (60–90 seconds).** Use the example sequence
   below. Point to actual catalog/menu results, then show the cart and
   Commerce-calculated preview. Do not claim a live result unless it appears in
   the actual run.
5. **Explain placement safety (45 seconds).** A preview is not an order. A
   separate exact authenticated approval is required for placement. Show the
   previously verified synthetic PostgreSQL demo result described below. Do
   not place another order during this walkthrough.

## Example prompts

Use a fresh local synthetic development identity and session:

- “Find Jain-friendly vegetarian restaurants in Pune.”
- “Show me the menu for Fictional Sprout Kitchen.”
- “Add two Fictional Garden Rice Bowls from Fictional Sprout Kitchen to my
  cart.”
- “Show my current cart.”
- “Preview my current cart using my saved delivery location. Do not place the
  order.”

The synthetic fixture includes D9002, Fictional Garden Rice Bowl, at a sample
unit price of ₹165. Two units total ₹330 in fixture-backed local runs. These
are fictional demonstration values, not real menu availability or a promise
about a running database. If saved coordinates are absent, the application
should report that a trusted profile delivery location is needed; never invent
coordinates.

## Confirmation-gated placement evidence

The user verified a real Groq-powered frontend flow against the isolated
PostgreSQL database `twiggy_genie_phase8_demo`: discovery, menu retrieval,
adding D9002 × 2, cart retrieval, preview, explicit customer confirmation, and
placement. Database verification showed exactly one matching synthetic order
with status `PLACED`, D9002 quantity 2, unit price ₹165, ₹0 delivery fee, ₹0
tax, and ₹330 total. The associated one-use confirmation was linked and
consumed. This was one controlled synthetic demonstration order; it does not
represent a real restaurant order, payment, or delivery. The order identifier
and customer-specific details are intentionally omitted here.

Automated placement coverage is scripted and isolated. It verifies that an
explicit current-turn approval for a valid one-use preview can create exactly
one order, that duplicate confirmation does not create a second order, that
Commerce consumes the confirmation and checks the cart snapshot, and that
authenticated placement status can be used for recovery. The live result above
is separate evidence from those scripted tests. Do not repeat placement for
this demonstration.

Example focused verification command from the repository root:

```powershell
python -m pytest -q tests/test_chat_order_placement_flow.py
```

For all automated checks, use the commands in `README.md`. PostgreSQL-specific
tests require `TEST_POSTGRES_URL` and a dedicated disposable test database;
skipped tests are not evidence of a PostgreSQL pass.

## Safety and limitations

- No payment or external delivery fulfillment is performed.
- Do not replay an UNCERTAIN turn. It may have produced an external effect.
- There is no automatic retry of uncertain placement.
- Evaluation identity is development-only and temporary; local user records
  are not automatically deleted.
- Frontend Demo discovery/menu/cart data is fictional. Live catalog/menu/cart
  panel integration is unavailable.
- The successful live run is point-in-time evidence from the isolated
  synthetic PostgreSQL demo database. Provider quota and service availability
  may change.
- Do not retry an uncertain operation or place another order as part of this
  guide. A live placed order was verified once as described above.

## Suggested screenshots

1. Demo-mode empty chat and the visible Demo label.
2. Demo restaurant search results with the fictional-data label.
3. A fictional restaurant's menu view.
4. Demo cart with quantities and illustrative subtotal, clearly labeled.
5. Live chat showing actual synthetic catalog results, only if a fresh isolated
   run succeeds; redact account identifiers and do not show tokens.
6. A preview response with no private coordinates or confirmation credential.
7. Test output showing scripted placement coverage, with its scripted nature
   stated in the caption.
8. If a screenshot of the completed live synthetic order is used, redact the
   order identifier and any customer-specific information; label it as
   synthetic demo data.
