# Twiggy Genie frontend

Responsive React + TypeScript chat UI built with Vite. Offline Demo mode uses
scripted responses. Explicit Live mode connects to the authenticated FastAPI
chat endpoint after restricted demo-code sign-in.

## Local development

```powershell
cd frontend
npm install
npm run dev
```

Vite prints the local URL (normally `http://localhost:5173`). Other checks:

```powershell
npm run build
npm run lint
npm run test
```

Copy `.env.example` to `.env.local`; it contains only the
backend URL (`VITE_API_BASE_URL=http://localhost:8000`). Configure the backend's
ignored `backend/.env` with
`CORS_ALLOWED_ORIGINS=["http://localhost:5173"]`, or set that variable in the
backend process environment. CORS accepts only those explicit origins and does
not replace JWT authentication.

The mode selector starts in **Demo**. Demo remains local and deterministic; it
does not claim to search live restaurants or place orders. Choose **Live** to
use the authenticated API. Live sending stays disabled until you explicitly
open **Demo access** and submit the restricted access code. This calls
`POST /api/auth/demo-login`; the backend checks its server-side code digest,
creates a fresh synthetic user, and returns a short-lived JWT. This is a
shared-code demo gate, not general customer registration. The code is never
stored in a Vite variable or URL, and the token stays in React memory only.
The unrestricted `POST /api/eval/token` endpoint remains disabled outside
development. A signed-in demo user can optionally save a bounded synthetic
delivery location through the authenticated `PUT /api/profile/delivery-location`
endpoint; the response does not echo coordinates, and they are not sent to the
model. Demo identities are separate and do not share cart or conversation
ownership.

The token and the current Live conversation/session ID remain in React memory
only. They are not stored in browser storage, cookies, or URLs. Refresh, clear,
or replace the token to discard them. Replacing the token also clears the Live
conversation so another identity cannot reuse its session or idempotency keys.
Demo and Live histories are separate. A new chat clears the selected mode's
visible in-memory history; it does not delete a backend session.

Each Live user turn sends only `{message}` or `{message, session_id}`, along
with the bearer, JSON content type, and a UUID `Idempotency-Key`. A follow-up
uses the session ID returned by the backend. Requests are not automatically
retried. After a network or 503 failure, **Retry same turn** resends the exact
in-memory body and same key. Other failures do not offer an automatic retry;
409 means the backend turn may be in progress or unresolved. Follow-up turns
stay blocked until the same-key retry succeeds or you explicitly choose
**Start new chat**. That action clears only the browser's visible in-memory
conversation and session reference. It does not cancel or undo the earlier
backend turn or any Commerce side effects, and it never calls a cancellation
endpoint. Use it only when you deliberately want a separate conversation. A
completed duplicate response is displayed once.

A 401 immediately removes the rejected token from React state and requires a
new explicit development identity. A 404 does not recreate the unavailable
session; choose **Start new chat** to deliberately begin a separate one. A 422
shows a safe invalid-request message. Network and 503 failures retain the
original immutable request and key for explicit same-key retry; edits to the
composer cannot change that retry. No failed request is shown as a successful
assistant response. If the page refreshes, identity, session, conversation,
and pending retry data are lost. The UI cannot recover or determine the outcome
of an uncertain turn after refresh, so do not assume it had no backend effects.

`src/services/chatApi.ts` implements the typed authenticated chat boundary.
`src/services/demoAuth.ts` contains code-based demo login and profile-location
requests. `VITE_API_BASE_URL` is a URL only, never a place for tokens or private
backend secrets. Demo login is disabled unless `DEMO_AUTH_ENABLED=true` and a
server-only `DEMO_AUTH_ACCESS_CODE_SHA256` digest is configured. Failed
attempts are stored in migration table `demo_auth_rate_limits` and serialized
across backend workers with database row locks. Configure trusted proxy
handling correctly so the ASGI client address is reliable; otherwise visitors
may share a rate-limit bucket. Live mode can display confirmation-gated order placement after a
Commerce preview; the customer must send the exact displayed confirmation phrase
in that conversation. The backend checks the current preview, owner, and signed
execution fence again. No payment or external fulfillment is performed.
Cancellation and tracking remain excluded from the chat allowlist, and operator
reconciliation remains internal-only. A
cart-add call is accepted only after a real `get_menu` result in the current
owner's conversation and an explicit dish-name selection in the latest customer
message. An order preview uses the optional validated delivery point saved on the
authenticated profile. Without one, the assistant reports that the profile needs
a delivery location; it does not invent coordinates or call Commerce.

## Restaurant discovery panel

The collapsible Restaurant discovery panel is deliberately local-demo-only.
It searches and filters a small fictional fixture in memory; the fixture is
marked as fictional and its sample ratings are not real reviews. It makes no
backend request. In Live mode the panel shows that live restaurant discovery
is not connected, and it never displays the demo fixtures as API results.

The frontend types document the verified Commerce contract for later work:
authenticated `GET /api/restaurants` accepts optional `city`, `cuisine`,
`veg_available`, `min_rating`, `skip`, and `limit` query parameters and returns
`RestaurantRead` records with `id`, `name`, `city`, `cuisine`, `description`,
`lat`, `lng`, `rating`, `open_hours`, `is_open`, and `price_band`. Decimal JSON
fields `lat`, `lng`, and `rating` are strings. The current local panel has no
search query endpoint parameter and does not call this Commerce route.

Selecting a Demo restaurant opens a separate fictional menu fixture linked by
its local `demo-restaurant-*` ID. Demo dish names, descriptions, category
groups, dietary indicators, and INR prices are marked as fictional. Some demo
restaurants intentionally have an empty menu. The Live panel remains
unavailable and does not send these local IDs to Commerce. No cart, checkout,
or order action is offered.

The verified authenticated `GET /api/restaurants/{restaurant_id}/menu` route
returns `{ restaurant, dishes }`. Its nested `DishRead` fields are `id`,
`restaurant_id`, `name`, `veg_type` (`veg`, `egg`, or `nonveg`),
`jain_friendly`, `spice_level`, `allergens`, `price`, `prep_minutes`, and
`rating`; `price` and `rating` are JSON strings because they are Decimals.
The endpoint supports optional `veg_type`, `jain_friendly`, `max_price`,
`max_spice_level`, `skip`, and `limit` filters. The backend schema has no dish
description or category fields; those exist only in the local Demo fixture.

## Demo cart

Demo menu dishes can be added to a fictional cart held only in React memory.
It shows one restaurant at a time, quantities, removal, a confirmed clear, and
a subtotal calculated from fixture decimal strings as integer paise. Adding a
dish from another demo restaurant asks before replacing the current items.
Every line and subtotal is labeled illustrative; there is no checkout, payment,
order, cancel, or tracking action. The cart is cleared when switching to Live
mode (the mode-keyed UI remounts) or refreshing the page. Returning to Demo
starts with an empty cart. No demo ID or cart state is sent to chat or Commerce.

For a future Live cart, Commerce currently exposes authenticated `GET
/api/cart`, `POST /api/cart/items`, `PATCH /api/cart/items/{item_id}`, and
`DELETE /api/cart/items/{item_id}`. The GET can create an empty active cart.
`CartAddItemRequest` accepts only a real catalog `dish_id` matching `D` plus
four digits and a strict positive integer `quantity`; the backend uses the
catalog price, not a client price. `CartResponse` contains cart IDs, owner,
status, version, timestamps, restaurant ID (nullable), items (ID, dish ID,
quantity, unit-price snapshot), subtotal, and validation warnings. Decimal
unit prices and subtotal serialize as JSON strings. Only real Live catalog IDs
and requested quantities could map to cart writes later; fictional fixture IDs
and sample prices are not compatible or authoritative.

## Integration test coverage

Run the React integration tests with `npm run test`. They render the actual
React components in jsdom and use a mocked HTTP transport; this is not a full
browser or Playwright test. From the repository root, run
`python -m pytest -q tests/test_chat_frontend_integration.py tests/test_cors.py`
in an environment containing the backend and agent test dependencies. The
FastAPI tests exercise real ASGI request handling, evaluation-token issuance,
JWT validation, and persistence against a pytest temporary SQLite database.
The graph is mocked and emits explicitly marked test data, so no Groq, MCP, or
Commerce service is contacted. The tests do not use or modify `twiggy_genie.db`.
