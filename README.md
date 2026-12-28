# Twiggy Genie

Twiggy Genie is a conversational food-discovery and ordering demonstrator. It
connects a React client to a FastAPI Commerce API through a LangGraph agent and
a first-party Streamable HTTP MCP server. The project addresses the gap between
natural-language food preferences and reliable catalog-backed cart and order
flows: catalog facts, prices, authorization, previews, and placement remain
server controlled.

> **Submission status:** a real Groq-powered frontend flow was reported and
> verified against the isolated PostgreSQL Phase 8 demo environment: restaurant
> discovery, menu retrieval, cart addition and retrieval, order preview,
> explicit customer confirmation, and placement. The synthetic order was
> verified as `PLACED` exactly once; its confirmation was consumed. This is a
> synthetic demonstration order, not a real restaurant order or fulfillment.
> Scripted confirmation and idempotency tests also pass.

## Architecture

```mermaid
flowchart LR
    Customer[Customer] --> UI[React + TypeScript]
    UI -->|JWT chat request + idempotency key| API[FastAPI Commerce API]
    API -->|durable turn, claim, execution fence| DB[(SQLite or PostgreSQL)]
    API -->|short-lived RS256 execution grant| Agent[LangGraph agent]
    Agent -->|model request| Groq[Groq model provider]
    Agent -->|Streamable HTTP + grant| MCP[First-party MCP server]
    MCP -->|authenticated Commerce calls| API
    API --> Catalog[Catalog, cart, preview, confirmation]
    API -->|explicit current-turn approval only| Place[Order placement]
```

The browser's fictional Demo restaurant/menu/cart experience is separate from
Live chat. Live chat uses authenticated API calls. The backend and Commerce
services own customer identity, catalog validation, cart totals, confirmation
state, and durable execution fencing.

## Implemented features

- Authenticated restaurant discovery and menu retrieval with dietary and city
  filters.
- Natural-language catalog lookup, trusted menu selection, cart addition, and
  cart retrieval through the agent/MCP/Commerce path.
- Server-calculated cart totals and Commerce order previews.
- Confirmation-gated order placement: a current authenticated customer turn
  must contain an accepted explicit approval phrase for a valid, owned,
  unexpired, unused preview. Commerce rechecks its one-use confirmation and
  cart snapshot under transaction before placement.
- Authenticated order-placement status lookup for recovery. Uncertain turns are
  not automatically retried.
- Explicit conversational order tracking and cancellation by order UUID. Commerce
  enforces owner visibility, the current execution fence, and cancellation
  eligibility; an uncertain cancellation is never automatically repeated.
- Durable session turn claims, idempotency, execution fences, and short-lived
  RS256 execution grants.
- Responsive React chat with separate scripted Demo mode and authenticated
  Live mode. Restaurant discovery, menus, and cart in the frontend Demo panel
  are fictional; Live catalog/menu/cart panels are not integrated.
- A bounded deterministic restaurant-search fallback for clear, supported,
  read-only requests when Groq is rate-limited or temporarily unavailable. It
  uses the authenticated Commerce-backed MCP tool, labels its source, and does
  not perform menu, cart, preview, placement, tracking, or cancellation actions.
- A small checked-in synthetic catalog used only when explicitly selected for
  local setup or tests.

## Technology

- Python 3.11+, FastAPI, SQLAlchemy, Alembic, Pydantic.
- LangGraph, LangChain, Groq provider integration, and MCP Python SDK with
  Streamable HTTP transport.
- React, TypeScript, Vite, Vitest, and Oxlint.
- SQLite for a quick local setup; PostgreSQL migrations and transaction tests
  are supported when configured and run against a dedicated test database.

## Data model and synthetic catalog

Commerce data includes users and dietary profiles, restaurants, dishes,
shopping carts and cart items, orders and order items, order confirmations,
conversation sessions and turns, active session-turn claims, execution fences,
and audit events. Alembic is the canonical schema setup and upgrade mechanism.
The migration graph has a historical baseline and the current application
head; inspect it with `python -m alembic -c alembic.ini heads`.

`backend/data/synthetic_demo_catalog/` contains fictional, clearly labeled
restaurant and dish records (3 restaurants, 5 dishes). It includes a Pune
vegetarian/Jain-friendly example, a closed restaurant, an allergen example, and
a higher-priced dish. The schema has no per-dish availability flag; the closed
restaurant covers unavailable-venue behavior. These records are not real
businesses, menus, availability, or prices. Import them explicitly; the
importer has a separate default dataset path and must not be run without the
explicit directory below.

## Commerce API and MCP

FastAPI serves authenticated catalog, cart, order-preview, confirmation-gated
placement, status, and other Commerce routes under `/api`. MCP exposes the
agent's first-party tool interface over Streamable HTTP, normally at
`/mcp`. The agent calls MCP tools; MCP forwards authenticated requests to
Commerce. Restaurant and menu reads use actual catalog records. Cart prices and
subtotals are computed by Commerce, not supplied by the model.

Chat's executable tool allowlist includes restaurant search, menu retrieval,
cart addition/view, order preview, confirmation-gated placement, order tracking,
and cancellation. Tracking or cancellation runs only when the current
authenticated customer message explicitly requests that single action and
contains one valid order UUID. Model arguments cannot choose a different order
or trigger cancellation from prior history or tool output. Commerce applies
owner-scoped reads, active execution-grant/fence checks, and cancellation
eligibility under its database transaction. A tracking request advances at most
one due simulated order status; the graph does not poll or request a second
tracking call. Cancellation is allowed only from `PLACED`. If its network result
is uncertain, the assistant says it could not confirm and does not retry. Other
standalone routes may have separate authorization boundaries. Payment and
external fulfillment are not implemented.

If the first Groq call is rate-limited, times out, or receives a provider
server error, Live chat can use a small deterministic fallback for an
unambiguous restaurant listing in a supported city (optionally asking for
vegetarian availability). It also grounds a canonical listing request if the
model replies without retrieving catalog data. The fallback runs the existing
authenticated `search_restaurants` MCP tool and labels its response as
deterministic catalog data. Ambiguous requests, unsupported
dietary/allergen/budget filters, and requests mentioning state-changing actions
do not use fallback. MCP or Commerce failures are reported as unverified
catalog results, never as an empty result set. The fallback does not use
fabricated model output.

## Authentication and security

Customer API authentication uses a bearer JWT. The evaluation-token endpoint is
for local development/demo identities only; it creates a backend user and
profile and is not a production login system. It returns 404 unless
`ENVIRONMENT=development`; the application defaults to production. The optional delivery point is
validated and saved in that identity's profile. Tokens are kept in browser
memory by the frontend and disappear on refresh.

Execution grants are separate internal RS256 credentials. The backend signs
them with a private key and MCP/Commerce verify with configured public keys.
Grants bind a server-created execution identity to an active durable fence;
verification alone does not replace checking the authoritative fence. Keys,
customer JWT secrets, and provider API keys must remain outside Git. CORS uses
explicit configured origins and does not replace authentication.

Chat requests use an idempotency UUID. A completed duplicate can replay the
saved response; network uncertainty is not automatically retried. Failed or
uncertain turns retain conservative state and may require a new conversation or
authenticated status check. Internal reconciliation is not a public operator
endpoint. MCP/Commerce enforcement applies only at the specifically integrated
boundaries; do not infer broader enforcement from the chat flow.

## Confirmation-gated order lifecycle

1. Customer reviews a cart and asks for a preview.
2. Commerce validates the cart and optional authenticated profile delivery
   point, then stores a short-lived one-use confirmation bound to the cart
   snapshot. A preview is not an order.
3. The customer explicitly approves the current preview in an authenticated
   chat turn. Model-generated flags or arguments cannot authorize placement.
4. The application selects the owner's current confirmation; Commerce checks
   expiry, consumption, ownership, cart snapshot, and execution fence and
   atomically places at most one order for that confirmation.
5. If an outcome is uncertain, no automatic retry occurs; use authenticated
   placement-status recovery where available.

No payment is taken and no external delivery is arranged. Scripted tests verify
placement and duplicate prevention. The reported live run also completed one
real Groq-powered placement against the isolated synthetic PostgreSQL demo
catalog. It verified one `PLACED` synthetic order for D9002 × 2 at ₹165 each,
with ₹0 delivery fee, ₹0 tax, and ₹330 total; the associated confirmation was
consumed. The live result is specific to that isolated demonstration and does
not establish availability, price, or fulfillment for real restaurants.

## Windows PowerShell quick start

### Prerequisites and install

Install Python 3.11+, Node.js 22 LTS (Vite 8 requires Node 22.12+), and OpenSSL
or another local RSA-key tool. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt -r agent\requirements.txt -r mcp_server\requirements.txt
Copy-Item backend\.env.example backend\.env
Copy-Item agent\.env.example agent\.env
Copy-Item frontend\.env.example frontend\.env.local
Push-Location frontend
npm ci
Pop-Location
```

All `.env` files are local and ignored. Set a fresh random `JWT_SECRET_KEY` in
`backend/.env`; do not use the example placeholder. Keep `GROQ_API_KEY` and a
supported `GROQ_MODEL` in `agent/.env`. Never put credentials in Vite variables.
The environment examples document variable names. For a local SQLite setup,
set in `backend/.env`:

```dotenv
ENVIRONMENT=development
DATABASE_URL=sqlite+pysqlite:///./twiggy_genie.db
MCP_SERVER_URL=http://127.0.0.1:8001/mcp
CORS_ALLOWED_ORIGINS=["http://localhost:5173"]
```

The SQLite path is relative to the backend process working directory. This
quick start creates a new local database; do not point it at an existing
application database unless you have a verified consistent backup and have
explicitly authorized migration.

### Migrate and import synthetic data

From the repository root with the intended local backend environment loaded:

```powershell
python -m alembic -c alembic.ini upgrade head
python -m backend.scripts.import_dataset --dataset-dir backend/data/synthetic_demo_catalog
```

The explicit path is important: do not omit `--dataset-dir` because the
importer's historical default is a separately supplied local dataset. The
synthetic import is idempotent. Verify the current revision with
`python -m alembic -c alembic.ini current`.

### Configure local RS256 keys

Create a throwaway local key pair outside the repository. These commands do
not print key contents:

```powershell
$keyDir = Join-Path $env:TEMP "twiggy-genie-local-keys"
New-Item -ItemType Directory -Force $keyDir | Out-Null
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out (Join-Path $keyDir "execution-private.pem")
openssl pkey -in (Join-Path $keyDir "execution-private.pem") -pubout -out (Join-Path $keyDir "execution-public.pem")
```

The FastAPI process needs `EXECUTION_GRANT_PRIVATE_KEY`,
`EXECUTION_GRANT_ACTIVE_KID`, and `EXECUTION_GRANT_PUBLIC_KEYS`. MCP needs the
active key ID and public-key mapping; Commerce uses the same public verifier
registry. The backend `.env.example` and service config list the complete
settings. Keep the private key only in the temp key directory and process
environment. Use the same public key and key ID across the local service
processes.

### Start FastAPI, MCP, and frontend

Start each in its own PowerShell window from the repository root. Before
starting FastAPI, load the private key and public registry into that window's
environment, then run:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

For MCP, set `COMMERCE_API_BASE_URL=http://127.0.0.1:8000` and the matching
public execution-grant registry, then run:

```powershell
python -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8001
```

For React:

```powershell
Push-Location frontend
npm run dev
Pop-Location
```

Check `http://127.0.0.1:8000/health` and
`http://127.0.0.1:8001/health`. The MCP Streamable HTTP endpoint is
`http://127.0.0.1:8001/mcp`. Ensure backend CORS includes the exact Vite origin
shown in the terminal. In the UI, explicitly use **Dev access** to create a
temporary identity. Enter both delivery coordinates or neither. Select Live
only after identity creation.

If local environment configuration is already loaded by a launcher, use that
launcher rather than copying secrets into shell history or documentation. Do
not print environment values when diagnosing configuration.

### Optional PostgreSQL setup

Use a dedicated local database and role; do not repoint a working application
database. Install/configure PostgreSQL separately, then set `DATABASE_URL` to a
`postgresql+psycopg` URL for that explicitly created database. Keep the URL in
ignored `backend/.env` or a secure process environment. Run Alembic against
that target and verify `current`/`heads`. The opt-in migration/concurrency test
suite uses `TEST_POSTGRES_URL` only, requires a dedicated disposable test
database and its marked-schema safety checks, and never falls back to
`DATABASE_URL`. PostgreSQL runtime behavior must be tested against a real
server; SQLite results alone do not establish it.

## Example natural-language workflow

With the synthetic catalog imported and a development identity created, try:

1. “Find Jain-friendly vegetarian restaurants in Pune.”
2. “Show me the menu for Fictional Sprout Kitchen.”
3. “Add two Fictional Garden Rice Bowls from Fictional Sprout Kitchen to my
   cart.”
4. “Show my current cart.”
5. “Preview my current cart using my saved delivery location. Do not place the
   order.”

The expected synthetic cart example is D9002 × 2 with an illustrative test
subtotal of ₹330 when those fixture prices are loaded. A preview is not a
placement. To explore placement, use the scripted tests in an isolated
temporary database; do not infer live placement from this example.

## Automated tests

With the Python virtual environment active, run backend and agent tests from
the root:

```powershell
python -m pytest tests agent/tests -q
python -m pip check
```

Frontend checks:

```powershell
Push-Location frontend
npm run build
npm run lint
npm run test
Pop-Location
```

The authenticated chat/order-flow regressions use temporary databases and
scripted model/MCP responses. They demonstrate deterministic security and
state behavior, not live Groq or independent live MCP verification. PostgreSQL
tests are opt-in via `TEST_POSTGRES_URL`; a skipped PostgreSQL test is not a
pass for PostgreSQL behavior. See `DEMO.md` for a short walkthrough and
evidence notes.

## Known limitations

- The successful live Groq run is a point-in-time demonstration. Provider
  quota, credentials, and service availability can change; do not make repeated
  requests after an uncertain turn.
- Live verification covered the isolated synthetic PostgreSQL demo database.
  It is not production deployment or real-world restaurant/fulfillment
  verification.
- The Phase 8 PostgreSQL demo database and earlier user data are separate from
  the test fixtures. Do not reuse, reset, or migrate them during a fresh demo
  setup without authorization and a verified backup.
- Frontend restaurant/menu/cart panels are fictional demo-only. Live catalog,
  menu, and cart panel integration is unavailable; Live chat can use backend
  tools when services and credentials are configured.
- The unrestricted evaluation-token endpoint remains disabled outside
  development. Restricted hosted Demo access is a shared-code demonstration,
  not general customer authentication. Each successful login creates a new
  synthetic user and a short-lived in-memory browser session. Synthetic user
  records are not automatically deleted.
- No payment or external fulfillment is implemented. Chat cancellation and
  tracking tools and public operator reconciliation are unavailable.
- Do not assume all standalone Commerce writes are execution-grant protected;
  enforcement is scoped to the integrated boundaries described in
  `ARCHITECTURE.md`.

## GitHub submission and demo

Repository: [Avishkar036/TwiggyGenie](https://github.com/Avishkar036/TwiggyGenie)

For a submission/demo, clone the feature branch, follow the setup above, use
only the explicitly selected synthetic catalog, and capture screenshots of
restaurant discovery, menu, cart, and preview. Show scripted test evidence
separately from live-model outcomes. Never include `.env` files, tokens, key
material, database files, or private datasets in a submission. See `DEMO.md`.
For Render and Vercel settings, deployment environment variables, and the safe
database setup sequence, see [DEPLOYMENT.md](DEPLOYMENT.md).

## Restricted hosted Demo authentication (Phase 10A)

Offline **Demo** mode remains scripted and requires no credentials. **Live**
mode requires the separately configured restricted demo access code. The
browser sends it only in the JSON body of `POST /api/auth/demo-login`; it is
not included in a URL, Vite variable, source file, or application log. FastAPI
checks its SHA-256 digest against `DEMO_AUTH_ACCESS_CODE_SHA256` using a
constant-time digest comparison. Configure a high-entropy random code, not a
memorable password. Failed attempts share one deployment-wide PostgreSQL
counter protected by a database row lock. The default limit is 60 failures per
five-minute window. This avoids trusting caller-controlled forwarding headers
or proxy-dependent client addresses. The global budget can still temporarily
throttle all demo visitors after sustained failures; it is not a per-person
limit. The high-entropy code, shared throttle, short JWT lifetime, and
operational monitoring work together to limit guessing without proxy-header
trust.

After login, the API creates a distinct synthetic user and returns a 15-minute
JWT by default. The browser retains the JWT only in React memory. Sign out,
expiry, or refresh clears it. An authenticated user can save a synthetic
delivery point through `PUT /api/profile/delivery-location`; the response does
not echo the coordinates, and the agent receives only server-controlled
trusted profile configuration. A successful demo login does not approve or
place an order. Existing explicit approval, one-use confirmation, grant, fence,
snapshot and idempotency requirements remain in force.

`POST /api/eval/token` remains hidden with HTTP 404 outside explicitly
configured development. Do not enable `ENVIRONMENT=development` on Render.
Hosted demo authentication is disabled by default and returns 404 unless
`DEMO_AUTH_ENABLED=true` and a valid server-side verifier are configured.
See the Phase 10A section in `ARCHITECTURE.md` and `DEPLOYMENT.md` for
configuration and migration steps.
