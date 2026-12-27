# Twiggy Genie

Twiggy Genie is a React chat UI, FastAPI Commerce API, Streamable HTTP MCP
server, and LangGraph agent. The Commerce API is authoritative for catalog,
cart, pricing, dietary checks, availability, and order previews. Local demo
catalog records below are synthetic and fictional.

## Prerequisites

- Windows PowerShell, Python 3.11+, and Node.js 22 LTS (22.12+ for Vite 8).
- A Groq API key for live model chat. Automated tests use scripted models;
  there is no supported offline runtime chat mode.
- OpenSSL for a local RS256 key pair (or another trusted way to create RSA
  keys). Do not put private keys in Git.

## Install

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt -r agent\requirements.txt -r mcp_server\requirements.txt
Copy-Item backend\.env.example backend\.env
Copy-Item agent\.env.example agent\.env
Copy-Item frontend\.env.example frontend\.env.local
Set-Location frontend
npm ci
Set-Location ..
```

Edit the ignored `backend/.env` for local SQLite and browser CORS:

```dotenv
DATABASE_URL=sqlite+pysqlite:///./twiggy_genie.db
JWT_SECRET_KEY=<a fresh random value of at least 32 bytes>
MCP_SERVER_URL=http://127.0.0.1:8001/mcp
CORS_ALLOWED_ORIGINS=["http://localhost:5173"]
```

Generate a JWT value locally with
`python -c "import secrets; print(secrets.token_urlsafe(48))"`; put it in the
ignored env file and do not commit that file. The API rejects the example
placeholder. Keep `GROQ_API_KEY` and `GROQ_MODEL` in ignored `agent/.env`.
`frontend/.env.local` only needs the non-secret
`VITE_API_BASE_URL=http://localhost:8000`.

## Fresh database and synthetic catalog

Alembic is the schema installer. For a new local database, run from the root
after setting `DATABASE_URL` in `backend/.env`:

```powershell
python -m alembic -c alembic.ini upgrade head
python -m backend.scripts.import_dataset --dataset-dir backend/data/synthetic_demo_catalog
```

The second command explicitly selects the checked-in synthetic fixture. It is
idempotent and does not change production defaults; without `--dataset-dir`,
the importer retains its separately supplied `twiggy_genie_v1/` default. The
synthetic fixture contains fictional restaurants and menu entries, a vegetarian
Jain-friendly cart path, allergens, a higher-priced dish for budget checks, and
a restaurant marked closed. The Commerce schema has no per-dish availability
field. See `backend/data/synthetic_demo_catalog/README.md`.

For an existing database, first verify its Alembic revision and make a
consistent backup. Revision `20261226_09` only adds nullable profile coordinate
columns and checks, but do not run migrations against an existing application
database without a verified backup and explicit authorization. Do not run
`create_all()` as a substitute for Alembic.

## Local RS256 execution-grant keys

The backend signs short-lived grants; MCP and Commerce verify them with public
keys. These are separate from the customer JWT secret. Make a throwaway key
pair outside the repository:

```powershell
$keyDir = Join-Path $env:TEMP "twiggy-genie-local-keys"
New-Item -ItemType Directory -Force $keyDir | Out-Null
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out (Join-Path $keyDir "execution-private.pem")
openssl pkey -in (Join-Path $keyDir "execution-private.pem") -pubout -out (Join-Path $keyDir "execution-public.pem")
```

The backend process needs `EXECUTION_GRANT_PRIVATE_KEY`,
`EXECUTION_GRANT_ACTIVE_KID=local-dev`, and
`EXECUTION_GRANT_PUBLIC_KEYS` containing a JSON object mapping `local-dev` to
the public PEM. MCP needs the active key ID and the same public-key mapping;
Commerce uses the same public verifier configuration. The commands below load
these values in each process without storing them in Git. Use three separate
PowerShell windows.

## Start the local services

**Window 1 — Commerce/FastAPI** (from repository root; `backend/.env` supplies
database, customer JWT, MCP URL, and CORS settings):

```powershell
$keyDir = Join-Path $env:TEMP "twiggy-genie-local-keys"
$env:EXECUTION_GRANT_PRIVATE_KEY = Get-Content (Join-Path $keyDir "execution-private.pem") -Raw
$env:EXECUTION_GRANT_ACTIVE_KID = "local-dev"
$pem = (Get-Content (Join-Path $keyDir "execution-public.pem") -Raw).Trim()
$env:EXECUTION_GRANT_PUBLIC_KEYS = @{ "local-dev" = $pem } | ConvertTo-Json -Compress
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Window 2 — MCP** (from repository root):

```powershell
$keyDir = Join-Path $env:TEMP "twiggy-genie-local-keys"
$env:COMMERCE_API_BASE_URL = "http://127.0.0.1:8000"
$env:EXECUTION_GRANT_ACTIVE_KID = "local-dev"
$pem = (Get-Content (Join-Path $keyDir "execution-public.pem") -Raw).Trim()
$env:EXECUTION_GRANT_PUBLIC_KEYS = @{ "local-dev" = $pem } | ConvertTo-Json -Compress
python -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8001
```

**Window 3 — React**:

```powershell
Set-Location frontend
npm run dev
```

Check `http://127.0.0.1:8000/health` and `http://127.0.0.1:8001/health`.
In the UI, open **Dev access**, create a temporary evaluation identity, and
optionally enter both delivery coordinates for order preview. Then select Live.
The synthetic end-to-end path is: search vegetarian food in Pune, ask to add
**Synthetic Paneer Tikka Plate** or **Fictional Garden Rice Bowl** from the
displayed menu, then request a cart preview. The frontend's restaurant discovery
panel and cart remain separate fictional UI demos; only chat tools call
Commerce. Preview does not place an order or take payment.

## Verification

```powershell
python -m pytest tests agent/tests -q
python -m pip check
Set-Location frontend
npm run build
npm run lint
npm run test
```

The authenticated ASGI chat-flow regression uses a temporary SQLite database,
scripted model replies, and a mocked MCP transport. It verifies grant context,
profile location handling, and durable chat state, but it is not a live Groq,
MCP, or Commerce smoke test. PostgreSQL tests require the explicitly configured
disposable `TEST_POSTGRES_URL`; skipped PostgreSQL tests are not evidence of
PostgreSQL verification.

## Current boundaries

- Evaluation identities are development-only, not production login accounts.
- Chat order placement is gated by the exact current-turn confirmation of a
  valid Commerce preview. Commerce rechecks the one-use cart snapshot and active
  execution fence. No payment or external fulfillment is performed.
  cancel_order and track_order remain excluded from the chat allowlist.
- Operator reconciliation is internal-only; no public operator endpoint exists.
- RS256 grants reach MCP and protected cart writes. Other Commerce mutation
  routes retain their separate authorization paths; this is not a claim that
  every Commerce operation requires a grant.
- Frontend Demo restaurants, menus, and cart are fictional. Live catalog, menu,
  and cart panels are unavailable; chat uses the real API when configured.
