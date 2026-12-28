# Render and Vercel deployment guide

This guide is for a new online deployment. It does not migrate or seed any
existing local database. Do not run migrations until the new Render database's
name and identity have been verified in the dashboard and by a read-only query.

## Service layout

Create a new Render PostgreSQL database, a FastAPI Python web service, a
separate Python MCP service, and a Vercel static frontend. Put the Render
services in the same workspace and region. Use actual provider-generated
addresses from each service's Connect panel. This guide does not invent
deployment URLs. The MCP web service is public in this layout, so its tools
must be called with the customer bearer; protected writes also require the
short-lived execution grant. Use HTTPS for both service URLs.

## FastAPI on Render

Connect the repository and select branch `feature/phase-5d-signed-execution-grants`.

| Render setting | Value |
| --- | --- |
| Runtime | Python 3 |
| Root Directory | Repository root (leave blank when that is the default) |
| Python version | `3.14.10`, also pinned in `.python-version` |
| Build Command | `pip install -r backend/requirements.txt -r agent/requirements.txt -r mcp_server/requirements.txt` |
| Start Command | `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/health` |

Set `ENVIRONMENT=production`. The application defaults to production. The
developer-only evaluation token endpoint returns 404 unless the environment is
explicitly `development`.

### FastAPI environment variables

| Variable | Configuration |
| --- | --- |
| `ENVIRONMENT` | `production` |
| `DATABASE_URL` | New Render Postgres **Internal Database URL**, adapted to `postgresql+psycopg://` for the installed psycopg 3 driver |
| `JWT_SECRET_KEY` | Generate a unique, high-entropy secret in Render; never reuse a local or grant key |
| `MCP_SERVER_URL` | Actual MCP internal URL plus `/mcp`, e.g. `http://<actual-mcp-host>:10000/mcp` when Render shows that internal address |
| `GROQ_API_KEY` | Groq credential stored only as a Render secret |
| `GROQ_MODEL` | Supported model identifier |
| `EXECUTION_GRANT_PRIVATE_KEY` | RS256 private PEM, set only on FastAPI as a secret/multiline value |
| `EXECUTION_GRANT_ACTIVE_KID` | Chosen key ID shared with MCP |
| `EXECUTION_GRANT_PUBLIC_KEYS` | JSON mapping of that key ID to its matching public PEM |
| `CORS_ALLOWED_ORIGINS` | JSON array of exact HTTPS Vercel/custom origins after they are known |

Optional application values keep their validated defaults: `APP_NAME`,
`JWT_ACCESS_TOKEN_EXPIRE_SECONDS`, `JWT_ISSUER`, `JWT_AUDIENCE`,
`EXECUTION_GRANT_LIFETIME_SECONDS` (120 seconds), and `SUPPORTED_CITIES`.
Omit `EXECUTION_GRANT_RETIRED_AT` unless rotating keys; when present it must
contain valid retirement metadata for every non-active key. Do not put private
key material in `EXECUTION_GRANT_PUBLIC_KEYS`.

FastAPI signs short-lived grants with its private key. MCP gets only the public
registry and matching active key ID. The customer JWT secret is independent.
Commerce fence checks run in FastAPI and use the same public-key registry.

## MCP service on Render

Create a separate Render Web Service from the same branch. Set:

| Render setting | Value |
| --- | --- |
| Runtime | Python 3 |
| Root Directory | Repository root |
| Python version | `3.14.10` |
| Build Command | `pip install -r backend/requirements.txt -r agent/requirements.txt -r mcp_server/requirements.txt` |
| Start Command | `uvicorn mcp_server.server:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/health` |

Render supplies `PORT`; do not hardcode the local development port. The
Streamable HTTP MCP endpoint is `/mcp`.

Set only these grant/service values on MCP:

| Variable | Configuration |
| --- | --- |
| `COMMERCE_API_BASE_URL` | Actual FastAPI public HTTPS origin; a same-region internal address may be used if you intentionally configure private networking |
| `EXECUTION_GRANT_ACTIVE_KID` | Same active key ID as FastAPI |
| `EXECUTION_GRANT_PUBLIC_KEYS` | Same public PEM registry as FastAPI, never private keys |
| `EXECUTION_GRANT_LIFETIME_SECONDS` | Match FastAPI (normally `120`) |
| `EXECUTION_GRANT_RETIRED_AT` | Same rotation metadata when a retired key exists |
| `MCP_ALLOWED_HOSTS` | JSON array of exact trusted MCP hostnames; set to `["twiggy-genie-mcp-xnzc.onrender.com"]` for the current Render service |

Do not configure `DATABASE_URL`, `JWT_SECRET_KEY`, `GROQ_API_KEY`, or
`EXECUTION_GRANT_PRIVATE_KEY` on MCP. Chat forwards the customer bearer and
signed grant through MCP to Commerce. Both services must use the same active
key registry. If you choose private networking instead of public HTTPS, copy
the actual internal hostname from Connect → Internal; do not guess it. For a
Render Private Service, set `PORT=10000` explicitly if that service type does
not inject the web-service `PORT` variable.

`MCP_ALLOWED_HOSTS` is server configuration, never derived from request
headers. Configured entries must be exact DNS hostnames (optionally with a
numeric port); wildcard entries and URL components are rejected. DNS-rebinding
protection and Origin validation remain enabled. Local loopback and repository
test hosts remain in the built-in allowlist.

## Vercel frontend

Import the repository and select the same feature branch. Set:

| Vercel setting | Value |
| --- | --- |
| Framework Preset | Vite |
| Root Directory | `frontend` |
| Node.js Version | `22.x` (the Vite toolchain requires Node 22.12 or newer) |
| Install Command | `npm ci` |
| Build Command | `npm run build` |
| Output Directory | `dist` |

Set `VITE_API_BASE_URL` to the actual public HTTPS FastAPI origin. Vite embeds
`VITE_*` values at build time, so redeploy after changing it. It is a public
URL, not a secret. Never add JWTs, Groq keys, database credentials, or signing
keys to Vercel variables with a `VITE_` prefix.

After Vercel creates the production domain, set FastAPI's
`CORS_ALLOWED_ORIGINS` to an exact JSON list, for example
`["https://<actual-project>.vercel.app"]`. Add a custom domain as another exact
HTTPS origin. Wildcards are rejected. Add preview domains individually if
needed; otherwise do not allow preview builds to access production data.
Redeploy FastAPI after changing CORS. CORS allows the browser's POST and PUT plus its
Authorization, Content-Type, and Idempotency-Key headers; it does not replace
JWT authentication.

## New PostgreSQL database, migrations, and synthetic demo seed

Create a new Render Postgres instance and copy its internal URL into FastAPI's
`DATABASE_URL`. Render's URL may begin with `postgres://` or `postgresql://`;
change only the scheme to `postgresql+psycopg://` for this project's psycopg 3
driver. Keep the URL in Render's secret environment, not Git or logs.

Before running Alembic or the importer, use the FastAPI service shell and check
the target identity. This prints the database and role, not the URL/password:

```bash
python -c 'from sqlalchemy import create_engine,text; from backend.app.config import get_database_url; e=create_engine(get_database_url()); c=e.connect(); print(c.execute(text("select current_database(), current_user")).one()); c.close(); e.dispose()'
```

Stop unless the name and role match the new database you intended. Then run:

```bash
python -m alembic -c alembic.ini upgrade head
python -m alembic -c alembic.ini current
python -m alembic -c alembic.ini heads
```

After confirming the revision, and only for a synthetic demo deployment, run
once:

```bash
python -m backend.scripts.import_dataset --dataset-dir backend/data/synthetic_demo_catalog
```

Do not omit `--dataset-dir`: the importer has a different historical default.
Do not import fictional catalog data into a production catalog. For later
backward-compatible schema deployments, the Render Pre-Deploy Command can be
`python -m alembic -c alembic.ini upgrade head`; first deployment still
requires verifying the new database target before migration.

## Deployment verification and security limits

1. Check FastAPI `/health` and MCP `/health`; these endpoints confirm only that
   each process responds, not that dependencies are ready.
2. Verify PostgreSQL identity and Alembic head using the read-only query and
   commands above.
3. Check the actual Vercel origin exactly matches one entry in
   `CORS_ALLOWED_ORIGINS`, and Vercel's build-time `VITE_API_BASE_URL` is the
   actual FastAPI HTTPS origin.
4. Do not turn on `ENVIRONMENT=development` in production. The eval token route
   mints new user identities without production login controls; it is disabled
   in production and all non-development environments.
5. Restricted synthetic Demo login is described below. It is a shared-code
   demo gate, not general customer authentication. Add or integrate a
   production identity provider before opening the frontend to general
   customers; do not re-enable the public eval route as a workaround.
6. Use same-region Render networking between services when available. If using
   public service URLs, use HTTPS. MCP calls still require a customer bearer;
   protected writes also validate execution grants and active fences.
7. Failed demo-code attempts share a PostgreSQL counter across all backend
   workers: 60 failures per five-minute window by default. This is a global
   budget, not a per-visitor limit, and sustained invalid traffic can
   temporarily throttle every demo visitor. The application does not trust
   `X-Forwarded-For` or other caller-supplied identity headers. Render's edge
   DDoS protection is not a route-specific credential-guessing limit; add a
   separately verified edge rule if available, and ensure the Render origin
   cannot bypass it.
8. Never replay UNCERTAIN turns or attempt orders during setup. The successful
   live placement was a single synthetic demo order; payment and fulfillment
   are not implemented.

## Phase 10A restricted Demo login rollout

The new backend endpoint is separate from `/api/eval/token`. Keep
`ENVIRONMENT=production`; the evaluation endpoint continues to return 404.
The demo endpoint remains disabled until explicitly configured. Add these
variables to the FastAPI Render service only:

| Variable | Value |
| --- | --- |
| `DEMO_AUTH_ENABLED` | `true` only when you intentionally open restricted synthetic demo access; default is `false` |
| `DEMO_AUTH_ACCESS_CODE_SHA256` | SHA-256 hex digest of a high-entropy code; server-side only |
| `DEMO_AUTH_MAX_FAILURES` | Optional, default `60` failed attempts across the deployment per window |
| `DEMO_AUTH_WINDOW_SECONDS` | Optional, default `300` seconds |
| `DEMO_AUTH_TOKEN_EXPIRE_SECONDS` | Optional, default `900` seconds; allowed `60`–`3600` |
| `DEMO_AUTH_DEFAULT_CITY` | Optional, default `Pune` |

For this rollout, explicitly set `DEMO_AUTH_MAX_FAILURES=60` on Render if the
service already has the earlier value `5` saved as an environment override;
changing the code default does not replace an explicitly configured value.

Generate the code on a trusted PowerShell machine. The following copies only
the actual code to the clipboard and prints only the digest for the Render
secret field:

```powershell
$bytes = [byte[]]::new(32)
[Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
$demoCode = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
$digest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($demoCode))).ToLowerInvariant()
Set-Clipboard -Value $demoCode
Remove-Variable bytes
$digest
```

Share the clipboard code with intended demo reviewers over a private channel;
do not put it in Git, an issue, a URL, a screenshot, or `VITE_*`. Rotate by
generating a new code and digest and updating the Render secret. The code is a
shared demo credential, so anyone who receives it can obtain a separate
synthetic user and access the enabled API as that user until the token expires.

### Migration and in-place backend update

Revision `20261226_11` creates only `demo_auth_rate_limits`; it does not alter
catalog, user, cart, or order data. Before deployment, confirm the configured
`DATABASE_URL` identity with the database identity command above. Configure the
Render pre-deploy command to:

```bash
python -m alembic -c alembic.ini upgrade head
```

Then deploy the FastAPI code to the existing Render service. Do not enable
`DEMO_AUTH_ENABLED` until the migration reaches head and the service passes
health and auth checks. MCP needs no demo-code secret and no change to its
RS256 verifier configuration. Keep the execution-grant private key on FastAPI
only. Do not change PostgreSQL, MCP, or order settings as part of enabling
demo auth.

### New Vercel preview without touching the submitted deployment

Keep the submitted project and its existing deployment unchanged. In the
existing Vercel project, create a **Preview** deployment from the feature
branch (or a dedicated preview branch); do not promote it to Production and do
not alter, delete, or reassign the submitted deployment-specific hostname.
Vercel gives the new deployment a separate URL. Set `VITE_API_BASE_URL` for
the Preview environment to the existing FastAPI HTTPS origin before building.
Add that exact preview origin to FastAPI's `CORS_ALLOWED_ORIGINS`; do not use a
wildcard. If the preview hostname is generated after build, add the exact
origin and redeploy only the backend configuration. Leave the Production
Vercel deployment and its URL untouched.

### Verification sequence

1. Check FastAPI `/health`, the database identity, and Alembic head `20261226_11`.
2. With `DEMO_AUTH_ENABLED=false`, verify demo login returns 404 and eval login
   remains 404 in production.
3. Enable the feature only after inserting the verifier. Verify a wrong code
   returns a generic failure, repeated failures receive 429, and a correct
   code returns a short-lived bearer.
4. Sign in twice and verify the authenticated subjects differ. Use each token
   to confirm cart/user isolation.
5. Save a synthetic location in the authenticated profile and verify the
   response does not return coordinates. Then run only synthetic discovery,
   cart, preview, explicit confirmation, and placement checks in a dedicated
   demo database. Never use a real catalog or payment provider.
6. Confirm a new or ambiguous chat turn cannot place an order without the
   normal current-turn approval and one-use Commerce confirmation. Check
   `GET /api/orders/sessions/{session_id}/placement-status` for recovery; do
   not retry uncertain placement.
7. Monitor aggregate 401/429 rates without logging access codes. Temporarily
   set `DEMO_AUTH_ENABLED=false` if abuse causes lockout; rotate the access
   code and verifier if it may have been exposed.
8. Verify the new Vercel Preview works with its exact CORS origin. Do not
   change or promote the original submitted Vercel deployment.

## Provider documentation

- [Render Python version](https://render.com/docs/python-version)
- [Render web service port binding](https://render.com/docs/web-services)
- [Render private network](https://render.com/docs/private-network)
- [Render Postgres connection](https://render.com/docs/postgresql-creating-connecting)
- [Vercel Vite](https://vercel.com/docs/frameworks/frontend/vite)
- [Vercel Node.js versions](https://vercel.com/docs/functions/runtimes/node-js/node-js-versions)
- [Vercel build settings](https://vercel.com/docs/builds/configure-a-build)
