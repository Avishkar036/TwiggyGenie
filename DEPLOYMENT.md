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

Do not configure `DATABASE_URL`, `JWT_SECRET_KEY`, `GROQ_API_KEY`, or
`EXECUTION_GRANT_PRIVATE_KEY` on MCP. Chat forwards the customer bearer and
signed grant through MCP to Commerce. Both services must use the same active
key registry. If you choose private networking instead of public HTTPS, copy
the actual internal hostname from Connect → Internal; do not guess it. For a
Render Private Service, set `PORT=10000` explicitly if that service type does
not inject the web-service `PORT` variable.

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
Redeploy FastAPI after changing CORS. CORS allows the browser's POST and its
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
5. There is no production registration/login or customer token issuance flow in
   this repository. With evaluation-token minting disabled, a new public
   customer cannot obtain a JWT through this application. Add or integrate a
   production identity provider before opening the frontend to general
   customers; do not re-enable the public eval route as a workaround.
6. Use same-region Render networking between services when available. If using
   public service URLs, use HTTPS. MCP calls still require a customer bearer;
   protected writes also validate execution grants and active fences.
7. No repository-level rate limiting is implemented. Configure platform/edge
   abuse protection before broad public traffic.
8. Never replay UNCERTAIN turns or attempt orders during setup. The successful
   live placement was a single synthetic demo order; payment and fulfillment
   are not implemented.

## Provider documentation

- [Render Python version](https://render.com/docs/python-version)
- [Render web service port binding](https://render.com/docs/web-services)
- [Render private network](https://render.com/docs/private-network)
- [Render Postgres connection](https://render.com/docs/postgresql-creating-connecting)
- [Vercel Vite](https://vercel.com/docs/frameworks/frontend/vite)
- [Vercel Node.js versions](https://vercel.com/docs/functions/runtimes/node-js/node-js-versions)
- [Vercel build settings](https://vercel.com/docs/builds/configure-a-build)
