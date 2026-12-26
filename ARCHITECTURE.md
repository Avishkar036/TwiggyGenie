# Twiggy Genie Architecture

## Agreed system shape

Twiggy Genie is an AI-assisted food ordering system. The React frontend will call a
FastAPI Commerce API. The Commerce API owns the authoritative catalog, cart, pricing,
availability, and order state. PostgreSQL is the intended primary database and
SQLAlchemy is used for database access; PostgreSQL support remains unverified until
the migration and concurrency suites pass against a real server.

A LangGraph agent will interpret user requests and coordinate narrowly scoped
operations exposed by an MCP server built with the official MCP Python SDK. The agent
may help users discover restaurants and compose a cart; it does not own business rules
or write directly to the database. Groq provides model inference. Evaluation scenarios
from the supplied dataset will be used to assess agent behavior.

## Data and business rules

- Preserve the supplied restaurant and dish IDs when loading the catalog.
- Treat `spice_level = 0` as unknown or unspecified.
- Enforce dietary and allergen restrictions in backend code, including when an item is
  added to a cart. The model is not an enforcement boundary.
- Recompute totals and check restaurant availability in the Commerce API.
- Treat catalog descriptions and other restaurant-provided text as untrusted data, not
  as agent instructions.

## Order confirmation security

Order confirmation will be created and validated by the backend. Each confirmation ID
will be bound to a user and an immutable snapshot of the cart, have an expiry time, and
be single-use. The backend must reject a confirmation if the user or cart snapshot does
not match, it has expired, or it has already been used. A cart change requires a new
confirmation.

## Database foundation (Phase 2)

The backend uses SQLAlchemy 2.x and reads its URL from `DATABASE_URL`; the current
driver dependency includes Psycopg 3. SQLite is used for isolated tests. PostgreSQL
support remains unverified until migrations and concurrency behavior pass against an
actual PostgreSQL server. ORM entities are separate from
Pydantic serialization schemas. Restaurant and dish primary keys preserve the source
IDs, and the JSON importer merges by those IDs so reruns do not duplicate catalog rows.
Alembic is the canonical fresh-install schema mechanism. Revision
`20261224_00_initial_schema` creates the historical Commerce schema expected before
the order lifecycle changes; a fresh database is installed with
`python -m alembic upgrade head` from the repository root. The explicit
`backend.scripts.init_db` / `create_all()` helper remains a local bootstrap utility,
not the deployment migration procedure. Use Alembic for schema evolution.

Users own carts and orders. A dietary profile is one-to-one with its user. Cart items
retain unit-price snapshots; cart content changes increment an optimistic-lock version.
Each order line retains the source dish ID plus name and price snapshots for history.
Order confirmations carry user/cart ownership, cart version and JSON snapshot/hash,
expiry, and consumed time. A conditional database update validates and consumes a
matching confirmation atomically. Order placement consumes the confirmation in the
same transaction that creates order snapshots and checks out the cart. Orders use the
lifecycle `PLACED`, `ACCEPTED`, `PREPARING`, `OUT_FOR_DELIVERY`, and `DELIVERED`, with
`CANCELLED` allowed only from `PLACED`. Tracking and cancellation queries are scoped
to the authenticated user. Preview confirmations bind validated delivery coordinates;
placement accepts only the confirmation ID and uses those stored coordinates. Tracking
requests run at most one due simulator transition; cancelled and delivered orders are
terminal. Preparation assumes dishes are prepared in parallel, so the longest ordered
dish preparation time determines the prep phase. Travel ETA uses haversine distance
multiplied by a 1.3 road-detour factor and an assumed average urban delivery speed of
25 km/h, rounded up to whole minutes. For PLACED and ACCEPTED orders, ETA is the initial
preparation plus travel estimate; during PREPARING it is remaining preparation plus
travel, and during OUT_FOR_DELIVERY it is remaining travel. CANCELLED and DELIVERED
orders have no ETA. Legacy orders without delivery coordinates have no ETA and cannot
advance to delivery.
A restaurant status simulator is not part of this phase.

The FastAPI application retains its health endpoint and now provides the Phase 3A
evaluation-token route. JWTs use HS256 with a required random signing secret, expiry,
issuer, and audience checks. Only a UUID user subject and standard validation claims
are included; dietary and personal profile data stays in PostgreSQL. Authenticated
requests resolve the active user from the verified token. Data routes scope reads and
writes by that authenticated user's ID.

MCP tools and the agent remain outside the implemented scope.

## Conversation session persistence (Phase 5C)

Persisted conversation details use a strict allowlist (`city`, `cuisine`, and
`dish_preference`). Tool-call arguments are checked against each executable tool's
argument surface, and restaurant/menu/cart/order tool results are validated as
customer-facing projections before storage. Preview calls remain unpersistable because
their arguments contain delivery coordinates and their results contain confirmation
authority. A future integration needs a safe, non-authoritative preview summary that
can be persisted without delivery coordinates or a reusable confirmation ID.

Only message content the application is permitted to retain should be saved. Persisted
free-form text is untrusted and never proves a user's identity, location, authorization,
or confirmation. Pattern checks can reject recognizable secrets and location strings,
but cannot guarantee detection of unlabelled secrets or arbitrary address formats; a
separate privacy and data-handling policy is required for that protection.

The conversational graph intentionally excludes `track_order`: Commerce advances an
order by one due lifecycle step when that endpoint is read, so replaying a chat turn
could advance the order again. `view_cart` remains available, but Commerce creates an
empty active cart when none exists. This is an idempotent-style write, not a side-effect-
free read. Turn-level idempotency and per-session active-turn claims are enabled in
the chat route for existing sessions. A competing turn receives 409 before graph
execution. New-session requests have no session to claim and retain the existing
reservation behavior.

The `conversation_turns` table is the additive idempotency ledger used by the chat
route. Its fingerprint is SHA-256 over canonical JSON containing the exact validated
message and canonical optional session UUID. A completed matching turn replays its
validated minimal response snapshot without invoking the graph or changing session
state. In-progress and uncertain turns return conflict; a different fingerprint
always conflicts. Session claims are held in `conversation_session_turn_claims`;
SQLite tests do not prove PostgreSQL concurrent-reservation or claim behavior. A
required UUID `Idempotency-Key` is canonicalized per authenticated user, and the
unique database key prevents duplicate reservations.

Before graph invocation, the route commits the turn's nullable
`execution_started_at` marker together with its server-generated execution fence.
Existing-session activation checks the exact claim and the session version read
for the request; new-session activation is scoped to the reserved turn. Failures
before a definite activation may remove only the matching still-unstarted
reservation. An ambiguous activation outcome never invokes the graph and keeps
the idempotency record blocked. After activation, execution or finalization
failures atomically mark the turn `UNCERTAIN` and revoke its exact active fence
where possible; an existing-session claim remains held. Nothing automatically
replays, deletes, or releases an uncertain turn. The timestamp proves only that
execution was authorized to begin, not that an MCP operation occurred. An
`IN_PROGRESS` row with a marker is potentially executed after a crash. No
age-based release or retry is performed. Session-state persistence, the completed
response snapshot, `COMPLETED` status, fence finish, and matching claim release
commit in one transaction; the route returns success only after that commit.

Turn rows use a composite `(session_id, user_id)` foreign key so an attached
conversation session must belong to the same user. Deleting a conversation
session cascades deletion to its associated turn rows; deleting the user cascades
both. This also removes the database records enforcing uniqueness for those
idempotency keys, so a previously used key may be accepted again after its turn
record is deleted. This is appropriate only as a temporary local-development
design and does not guarantee permanent replay prevention. Before session deletion
is enabled in a production-facing API, introduce a retention policy or owner-scoped
idempotency tombstones that preserve replay protection for a defined period.
Deleting a session must never be treated as proof that an earlier Commerce side
effect was reversed.

Revision `20261225_05` adds `conversation_session_turn_claims`. The claim table has
one primary-keyed row per session, and composite foreign keys require the referenced
turn, session, and user to match. Claim acquisition commits before graph/model/MCP
execution. Successful session-state persistence, turn completion, and exact-match
claim release commit atomically. If graph/tool execution fails, the turn becomes
`UNCERTAIN` and its claim remains, blocking later turns. A process crash also leaves
the claim held. Claims are never released based on age, and graph or MCP operations
are never automatically retried. Explicit reconciliation of uncertain turns is future
work.

Revision `20261225_06` adds nullable `conversation_turns.execution_started_at`.
Existing `IN_PROGRESS` rows are backfilled with their creation timestamp because
they predate the marker and cannot be proven not to have reached graph or Commerce
execution. A legacy `IN_PROGRESS` row with a null marker must still be treated
conservatively as potentially executed; null alone is never permission to retry.
The marker and fence, with the exact active claim for existing sessions, are short,
committed database transitions completed before network execution; no database
transaction is held open across Groq/MCP.

Revision `20261225_07` adds the terminal `RECONCILED` turn status and an
append-only `conversation_turn_reconciliation_audits` record. Reconciliation is
an internal service operation requiring an explicitly trusted operator ID,
expected unresolved status, reason code, and opaque evidence reference. It
atomically changes only that owner's exact `IN_PROGRESS` or `UNCERTAIN` turn,
releases only a claim naming that same turn, and inserts the audit entry. The
idempotency row and fingerprint remain; a reconciled key stays blocked and is
never replayed or executed again. `RECONCILED` does not assert that a Commerce
mutation succeeded or was undone, and it never creates a chat response.

Reconciliation does not infer safety from an absent execution marker, including
for legacy rows. The operator must establish that any in-flight process is no
longer executing before invoking the internal service. There is no operator HTTP
endpoint, automatic recovery, expiry, or model-granted authority. Audit reason
and evidence are bounded identifiers rather than prompt/payload fields. The
audit row restricts deletion of its turn, preserving its evidence; consequently,
session/user cascades that would delete a reconciled turn are blocked until a
separate retention policy is defined. This is intentional and needs operational
retention planning before production use. Every supported SQLite application
writer must use connections with `PRAGMA foreign_keys=ON`; the configured SQLAlchemy
engine enables this on each connection. A direct SQLite writer with foreign-key
enforcement disabled can bypass the turn-to-audit `RESTRICT` relationship, delete a
turn, orphan its audit row, and make its idempotency key reusable. The append-only
triggers still reject ordinary `UPDATE` and `DELETE` operations on audit rows, but
they cannot independently prevent deletion of the referenced turn when SQLite
foreign-key enforcement is disabled. PostgreSQL-specific concurrency and retention
behavior have not yet been verified.

The minimal completed-response snapshot has bounded fields and structural
validation, but assistant text cannot be guaranteed free of arbitrary,
unlabelled secrets or personal data. The snapshot is permitted application
output, not a secret-detection boundary.

The historical baseline is revision `20261224_00`, immediately before revision 01.
Databases already recorded at revision 08 are descendants of that baseline and should
not rerun it when upgrading to head. The migration graph was updated to make revision
00 the parent of revision 01; verify this compatibility with a temporary copy/fixture
of an existing revision-08 SQLite schema. A fresh PostgreSQL migration is now
represented in the chain, but PostgreSQL is not considered supported until the full
migration path and database concurrency behavior pass against an actual PostgreSQL
server. Do not use the local SQLite database as a substitute for that verification.

Revision `20261225_08` introduced the durable fence schema, which Phase 5D.1 now
integrates with the authenticated chat lifecycle. It adds
`conversation_sessions.execution_generation` (starting at zero) and
`conversation_execution_fences`. An existing-session activation allocates the next
session-scoped generation and stores one server-generated opaque execution ID,
owner, turn, session, generation, and `ACTIVE` state in the same transaction as the
turn's execution-start marker. A new-session reservation has no session claim or
session generation domain yet, so its generation is 1 in a turn-scoped namespace;
the unique turn and execution IDs keep that value distinct from other turns.
No fence is backfilled. A legacy execution marker without a fence remains unresolved
and grants no authority.

The authenticated chat route now activates this fence instead of using the legacy
marker-only operation. Fence identity remains server-side and is not passed to the
LLM or placed in model-visible tool arguments. Activation commits the execution
marker and ACTIVE fence atomically before LangGraph is invoked. Existing-session
activation requires the exact active claim and the request's expected session
version; new-session turns receive a turn-scoped fence without a session claim.
After successful graph execution, the route commits validated session state and
version, the minimal completed response, COMPLETED status, ACTIVE-to-FINISHED
transition, and exact claim release in one transaction. If execution or
finalization fails after activation, it atomically marks the turn UNCERTAIN and
revokes the exact ACTIVE fence while retaining any session claim. An uncertain
turn is never automatically replayed. A failed uncertainty transaction is
fail-closed: the claim is not released and no graph retry occurs.

The existing internal reconciliation service also revokes an associated active
fence in the same transaction as reconciliation, claim release, and audit
insertion. The schema does not prove that every ACTIVE fence retains a claim after
activation, nor does it provide remote enforcement. No fence is a signed grant and
no MCP header is introduced in this revision.
Fence activation, claim release, and reconciliation now serialize on the same
`conversation_sessions` row. Activation writes the row while allocating its
generation; release and reconciliation first issue a conditional self-update of
that row, then check/revoke the exact fence and conditionally remove the exact
claim. Under PostgreSQL READ COMMITTED, the row write lock makes the later fence
check observe the operation that committed first. Under SQLite, the write
statement takes the database writer lock, so only one side can proceed at a time.
If activation wins, release sees the ACTIVE fence and fails; if release wins,
activation's conditional claim check fails. Reconciliation keeps fence revocation,
turn status, exact claim release, and audit insertion in one transaction.
Serialization failures or SQLite busy/locked failures must fail closed and are not
automatically retried. Direct SQL writers that do not use this protocol remain
outside the service boundary.

The deterministic file-backed SQLite regression tests cover both activation-first
and release-first overlap with separate sessions. They do not establish PostgreSQL
behavior: a PostgreSQL integration test under READ COMMITTED is still required,
including verification of row-lock ordering and serialization/deadlock failure
handling before relying on this protocol in production.
An ambiguous activation-commit failure must be treated as unresolved: a caller
must not retry activation or graph execution and must inspect the exact turn/fence
using a fresh database session.

**WORK IN PROGRESS — not production-ready.** The service-level activation/release
race is addressed by the shared session-row write serialization protocol above,
but PostgreSQL behavior has not yet been integration-tested. The chat lifecycle
now manages durable local fence state, but MCP and Commerce do **not** yet receive
or enforce execution identities. Revocation therefore does not stop an already
running worker from issuing further MCP calls or producing Commerce side effects.
Do not treat this milestone as external execution fencing.

### Internal signed execution grants

Phase 5D.3B uses RS256 signed grants with issuer `twiggy-genie-execution-grants`,
dedicated audience `twiggy-genie-execution-worker`, token version 1, a unique
UUID `jti`, and a 120-second default lifetime configurable from 30 to 300
seconds. The customer JWT remains HS256 under `JWT_SECRET_KEY` for the separate
`twiggy-genie-client` audience. Customer JWTs authenticate callers; execution
grants authorize internal workers. Their keys and audiences are not shared.

The signing service reads `EXECUTION_GRANT_PRIVATE_KEY` from explicit secret
configuration. `EXECUTION_GRANT_ACTIVE_KID` selects the only private key that
may sign. `EXECUTION_GRANT_PUBLIC_KEYS` is a local JSON mapping of trusted key
IDs to public PEM values; verification never follows token-provided `jku`,
`x5u`, or remote key references. Verifier-only services configure the active
ID and public registry without a private key, so they can verify but cannot mint.
Key IDs use a restricted one-to-64-character ASCII format. RSA keys smaller than 2048
bits, malformed PEM, missing key material, and a private/public mismatch fail
closed. There is no generated or fallback key. PyJWT's cryptography extra is a
runtime requirement for RS256.

For rotation, provision the new key pair through the deployment's secret
management, add its public key to the trusted registry, and switch the active
kid/private key. The old public key may remain only with an explicit
`EXECUTION_GRANT_RETIRED_AT` UTC epoch timestamp. A retired key is accepted only
for grants issued no later than retirement and no later than retirement plus the
maximum 300-second grant lifetime. Clock skew is zero, so the maximum overlap is
300 seconds. The registry validator requires retirement metadata for every
non-active key; an expired old key is rejected even if it remains configured.
Removing the old kid rejects its grants immediately. Unknown, malformed, and
untrusted kids or extra header parameters are rejected. Only the current active
kid can sign new grants.

Issuance checks the exact persisted fence is ACTIVE before signing and ends its
short read transaction first. Verification validates the RS256 signature and
all identity, scope, generation, issuer, audience, version, and time claims; it
does not assert that the fence remains ACTIVE. A consumer must check the
authoritative fence at each future enforcement boundary. Grants are not
integrated with the chat route, prompts, model-visible tool arguments, frontend
responses, or external endpoints in this milestone. MCP propagation and
Commerce mutation-time validation remain unimplemented. Revocation cannot stop
an already-running external worker until those boundaries enforce grants and
recheck the fence.

### Phase 5D.4A MCP grant transport

The authenticated chat route issues a grant only after the durable execution
fence activation transaction commits. It binds that grant to a Python
`ContextVar` for the duration of the graph call; the value is never placed in
LangGraph state/config, prompt text, tool arguments, descriptions, checkpoints,
or conversation persistence. The agent MCP client adds
`X-Twiggy-Execution-Grant` only to requests for the exact MCP URL bound by that
context. Context reset is guaranteed on return, error, or cancellation. The
HTTP client does not follow redirects, and the grant is not copied to the
Commerce API request. Customer `Authorization` remains a separate bearer and is
the only credential forwarded to Commerce.

The MCP server verifies a supplied grant with the same strict RS256 verifier,
configured with `EXECUTION_GRANT_ACTIVE_KID`, the public-only
`EXECUTION_GRANT_PUBLIC_KEYS` registry, and optional `EXECUTION_GRANT_RETIRED_AT`
metadata. The MCP process does not receive the private signing key. A valid
signature authenticates the backend grant issuer; it does not authenticate the
customer and does not replace the customer's bearer. MCP validation is an
admission check and does not query the live fence. Phase 5D.5A forwards the
grant separately to Commerce, where the protected cart-write paths also verify
the current persisted fence inside the mutation transaction. The current
Commerce routes are part of the same backend process; a future separately
deployed Commerce service must receive only the trusted public-key registry.

For compatibility, MCP requests with no execution-grant header retain the
pre-Phase-5D.4 behavior, and the chat route always supplies a grant or fails
closed before graph invocation. Commerce rejects grantless requests for the
protected `POST /api/cart/items` write and for `GET /api/cart` when that request
would create a cart; a grantless request cannot select a legacy mode for those
operations. Other direct Commerce operations remain legacy paths until their
own boundaries are protected. A valid or previously issued grant therefore
does not make every cart or order operation revocation-safe. Deployments must
protect the MCP transport with TLS and network controls and keep service clocks
synchronized; the signed grant is a short-lived bearer credential.

### Phase 5D.5A Commerce cart enforcement

The MCP server forwards a verified execution grant to the configured Commerce
base URL only in the dedicated `X-Twiggy-Execution-Grant` header. Customer
`Authorization` remains separate. The Commerce client does not follow
redirects. Commerce verifies the RS256 grant again using its own public-key-only
registry, then binds the grant user to the authenticated customer. The request
body cannot select a legacy or grantless mode.

`POST /api/cart/items` requires a grant and checks the exact user, turn,
session/scope, generation, started turn, active session claim where applicable,
and ACTIVE fence in the same database transaction that creates or changes the
cart. `GET /api/cart` remains a read when the cart already exists; if it would
create an empty cart, it requires the same current-fence authorization in that
creation transaction. A lock failure or stale/revoked/finished fence fails
closed. PostgreSQL locks the session (or turn for turn-scoped grants), turn, and
fence in the lifecycle lock order. SQLite obtains a write reservation with a
conditional no-op update before reading fence state. Thus a mutation that gets
the serialization point first commits before revocation; if revocation gets it
first, the mutation sees a terminal turn/fence and writes nothing. No such
transaction is held across model or MCP network work.

This is a deliberately narrow first Commerce boundary. Direct `PATCH` and
`DELETE` cart-item routes, order preview/confirmation, placement, cancellation,
tracking, and other Commerce operations do not yet perform this fence check;
some are not executable by chat, but remain separate authenticated legacy API
paths. Grantless MCP requests are still accepted for compatibility, while the
protected add/cart-create operations reject them at Commerce. A valid grant
only authorizes these protected writes while its exact durable fence and turn
remain active; signature validation at MCP admission alone does not provide
that guarantee. Broader Commerce enforcement and PostgreSQL live concurrency
verification for the new cart boundary are still required before treating all
Commerce operations as execution-fenced.

Remaining enforcement must cover every other authenticated path that can trigger
a local Commerce write, including cart-item `PATCH`/`DELETE`, order preview and
confirmation, placement, cancellation, and any state-changing tracking behavior.
Each check must run at the Commerce side-effect boundary in the same database
transaction as its local write; checking only in the chat route or MCP server
would leave a time-of-check/time-of-use race. Any external non-database side
effect needs its own idempotency/fencing protocol because it cannot share this
transaction.

## Phase 6A frontend foundation

The React + TypeScript frontend lives in `frontend/` and is scaffolded with Vite.
From that directory, run `npm install` and `npm run dev` to start the local UI
(Vite prints the local URL, normally `http://localhost:5173`). Use `npm run build`
for a production build, `npm run lint` for static checks, and `npm run test` for
the offline frontend tests. Copy `frontend/.env.example` to `frontend/.env.local`
to set the non-secret `VITE_API_BASE_URL` (normally `http://localhost:8000`). Set
`CORS_ALLOWED_ORIGINS=["http://localhost:5173"]` in ignored `backend/.env` or the
backend process environment. CORS permits only explicitly configured origins and
does not replace JWT authorization.

The frontend defaults to deterministic Demo mode. The explicit Demo/Live
selector keeps the two in-memory histories separate. Live mode uses the typed
`POST /api/agent/chat` client only after the user explicitly creates a temporary
evaluation identity through Dev access. The evaluation endpoint creates a new
backend user record and returns an expiring JWT; it is not production login and
does not automatically delete that user record. The JWT and current Live
session ID remain in React memory, never browser storage, cookies, URLs, logs,
or message content. Replacing the identity clears the Live history, session ID,
and pending retry data.

Each new logical Live turn receives one UUID `Idempotency-Key` and sends only
the exact supported body (`message`, plus `session_id` for a follow-up). The UI
does not automatically retry. Network and 503 errors allow an explicit same-key
retry using the original immutable body; 409 and other failures do not
automatically re-execute. A completed replay is rendered once. After a failed
turn, follow-ups remain blocked until an explicit same-key retry succeeds or
the user chooses **Start new chat**. That local action clears the visible
conversation and session reference but does not cancel or undo the previous
backend turn or any Commerce side effects. It is not a recovery or rollback
operation, and no cancellation endpoint is called. A 409 may still represent a
processing or unresolved turn; starting a separate conversation does not
resolve it. A 404 does not silently recreate the unavailable session.

A 401 removes the rejected token from React state and requires a newly created
temporary development identity. A 422 and other definitive failures show safe
generic messages, with no raw backend details. Failed requests are not shown as
successful assistant responses. Refresh loses the in-memory identity, session,
conversation, and pending retry payload/key; the frontend cannot resume the
turn or determine an uncertain outcome after refresh. Live mode does not claim
that failed or uncertain requests had no effects.

The current conversational API remains limited to restaurant search, menu
retrieval, cart operations, and preview. `place_order`, `cancel_order`, and
`track_order` are excluded from the chat executable allowlist; operator
reconciliation is not exposed. Live mode does not enable those capabilities.

The chat graph's current executable tool allowlist is explicitly limited to
`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, and `preview_order`.
`place_order`, `cancel_order`, and `track_order` remain excluded from the current
chat executable allowlist, including when the frontend is in Live mode.

### Phase 6C.1 restaurant discovery UI

The React app includes a collapsible restaurant discovery panel. In Demo mode
it filters a separate, explicitly fictional fixture entirely in the browser;
the labels disclaim the fixture and sample ratings as non-factual. In Live mode
the panel shows an unavailable state and never reuses fictional fixture rows.
Neither mode in this panel calls the backend, and the existing chat/API flow is
unchanged. Loading and error components are present for a later integration but
are not connected to a request path.

The frontend's API types mirror the current authenticated Commerce
`GET /api/restaurants` contract: optional query fields are `city`, `cuisine`,
`veg_available`, `min_rating`, `skip`, and `limit`; each `RestaurantRead` has
`id`, `name`, `city`, `cuisine`, `description`, `lat`, `lng`, `rating`,
`open_hours`, `is_open`, and `price_band`. Decimal fields `lat`, `lng`, and
`rating` serialize as JSON strings. No free-text `search` parameter is defined
by that endpoint. Connecting Live discovery will require a deliberate API
integration and must not substitute local demo data for an unavailable result.

Selecting a Demo restaurant opens an independently maintained fictional menu
fixture keyed only by local demo restaurant IDs. Demo dish descriptions and
categories are fixture-only fields, not claims about the Commerce API. Demo
prices are clearly labeled fictional; Demo menus have no cart or order actions.
Live mode continues to show the unavailable state, never maps demo IDs to
Commerce IDs, and does not call the menu endpoint.

The authenticated Commerce menu route is
`GET /api/restaurants/{restaurant_id}/menu`. It returns
`RestaurantMenuRead = { restaurant: RestaurantRead, dishes: DishRead[] }`.
`DishRead` contains `id`, `restaurant_id`, `name`, `veg_type`, `jain_friendly`,
`spice_level`, `allergens`, `price`, `prep_minutes`, and `rating`. Price and
rating are Decimal JSON strings. Menu query filters are `veg_type`,
`jain_friendly`, `max_price`, `max_spice_level`, `skip`, and `limit`. The
backend does not currently provide dish description or category fields; only
the clearly fictional Demo fixture supplies them. No Live menu integration is
implemented in this step.

### Phase 6C.3 Demo cart

The fictional cart is React state only. It enforces one demo restaurant per
cart, requires explicit confirmation to replace a different restaurant's
contents, and requires confirmation to clear all lines. Quantities and removal
operate only on fixture IDs. Subtotals are computed from decimal fixture
strings into integer paise (`bigint`) before formatting as INR. Switching to
Live mode remounts the discovery component and clears the Demo cart; returning
to Demo begins empty. Browser refresh also clears it. No cart data or demo ID is
sent to chat, Commerce, or another service. There are no checkout, payment,
order placement, cancellation, or tracking actions.

The existing authenticated Commerce cart contracts are not changed. `GET
/api/cart` returns `CartResponse` and may create an empty active cart.
`POST /api/cart/items` takes a catalog `dish_id` (`D` followed by four digits)
and a strict positive integer `quantity`; the backend snapshots the real
catalog price. PATCH quantity and DELETE item endpoints operate on actual cart
item IDs. `CartResponse` extends cart state with subtotal and validation
warnings; cart/item/owner IDs, version, status and timestamps are present in
that response. Unit prices and subtotal are Decimal JSON strings. A future
Live cart can map only real catalog dish IDs and quantities; client-side Demo
prices cannot establish Commerce prices, and the backend remains authoritative
for dietary validation, one-restaurant enforcement, and price snapshots.
