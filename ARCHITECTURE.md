# Twiggy Genie Architecture

## Agreed system shape

Twiggy Genie is an AI-assisted food ordering system. The React frontend will call a
FastAPI Commerce API. The Commerce API owns the authoritative catalog, cart, pricing,
availability, and order state. PostgreSQL is the primary database and SQLAlchemy will
be used for database access.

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

The backend uses SQLAlchemy 2.x with PostgreSQL and Psycopg 3. Its URL is read from
`DATABASE_URL`; SQLite is used for isolated tests. ORM entities are separate from
Pydantic serialization schemas. Restaurant and dish primary keys preserve the source
IDs, and the JSON importer merges by those IDs so reruns do not duplicate catalog rows.
For a fresh local database, run `python -m backend.scripts.init_db` from the repository
root. This explicit bootstrap creates missing tables after importing all ORM models; it
does not run in request handling or drop existing data. Use Alembic for schema
evolution rather than relying on `create_all()` to alter existing tables. After the
tables exist, apply revisions with `python -m alembic upgrade head`.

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
