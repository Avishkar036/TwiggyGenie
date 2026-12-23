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

Users own carts and orders. A dietary profile is one-to-one with its user. Cart items
retain unit-price snapshots; cart content changes increment an optimistic-lock version.
Each order line retains the source dish ID plus name and price snapshots for history.
Order confirmations carry user/cart ownership, cart version and JSON snapshot/hash,
expiry, and consumed time. A conditional database update validates and consumes a
matching confirmation atomically; order placement remains a later phase.

The Phase 1 FastAPI application and health endpoint remain in place. Authentication,
MCP tools, the agent, and order placement are still outside the implemented scope.
