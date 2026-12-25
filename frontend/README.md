# Twiggy Genie frontend

Responsive React + TypeScript chat UI built with Vite. Demo mode uses scripted
responses. Explicit Live mode connects to the authenticated FastAPI chat
endpoint after the user creates a temporary development evaluation identity.
That identity is not a production login credential.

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
open **Dev access** and choose **Create temporary dev identity**. This calls
`POST /api/eval/token`, creates a new evaluation user record in the backend
database, and returns an expiring development token. This is not a production
login and that backend user record is not automatically deleted.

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
`VITE_API_BASE_URL` is a URL only, never a place for tokens or private backend
secrets. Live mode does not enable order placement, cancellation, tracking, or
operator reconciliation. The backend chat allowlist currently includes
restaurant search, menu retrieval, cart operations, and order preview only.
