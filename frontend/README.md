# Twiggy Genie frontend

Responsive React + TypeScript chat UI built with Vite. Current replies are
deterministic demo responses; the app does not connect to the backend or search
live restaurant/menu data.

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

For the API foundation, copy `.env.example` to `.env.local`; it contains only the
backend URL (`VITE_API_BASE_URL=http://localhost:8000`). Configure the backend's
ignored `backend/.env` with
`CORS_ALLOWED_ORIGINS=["http://localhost:5173"]`, or set that variable in the
backend process environment. CORS accepts only those explicit origins and does
not replace JWT authentication.

The **Dev access** control calls `POST /api/eval/token` only after you click
**Create temporary dev identity**. That endpoint creates a new evaluation user
record in the backend database and returns an expiring development token; this
is not a production login, and the user record is not automatically deleted.
The token is kept in React component memory only, is not shown or logged, and is
lost on refresh or when cleared. A failed request does not create a replacement
identity automatically. The development token is not connected to chat yet.

`src/services/chatApi.ts` defines the typed authenticated chat request boundary,
including the required bearer and UUID `Idempotency-Key` headers. It is
intentionally separate from `demoReply.ts`: the composer stays in scripted demo
mode and does not switch to live backend behavior.
