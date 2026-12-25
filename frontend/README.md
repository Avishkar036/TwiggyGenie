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

`VITE_API_BASE_URL` is reserved for a future API integration and is documented
in `.env.example`. No JWT or bearer token is used or stored by this demo.
