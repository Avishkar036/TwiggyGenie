"""FastAPI application entry point."""

from fastapi import FastAPI

from backend.app.routers.eval_auth import router as eval_auth_router

app = FastAPI(title="Twiggy Genie Commerce API")
app.include_router(eval_auth_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report whether the API process is responding."""
    return {"status": "ok"}
