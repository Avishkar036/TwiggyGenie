"""FastAPI application entry point."""

from fastapi import FastAPI

from backend.app.config import get_settings

settings = get_settings()
app = FastAPI(title=settings.app_name)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report whether the API process is responding."""
    return {"status": "ok"}
