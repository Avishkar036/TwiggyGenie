"""FastAPI application entry point."""

from fastapi import FastAPI

from backend.app.routers.eval_auth import router as eval_auth_router
from backend.app.routers.cart import router as cart_router
from backend.app.routers.restaurants import router as restaurants_router
from backend.app.routers.orders import router as orders_router
from backend.app.routers.agent_chat import router as agent_chat_router

app = FastAPI(title="Twiggy Genie Commerce API")
app.include_router(eval_auth_router)
app.include_router(restaurants_router)
app.include_router(cart_router)
app.include_router(orders_router)
app.include_router(agent_chat_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report whether the API process is responding."""
    return {"status": "ok"}
