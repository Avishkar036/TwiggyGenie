"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import CorsSettings, get_cors_settings
from backend.app.routers.demo_auth import router as demo_auth_router
from backend.app.routers.cart import router as cart_router
from backend.app.routers.eval_auth import router as eval_auth_router
from backend.app.routers.restaurants import router as restaurants_router
from backend.app.routers.orders import router as orders_router
from backend.app.routers.agent_chat import router as agent_chat_router
from backend.app.routers.profile import router as profile_router

def create_app(*, cors_allowed_origins: tuple[str, ...] | None = None) -> FastAPI:
    """Build the API with exact configured browser origins and no wildcard CORS."""
    origins = cors_allowed_origins
    if origins is None:
        origins = get_cors_settings().cors_allowed_origins
    else:
        origins = CorsSettings(_env_file=None, cors_allowed_origins=origins).cors_allowed_origins
    application = FastAPI(title="Twiggy Genie Commerce API")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
    )
    application.include_router(eval_auth_router)
    application.include_router(demo_auth_router)
    application.include_router(profile_router)
    application.include_router(restaurants_router)
    application.include_router(cart_router)
    application.include_router(orders_router)
    application.include_router(agent_chat_router)

    @application.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        """Report whether the API process is responding."""
        return {"status": "ok"}

    return application

app = create_app()
