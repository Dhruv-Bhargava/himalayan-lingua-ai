"""Opt-in community service."""

import os

from fastapi.responses import JSONResponse

from .db import Store
from .routes import create_router


def mount(app, root):
    app.include_router(create_router(Store(root)))
    origin = os.getenv("HLA_COMMUNITY_ORIGIN", "http://localhost:3000")

    @app.middleware("http")
    async def community_headers(request, call_next):
        if not request.url.path.startswith("/community/api/"):
            return await call_next(request)
        if request.method in {"POST", "PUT", "DELETE", "PATCH"} and (
            request.headers.get("x-community-request") != "1"
            or request.headers.get("origin", origin) != origin
        ):
            response = JSONResponse(
                {"detail": "Invalid request origin"}, status_code=403
            )
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response
