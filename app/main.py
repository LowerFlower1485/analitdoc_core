"""Точка входа: uvicorn app.main:create_app --factory"""
import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import documents, health, mock_views, vehicles
from app.config import Settings
from app.errors import AppError
from app.services.container import Services, build_services


def _configure_logging() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def create_app(
    settings: Optional[Settings] = None,
    *,
    llm: Any = None,
    ocr_factory: Optional[Callable[[], Any]] = None,
    external_system: Any = None,
    clock: Any = None,
) -> FastAPI:
    _configure_logging()
    settings = settings or Settings.from_env()
    services: Services = build_services(settings, llm=llm, ocr_factory=ocr_factory, external_system=external_system, clock=clock)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        services.close()

    app = FastAPI(title="AnalitDoc", version="0.2.0", lifespan=lifespan)
    app.state.services = services

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError):
        body = {"error": {"code": exc.code, "message": exc.message}}
        if exc.details is not None:
            body["error"]["details"] = exc.details
        return JSONResponse(status_code=exc.status_code, content=body)

    web_dir = Path(settings.web_dir)
    app.mount("/assets", StaticFiles(directory=web_dir), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(web_dir / "index.html")

    app.include_router(documents.router)
    app.include_router(vehicles.router)
    app.include_router(health.router)
    if settings.mock_views_enabled:
        app.include_router(mock_views.router)
    return app
