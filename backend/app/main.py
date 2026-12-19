"""FastAPI application entry point for Local News AI."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.core.errors import register_exception_handlers, sanitize_error_message
from app.core.logging_config import configure_logging
from app.dependencies import (
    get_browser_reader,
    get_cleanup_service,
    get_database_manager,
    get_domain_consolidator,
    get_learning_manager,
    get_pcm_engine,
    get_profile_manager,
    get_settings_repository,
)
from app.routers import (
    agent,
    chat,
    conversations,
    health,
    ollama,
    profile,
    search,
    settings as settings_router,
    skills as skills_router,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Configure logging, initialize SQLite + migrations, and start/stop optional Playwright cleanly."""
    app_settings = get_settings()
    level = getattr(logging, app_settings.log_level, logging.INFO)
    configure_logging(
        log_dir=app_settings.resolved_log_dir,
        level=level,
        extra_secrets=[app_settings.brave_search_api_key.strip()],
    )
    logger.info(
        "Starting %s v%s (model=%s, timezone=%s, browser_enabled=%s)",
        app_settings.app_name,
        app_settings.app_version,
        app_settings.ollama_model,
        app_settings.default_timezone,
        app_settings.browser_enabled,
    )

    db_manager = get_database_manager(app_settings)
    await db_manager.initialize()
    await get_settings_repository(settings=app_settings, db=db_manager).get_settings()

    profile_manager = get_profile_manager(db=db_manager)
    await profile_manager.ensure_seeded()

    cleanup_service = get_cleanup_service(settings=app_settings, db=db_manager)
    try:
        cleanup_report = await cleanup_service.run_cleanup(create_backup=False)
        if cleanup_report.details:
            logger.info(
                "Part 03 startup cleanup archived %d obs / %d knowledge and flagged %d obs / %d knowledge",
                cleanup_report.archived_observations,
                cleanup_report.archived_knowledge,
                cleanup_report.flagged_observations,
                cleanup_report.flagged_knowledge,
            )
    except Exception as exc:
        logger.warning(
            "Non-destructive cleanup startup pass encountered an error: %s",
            sanitize_error_message(str(exc)),
        )

    try:
        await get_domain_consolidator(db=db_manager).consolidate_all(record_version=False)
    except Exception as exc:
        logger.warning(
            "Domain consolidation startup pass encountered an error: %s",
            sanitize_error_message(str(exc)),
        )

    try:
        await get_pcm_engine(app_settings).get_current_model(auto_initialize=True)
    except Exception as exc:
        logger.warning(
            "PCM startup initialization encountered an error: %s",
            sanitize_error_message(str(exc)),
        )

    learning_manager = get_learning_manager(app_settings)
    try:
        await learning_manager.start()
    except Exception as exc:
        logger.warning(
            "PCI learning worker failed to start safely: %s",
            sanitize_error_message(str(exc)),
        )

    browser_reader = get_browser_reader(app_settings)
    try:
        await browser_reader.startup()
    except Exception as exc:
        logger.warning(
            "Optional browser initialization encountered an error (continuing without browser): %s",
            sanitize_error_message(str(exc)),
        )

    try:
        yield
    finally:
        logger.info("Shutting down %s...", app_settings.app_name)
        await learning_manager.stop()
        await browser_reader.shutdown()
        await db_manager.close()
        logger.info("Shutdown complete.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Local-first AI assistant backend powered by Ollama and SQLite.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @application.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    register_exception_handlers(application)

    application.include_router(health.router)
    application.include_router(ollama.router)
    application.include_router(search.router)
    application.include_router(settings_router.router)
    application.include_router(profile.router)
    application.include_router(skills_router.router)
    application.include_router(conversations.router)
    application.include_router(chat.router)
    application.include_router(agent.router)

    return application


app = create_app()
