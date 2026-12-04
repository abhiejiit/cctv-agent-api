"""FastAPI application factory and local entry point."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from app.api.router import router
from app.config import AppSettings, load_settings
from app.errors import register_exception_handlers
from app.planning.classifier import LLMIntentClassifier
from app.orchestration.intent_router import IntentAgentRouter
from app.security.input_guardrails import InputGuardrails
from app.security.llm_input_filter import LLMInputFilter
from app.security.rate_limits import InMemoryRateLimiter
from app.services.conversation_history_service import (
    ConversationHistoryService,
    create_redis_client,
)
from app.services.camera_service_provider import configure_camera_data_service
from app.services.mock_camera_data_service import MockCameraDataService
from app.services.yolo_image_camera_data_service import YOLOImageCameraDataService
from app.telemetry.logging import bind_request_log_span, configure_logging, reset_request_log_span
from app.telemetry.metrics import AppMetrics
from app.telemetry.tracing import configure_tracing, flush_tracing, instrument_http_client
from app.workflow.request_flow import RequestWorkflow


REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: AppSettings | None = None) -> FastAPI:
    configured_settings = settings or load_settings()
    configure_logging(
        configured_settings.application.log_level,
        capture_logs_in_spans=configured_settings.tracing.capture_logs_in_spans,
    )
    logging.getLogger(__name__).info(
        "Effective LLM configuration classifier=%s/%s thinking_model=%s think=%s guardrail=%s",
        configured_settings.llm.provider,
        configured_settings.llm.model,
        configured_settings.llm.thinking_model,
        configured_settings.llm.think,
        configured_settings.guardrail_llm.model,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            max(configured_settings.llm.timeout_seconds, configured_settings.guardrail_llm.timeout_seconds)
        )
        provider = configure_tracing(application, configured_settings.tracing)
        application.state.tracer_provider = provider
        history_service: ConversationHistoryService | None = None
        try:
            camera_data_service = (
                YOLOImageCameraDataService(configured_settings.object_detection)
                if configured_settings.object_detection.enabled
                else MockCameraDataService()
            )
            configure_camera_data_service(camera_data_service)
            application.state.camera_data_service = camera_data_service
            if configured_settings.conversation_history.enabled:
                redis_client = create_redis_client(
                    configured_settings.conversation_history.redis_url,
                    configured_settings.conversation_history.connect_timeout_seconds,
                    configured_settings.conversation_history.socket_timeout_seconds,
                )
                history_service = ConversationHistoryService(
                    redis_client,
                    configured_settings.conversation_history.key_prefix,
                    configured_settings.conversation_history.ttl_seconds,
                )
            application.state.conversation_history_service = history_service
            async with httpx.AsyncClient(timeout=timeout) as client:
                instrument_http_client(client, provider)
                application.state.http_client = client
                application.state.request_semaphore = asyncio.Semaphore(
                    configured_settings.api.max_concurrent_requests
                )
                agent_semaphore = asyncio.Semaphore(configured_settings.api.max_concurrent_agents)
                classifier = LLMIntentClassifier(
                    client=client,
                    config=configured_settings.llm,
                    catalog=configured_settings.camera_catalog,
                    tracing_config=configured_settings.tracing,
                )
                llm_input_filter = LLMInputFilter(
                    client=client,
                    llm_config=configured_settings.guardrail_llm,
                    filter_config=configured_settings.guardrails.llm_filter,
                    tracing_config=configured_settings.tracing,
                )
                agent_router = IntentAgentRouter(
                    config=configured_settings.crewai,
                    llm_config=configured_settings.llm,
                    tracing_config=configured_settings.tracing,
                    agent_semaphore=agent_semaphore,
                    agent_timeout_seconds=configured_settings.api.agent_timeout_seconds,
                    agent_admission_timeout_seconds=configured_settings.api.agent_admission_timeout_seconds,
                    metrics=application.state.metrics,
                )
                application.state.request_workflow = RequestWorkflow(
                    guardrails=InputGuardrails(configured_settings.guardrails),
                    llm_input_filter=llm_input_filter,
                    classifier=classifier,
                    agent_router=agent_router,
                    camera_catalog=configured_settings.camera_catalog,
                    metrics=application.state.metrics,
                    conversation_history_service=history_service,
                    tracing_config=configured_settings.tracing,
                )
                application.state.rate_limiter = InMemoryRateLimiter(
                    configured_settings.api.max_requests_per_minute
                )
                yield
        finally:
            if history_service is not None:
                try:
                    await history_service.close()
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "Redis client close failed error_type=%s", type(exc).__name__
                    )
            flush_tracing(provider)

    application = FastAPI(
        title=configured_settings.application.name,
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = configured_settings
    application.state.metrics = AppMetrics()
    application.state.tracer_provider = None

    application.mount(
        "/assets",
        StaticFiles(directory=STATIC_DIR / "assets"),
        name="frontend-assets",
    )

    @application.get("/", include_in_schema=False)
    async def customer_chat() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        supplied_id = request.headers.get("X-Request-ID", "")
        request_id = supplied_id if REQUEST_ID_PATTERN.fullmatch(supplied_id) else str(uuid.uuid4())
        request.state.request_id = request_id
        log_context_token = bind_request_log_span(trace.get_current_span())
        try:
            response = await call_next(request)
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Unhandled request failure request_id=%s error_type=%s",
                request_id,
                type(exc).__name__,
            )
            trace.get_current_span().set_status(Status(StatusCode.ERROR, "unhandled request failure"))
            trace.get_current_span().set_attribute("error.type", type(exc).__name__)
            metrics = getattr(request.app.state, "metrics", None)
            if metrics is not None:
                metrics.observe_request("error")
                metrics.observe_stage("request", "error", 0.0)
            response = JSONResponse(
                status_code=500,
                content={
                    "detail": "An unexpected error occurred.",
                    "request_id": request_id,
                },
            )
        finally:
            reset_request_log_span(log_context_token)
        response.headers["X-Request-ID"] = request_id
        return response

    application.include_router(router)
    register_exception_handlers(application)
    return application


app = create_app()
