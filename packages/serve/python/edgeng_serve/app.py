"""FastAPI application assembly for EdgeNG multi-protocol serving."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from edgeng_serve.adapters.anthropic import create_anthropic_router
from edgeng_serve.adapters.openai_chat import create_openai_chat_router
from edgeng_serve.adapters.openai_responses import create_openai_responses_router
from edgeng_serve.async_engine import AsyncEngineProtocol
from edgeng_serve.codec_base import BaseModelCodec


def create_app(
    engine: AsyncEngineProtocol,
    codec: BaseModelCodec,
    model_name: str,
) -> FastAPI:
    """Create the unified EdgeNG FastAPI app exposing all three LLM protocols."""
    created_ts = int(time.time())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        attach = getattr(engine, "attach_loop", None)
        if attach is not None and engine.is_ready():
            attach()
        yield
        stop = getattr(engine, "stop", None)
        if stop is not None:
            stop()

    app = FastAPI(
        title="EdgeNG Serving API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> JSONResponse:
        ready = engine.is_ready()
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ok" if ready else "starting", "model": model_name},
        )

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": model_name,
                        "object": "model",
                        "created": created_ts,
                        "owned_by": "edgeng",
                    }
                ],
            }
        )

    @app.get("/metrics")
    async def metrics() -> JSONResponse:
        data: dict[str, Any] = dict(engine.get_metrics())
        data["model"] = model_name
        data["model_type"] = codec.model_type
        return JSONResponse(data)

    app.include_router(create_anthropic_router(engine, codec, model_name))
    app.include_router(create_openai_chat_router(engine, codec, model_name))
    app.include_router(create_openai_responses_router(engine, codec, model_name))
    return app
