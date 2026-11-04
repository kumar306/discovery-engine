"""The http face of the rag service: `POST /v1/answer` streams one answer as server sent events.

The app checks the request, takes a place for the answer, and hands the stream of events of the
answer flow to the client. Everything about the answer itself (what is asked, what is shown, what
happens when the model fails) lives in the flow. Here are only the things http decides: the status
codes before the stream starts, the place each open stream holds, and making sure a client that
leaves stops the work behind it.
"""

import logging
import re
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from typing import Annotated, Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CollectorRegistry
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from libs.observability.health import Probe, add_health_routes
from libs.observability.logging import request_id_var
from libs.observability.metrics import RagMetrics
from libs.resilience.bulkhead import Bulkhead, Overloaded
from services.rag.context import derive_max_question_chars
from services.rag.events import encode_sse
from services.rag.flow import AnswerFlow
from services.rag.query_client import QueryUnavailable
from services.rag.settings import RagSettings

log = logging.getLogger("rag.request")

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]

# only plain safe characters are accepted from the client
# a header with newlines or control characters could forge extra log lines, that is log injection
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class RequestContext:
    """Gives every request an id (the client's if it is safe), in the logs and in the answer.

    It is a plain ASGI middleware, not the @app.middleware("http") kind: that kind buffers the
    way a streamed body is handled and breaks cancellation of a stream, which is the one thing
    this service must get right.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int, on_too_large: Callable[[], None]) -> None:
        self._app = app
        self._max_body_bytes = max_body_bytes
        self._on_too_large = on_too_large

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        candidate = Headers(scope=scope).get("x-request-id", "")
        request_id = candidate if _REQUEST_ID.fullmatch(candidate) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            declared = Headers(scope=scope).get("content-length", "")
            if declared.isdigit() and int(declared) > self._max_body_bytes:
                # said before the body is read, so one client cannot make us buffer unbounded memory
                self._on_too_large()
                refusal = JSONResponse(
                    status_code=413,
                    content={
                        "error": "payload_too_large",
                        "message": f"the body may not be bigger than {self._max_body_bytes} bytes",
                        "request_id": request_id,
                    },
                )
                await refusal(scope, receive, send_with_id)
            else:
                await self._app(scope, receive, send_with_id)
        finally:
            request_id_var.reset(token)


class EventStreamResponse(StreamingResponse):
    """A streamed answer that closes its generator itself when the response is over.

    A client that leaves cancels the write, and the generator is left suspended at its last
    yield. Nothing closes it until the garbage collector gets to it, and until then the model
    call stays open and the place in the admission limit stays taken. Closing it here, in a
    finally, makes both happen now.
    """

    def __init__(self, frames: AsyncGenerator[bytes, None], **kwargs: Any) -> None:
        super().__init__(frames, **kwargs)
        self._frames = frames

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._frames.aclose()


def create_app(
    flow: AnswerFlow,
    settings: RagSettings,
    metrics: RagMetrics,
    registry: CollectorRegistry,
    admission: Bulkhead | None = None,
    probes: Mapping[str, Probe] | None = None,
    lifespan: Lifespan | None = None,
) -> FastAPI:
    # settings that leave no room for a question stop the process here, before it serves anything
    max_question_chars = derive_max_question_chars(settings)

    class AnswerRequest(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)

        # surrounding space removed, never empty. the limit is derived from the token budget, so
        # it is in the OpenAPI document as it is, not as a number written by hand
        question: Annotated[
            str,
            StringConstraints(strip_whitespace=True, min_length=1, max_length=max_question_chars),
        ]

    app = FastAPI(title="rag service", lifespan=lifespan)
    app.add_middleware(
        RequestContext,
        max_body_bytes=settings.max_body_bytes,
        on_too_large=lambda: metrics.rejected.labels(reason="payload_too_large").inc(),
    )
    # the health routes are on the traffic port on purpose: a probe on a separate port could stay
    # green while the port that serves the clients is stuck
    # readiness asks for the search (query) only, never for the model: with the model down the
    # user still gets the products
    add_health_routes(
        app,
        probes=probes or {},
        registry=registry,
        alive=lambda: True,
        readiness_cache_s=settings.readiness_cache_s,
        probe_timeout_s=settings.probe_timeout_s,
    )
    admission = admission or Bulkhead(settings.max_inflight_requests, settings.admission_wait_s)

    def error_response(
        request: Request,
        status: int,
        error: str,
        message: str,
        headers: dict[str, str] | None = None,
        **extra: Any,
    ) -> JSONResponse:
        body = {"error": error, "message": message, "request_id": request.state.request_id, **extra}
        return JSONResponse(status_code=status, content=body, headers=headers)

    # a 503 always says when to come back, so clients back off instead of hammering
    retry_headers = {"Retry-After": str(settings.retry_after_s)}

    @app.post(
        "/v1/answer",
        response_model=None,
        responses={
            200: {"description": "server sent events: meta, token, citation, done"},
            413: {"description": "the body is bigger than the limit"},
            503: {"description": "the search is down, or every place is taken"},
        },
    )
    async def answer(body: AnswerRequest, request: Request) -> Response:
        # a place for the whole length of the stream, not only until the headers are out
        places = AsyncExitStack()
        try:
            await places.enter_async_context(admission)
        except Overloaded:
            metrics.overloaded.inc()
            return error_response(
                request,
                503,
                "overloaded",
                "too many answers at once, try again shortly",
                retry_headers,
            )
        events = flow.run(body.question, request.state.request_id)
        try:
            # the flow raises before its first event when the search is down, and until then
            # the status code is still ours to choose
            first = await anext(events)
        except QueryUnavailable:
            await places.aclose()
            return error_response(
                request, 503, "unavailable", "the search is not answering", retry_headers
            )
        except BaseException:
            await places.aclose()
            raise

        async def frames() -> AsyncGenerator[bytes, None]:
            try:
                yield encode_sse(first)
                async for event in events:
                    yield encode_sse(event)
            finally:
                await events.aclose()
                await places.aclose()

        return EventStreamResponse(
            frames(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        # 422: the request was understood but its content breaks our rules, sending it again
        # unchanged can never work. the input values are not echoed back
        fields = [
            {
                "field": "body"
                if item["type"] == "json_invalid"
                else ".".join(str(part) for part in item["loc"][1:]) or "body",
                "message": item["msg"],
                "type": item["type"],
            }
            for item in error.errors()
        ]
        if any(item["type"] == "string_too_long" for item in error.errors()):
            metrics.rejected.labels(reason="question_too_long").inc()
            return error_response(
                request,
                422,
                "question_too_long",
                f"the question may not be longer than {max_question_chars} characters",
                max_question_chars=max_question_chars,
            )
        metrics.rejected.labels(reason="invalid_request").inc()
        return error_response(
            request, 422, "validation_failed", "some fields break the rules", errors=fields
        )

    @app.exception_handler(Exception)
    async def unplanned(request: Request, error: Exception) -> JSONResponse:
        # anything unplanned before the stream starts: log it with the request id, tell the
        # client nothing
        log.exception("unhandled error")
        return error_response(request, 500, "internal_error", "something went wrong on our side")

    return app
