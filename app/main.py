import asyncio
import queue as _queue
import threading
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable, Iterator, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .audio import CONTENT_TYPES
from .config import settings
from .engine import engine
from .metrics import INFLIGHT, LATENCY, QUEUE_DEPTH, REQUESTS, TTFB
from .schemas import SUPPORTED_FORMATS, SpeechRequest

_sem = asyncio.Semaphore(settings.max_concurrency)
_pending = 0  # waiting + running; single-threaded event loop makes this safe


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    engine.warmup()
    yield


app = FastAPI(title="MisoTTS OpenAI-compatible server", lifespan=lifespan)


def require_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if settings.api_key and authorization != f"Bearer {settings.api_key}":
        raise HTTPException(status_code=401, detail="Invalid API key")


@asynccontextmanager
async def admit(endpoint: str):
    """Backpressure + GPU serialization. 429 once the queue is full."""
    global _pending
    if _pending >= settings.queue_limit:
        REQUESTS.labels(endpoint, "overloaded").inc()
        raise HTTPException(status_code=429, detail="Server busy, retry later")
    _pending += 1
    QUEUE_DEPTH.set(_pending)
    try:
        async with _sem:
            INFLIGHT.inc()
            try:
                yield
            finally:
                INFLIGHT.dec()
    finally:
        _pending -= 1
        QUEUE_DEPTH.set(_pending)


async def _aiter_blocking(make_iter: Callable[[], Iterator[bytes]], maxsize: int = 8) -> AsyncIterator[bytes]:
    """Drive a blocking byte iterator from a worker thread with backpressure."""
    loop = asyncio.get_running_loop()
    q: _queue.Queue = _queue.Queue(maxsize=maxsize)
    sentinel = object()

    def worker():
        try:
            for item in make_iter():
                q.put(item)
        except Exception as exc:  # surfaced to the consumer
            q.put(exc)
        finally:
            q.put(sentinel)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = await loop.run_in_executor(None, q.get)
        if item is sentinel:
            break
        if isinstance(item, Exception):
            raise item
        yield item


def _validate_format(fmt: str) -> str:
    fmt = fmt.lower()
    if fmt not in SUPPORTED_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported response_format: {fmt}")
    return fmt


# ---------------------------------------------------------------- health & meta


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"status": "ready"}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{"id": settings.model_id, "object": "model", "owned_by": "misolabs"}],
    }


# ---------------------------------------------------------------- synthesis


async def _stream_response(endpoint: str, build: Callable[[], tuple[Iterator[bytes], str]], ctype: str):
    async def body():
        async with admit(endpoint):
            t0 = time.perf_counter()
            iterator, _ = build()
            first = True
            async for chunk in _aiter_blocking(iterator):
                if first:
                    TTFB.observe(time.perf_counter() - t0)
                    first = False
                yield chunk
            REQUESTS.labels(endpoint, "ok").inc()

    return StreamingResponse(body(), media_type=ctype)


@app.post("/v1/audio/speech", dependencies=[Depends(require_auth)])
async def speech(req: SpeechRequest):
    fmt = _validate_format(req.response_format)
    speaker = req.speaker_id()

    if req.stream or fmt == "pcm":
        def build():
            return engine.stream(
                text=req.input, speaker=speaker, response_format=fmt,
                max_audio_length_ms=req.max_audio_length_ms,
                temperature=req.temperature, topk=req.topk,
            )
        return await _stream_response("speech", build, CONTENT_TYPES[fmt])

    async with admit("speech"):
        try:
            with LATENCY.labels("speech").time():
                data, ctype = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        None, engine.synthesize, req.input, speaker, fmt, None,
                        req.max_audio_length_ms, req.temperature, req.topk,
                    ),
                    timeout=settings.request_timeout_s,
                )
        except asyncio.TimeoutError:
            REQUESTS.labels("speech", "timeout").inc()
            raise HTTPException(status_code=504, detail="Generation timed out")
    REQUESTS.labels("speech", "ok").inc()
    return Response(content=data, media_type=ctype)


@app.post("/v1/audio/clone", dependencies=[Depends(require_auth)])
async def clone(
    input: str = Form(...),
    reference_text: str = Form(...),
    reference_audio: UploadFile = File(...),
    response_format: str = Form("pcm"),
    stream: bool = Form(True),
    max_audio_length_ms: float = Form(settings.default_max_audio_ms),
    temperature: float = Form(settings.default_temperature),
    topk: int = Form(settings.default_topk),
):
    fmt = _validate_format(response_format)
    raw = await reference_audio.read()
    context = engine.build_context(reference_text, raw)

    if stream or fmt == "pcm":
        def build():
            return engine.stream(
                text=input, speaker=0, response_format=fmt, context=context,
                max_audio_length_ms=max_audio_length_ms, temperature=temperature, topk=topk,
            )
        return await _stream_response("clone", build, CONTENT_TYPES[fmt])

    async with admit("clone"):
        try:
            with LATENCY.labels("clone").time():
                data, ctype = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        None, engine.synthesize, input, 0, fmt, context,
                        max_audio_length_ms, temperature, topk,
                    ),
                    timeout=settings.request_timeout_s,
                )
        except asyncio.TimeoutError:
            REQUESTS.labels("clone", "timeout").inc()
            raise HTTPException(status_code=504, detail="Generation timed out")
    REQUESTS.labels("clone", "ok").inc()
    return Response(content=data, media_type=ctype)
