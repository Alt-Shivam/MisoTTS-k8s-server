import os

_TRUE = {"1", "true", "yes", "on"}


def _b(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in _TRUE


class Settings:
    # Model / device
    device = os.getenv("DEVICE", "cuda")
    miso_repo = os.getenv("MISO_REPO", "MisoLabs/MisoTTS")

    # Warmup pays the torch.compile + CUDA-graph cost before readiness flips true.
    warmup_iters = int(os.getenv("WARMUP_ITERS", "2"))

    # One autoregressive decode per GPU. setup_caches(1) upstream hardcodes batch=1,
    # so do NOT raise this above 1 without implementing batched generation first.
    max_concurrency = int(os.getenv("MAX_CONCURRENCY", "1"))

    # Reject (HTTP 429) when more than this many requests are in flight or waiting.
    queue_limit = int(os.getenv("QUEUE_LIMIT", "32"))

    # Per-request wall-clock budget (seconds) for non-streaming synthesis.
    request_timeout_s = float(os.getenv("REQUEST_TIMEOUT_S", "120"))

    # Streaming window: number of 80ms frames decoded+emitted per chunk.
    # Smaller = lower time-to-first-byte; larger = better watermark robustness.
    # 12 frames ~= 960ms.
    stream_chunk_frames = int(os.getenv("STREAM_CHUNK_FRAMES", "12"))

    # Apply the SilentCipher watermark to each streamed chunk. Keep on for
    # responsible AI-audio labeling; turning off lowers latency/CPU.
    stream_watermark = _b("STREAM_WATERMARK", True)

    # Sampling defaults (match upstream).
    default_temperature = float(os.getenv("DEFAULT_TEMPERATURE", "0.9"))
    default_topk = int(os.getenv("DEFAULT_TOPK", "50"))
    default_max_audio_ms = float(os.getenv("DEFAULT_MAX_AUDIO_MS", "90000"))

    # Optional bearer-token auth. If unset, auth is disabled.
    api_key = os.getenv("API_KEY") or None

    model_id = os.getenv("MODEL_ID", "miso-tts-8b")


settings = Settings()
