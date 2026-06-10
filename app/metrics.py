from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "tts_requests_total", "TTS requests by endpoint and outcome", ["endpoint", "status"]
)
LATENCY = Histogram(
    "tts_latency_seconds", "End-to-end synthesis latency", ["endpoint"],
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128),
)
TTFB = Histogram(
    "tts_ttfb_seconds", "Streaming time-to-first-byte",
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8),
)
RTF = Gauge(
    "tts_rtf", "Real-time factor (gen_seconds / audio_seconds); <1 is faster than realtime"
)
AUDIO_SECONDS = Counter("tts_audio_seconds_total", "Total seconds of audio synthesized")
INFLIGHT = Gauge("tts_inflight", "Requests currently holding the GPU")
QUEUE_DEPTH = Gauge("tts_queue_depth", "Requests waiting + running (autoscale on this)")
MODEL_READY = Gauge("tts_model_ready", "1 once the model is loaded and warmed up")
