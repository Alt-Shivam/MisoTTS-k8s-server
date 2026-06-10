# MisoTTS k8s server

Production serving layer for [MisoLabs/MisoTTS](https://github.com/MisoLabsAI/MisoTTS)
(an 8B autoregressive RVQ-transformer TTS model). The upstream repo ships inference
code only — no API, no container, no deployment. This repo adds:

- **OpenAI-compatible API** — `POST /v1/audio/speech`, `GET /v1/models`, drop-in for the OpenAI SDK.
- **Streaming** — low time-to-first-byte via incremental Mimi decode (`stream: true` or `response_format: pcm`).
- **Voice cloning** — `POST /v1/audio/clone` (reference clip + transcript), beyond the fixed named voices.
- **Container + k8s** — Dockerfile, KEDA autoscaling on queue depth, PVC weight cache, PDB, Prometheus metrics.
- **Best quality** — bf16 (no quantization; H200 has the VRAM), watermark preserved, `torch.compile` warmed at startup.

> Built against MisoTTS commit `cd7dde1` (pinned in the Dockerfile). The model is
> licensed by MisoLabs — review their LICENSE before production use.

## Architecture at a glance

```
client ──HTTP──> Ingress ──> Service ──> [misotts pod]  (1 H200 GPU each)
                                          ├─ FastAPI (OpenAI API, auth, queue, metrics)
                                          ├─ one in-flight decode per GPU (semaphore)
                                          └─ MisoTTS 8B (bf16, torch.compile)
KEDA scales replicas 1..8 on tts_queue_depth (Prometheus).
```

Why this shape: MisoTTS generates audio **frame-by-frame** (12.5 Hz), so it is
latency/bandwidth-bound and `setup_caches(1)` hardcodes batch size 1. One decode
per GPU is the safe unit; concurrency comes from **horizontal replicas**, not from
threading a single model. See [Scaling](#scaling-5-25-concurrent) for the batching note.

## Prerequisites

- An NVIDIA GPU node pool (H200 assumed; `sm_90` supported by torch 2.4 / CUDA 12.4).
- NVIDIA GPU Operator (device plugin + DCGM) installed.
- An **HF token with access to the gated `meta-llama/Llama-3.2-1B`** tokenizer
  (request access on HF first) — the model fails to start without it.
- For autoscaling: KEDA + Prometheus (Prometheus Operator for the ServiceMonitor).
- For the shared weight cache: an RWX StorageClass (NFS/CephFS/Filestore), or switch
  to a per-replica RWO StatefulSet (see `k8s/pvc.yaml`).

## API

### `POST /v1/audio/speech` (OpenAI-compatible)

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H 'Authorization: Bearer $API_KEY' -H 'Content-Type: application/json' \
  -d '{"model":"miso-tts-8b","voice":"nova","input":"Hello from Miso.","response_format":"mp3"}' \
  -o out.mp3
```

With the OpenAI SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
client.audio.speech.create(model="miso-tts-8b", voice="nova",
    input="Hello from Miso.").stream_to_file("out.mp3")
```

Fields: `voice` (alloy/echo/fable/onyx/nova/shimmer → speaker 0–5), `response_format`
(`mp3`,`opus`,`aac`,`flac`,`wav`,`pcm`), `stream` (bool). Extensions: `temperature`,
`topk`, `max_audio_length_ms`. **`speed` is accepted but ignored** — the model has no
speed control and faking it via resampling shifts pitch.

Streaming returns chunked audio; use `response_format: pcm` (raw 24 kHz s16le mono)
for the lowest latency, or `stream: true` with a compressed format.

### `POST /v1/audio/clone` (voice cloning, multipart)

```bash
curl -X POST http://localhost:8000/v1/audio/clone \
  -F input="Speak this in the reference voice." \
  -F reference_text="exact transcript of the reference clip" \
  -F reference_audio=@prompt.wav \
  -F response_format=pcm -F stream=true --output cloned.pcm
```

Quality tip: send a **5–15 s clean reference** with an accurate transcript.

## Local run

```bash
cp .env.example .env   # set HF_TOKEN
docker compose up --build
python scripts/smoke_test.py
```

## Deploy to k8s

```bash
# 1. Image (or let GitHub Actions build/push to GHCR)
make build push IMAGE=ghcr.io/<you>/misotts-k8s-server TAG=0.1.0

# 2. Secret with the HF token (and optional API key)
kubectl create namespace misotts
kubectl -n misotts create secret generic misotts-secrets \
  --from-literal=HF_TOKEN=hf_xxx --from-literal=API_KEY=your-key

# 3. Everything else
kubectl apply -k k8s/
kubectl -n misotts rollout status deploy/misotts   # first start: pre-pull + compile
```

Adjust before applying: the `nvidia.com/gpu.product` nodeSelector in
`deployment.yaml`, the Ingress host, the Prometheus address in
`keda-scaledobject.yaml`, and the image ref in `k8s/kustomization.yaml`.

## Scaling (5–25 concurrent)

Each replica serves **one decode at a time** and rejects (HTTP 429) past
`QUEUE_LIMIT`. KEDA scales replicas on `tts_queue_depth`. For 5–25 concurrent
requests, plan for ~one H200 per ~3 in-flight (tunable via the KEDA `threshold`).

**Want many concurrent realtime streams on fewer GPUs?** That needs **batched
generation**, which is a real fork of the upstream loop, not a config flag:
`setup_caches(batch)`, padded/batched `generate_frame`, per-row EOS masking, and
dynamic admission into the batch. It's the phase-2 lever to cut GPU cost ~4×.
Quality is unaffected. Start horizontal, measure with the metrics below, then decide.

## Observability

App metrics at `/metrics` (Prometheus): `tts_rtf` (real-time factor),
`tts_queue_depth`, `tts_inflight`, `tts_ttfb_seconds`, `tts_latency_seconds`,
`tts_audio_seconds_total`, `tts_requests_total`. Pair with **DCGM exporter** for
GPU utilization/memory/temperature. Autoscale on queue depth, alert on RTF > 1.

## Tuning knobs (env)

| Var | Default | Notes |
|-----|---------|-------|
| `STREAM_CHUNK_FRAMES` | 12 | Frames per streamed chunk (~80 ms each). Lower = faster TTFB, more watermark/seam artifacts. |
| `STREAM_WATERMARK` | true | Per-chunk SilentCipher watermark. Keep on for responsible AI-audio labeling. |
| `MAX_CONCURRENCY` | 1 | Decodes per GPU. **Do not raise without batched generation.** |
| `QUEUE_LIMIT` | 32 | In-flight+waiting before 429. |
| `REQUEST_TIMEOUT_S` | 120 | Non-streaming budget. |
| `WARMUP_ITERS` | 2 | Warmup generations before readiness. |

## Validated vs. needs-hardware-check

The non-streaming and cloning paths are direct derivations of upstream `generate()`.
The **streaming decode path could not be executed where it was written (no GPU)** —
validate gapless audio, per-chunk watermark quality, and `STREAM_CHUNK_FRAMES`
tuning on your H200, plus first-request `torch.compile` warmup timing.
```
