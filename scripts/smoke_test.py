"""Dependency-free smoke test for the running server.

Usage:
    BASE_URL=http://localhost:8000 API_KEY=... python scripts/smoke_test.py
"""
import json
import os
import urllib.request

BASE = os.getenv("BASE_URL", "http://localhost:8000").rstrip("/")
KEY = os.getenv("API_KEY")


def _headers(ct="application/json"):
    h = {"Content-Type": ct}
    if KEY:
        h["Authorization"] = f"Bearer {KEY}"
    return h


def _post(path, body):
    req = urllib.request.Request(
        f"{BASE}{path}", data=json.dumps(body).encode(), headers=_headers(), method="POST"
    )
    return urllib.request.urlopen(req, timeout=300)


def main():
    print("GET /readyz ->", urllib.request.urlopen(f"{BASE}/readyz", timeout=10).status)

    print("POST /v1/audio/speech (mp3, non-stream) ...")
    resp = _post("/v1/audio/speech",
                 {"model": "miso-tts-8b", "voice": "nova",
                  "input": "Hello from Miso on H200.", "response_format": "mp3"})
    with open("smoke.mp3", "wb") as f:
        f.write(resp.read())
    print("  wrote smoke.mp3")

    print("POST /v1/audio/speech (pcm, streaming) ...")
    resp = _post("/v1/audio/speech",
                 {"model": "miso-tts-8b", "voice": "alloy",
                  "input": "This one streams as it is generated.",
                  "response_format": "pcm", "stream": True})
    total = 0
    with open("smoke_stream.pcm", "wb") as f:
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            total += len(chunk)
            f.write(chunk)
    print(f"  wrote smoke_stream.pcm ({total} bytes of 24kHz s16le mono)")
    print("OK")


if __name__ == "__main__":
    main()
