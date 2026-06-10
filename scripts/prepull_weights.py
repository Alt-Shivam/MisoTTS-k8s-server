"""Pre-download all model assets into HF_HOME so pods start warm.

Runs CPU-only — suitable for a k8s initContainer that shares the model-cache PVC.
Needs HF_TOKEN (gated Llama 3.2 tokenizer). Idempotent: re-runs hit the cache.
"""
import os
import sys


def main() -> int:
    repo = os.getenv("MISO_REPO", "MisoLabs/MisoTTS")
    from huggingface_hub import hf_hub_download, snapshot_download

    print(f"[prepull] MisoTTS weights from {repo} ...", flush=True)
    hf_hub_download(repo_id=repo, filename="model.safetensors")

    print("[prepull] Mimi codec ...", flush=True)
    from moshi.models import loaders
    hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)

    print("[prepull] Llama 3.2 tokenizer (gated) ...", flush=True)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

    print("[prepull] SilentCipher watermarker ...", flush=True)
    try:
        snapshot_download("sony/silentcipher")
    except Exception as exc:  # non-fatal; loads lazily at runtime otherwise
        print(f"[prepull] WARN silentcipher prefetch failed: {exc}", flush=True)

    print("[prepull] done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
