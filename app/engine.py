import time
from typing import Iterator, List, Optional

import torch

from . import audio, streaming
from .config import settings
from .metrics import AUDIO_SECONDS, MODEL_READY, RTF


class TTSEngine:
    def __init__(self) -> None:
        self.generator = None
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def sample_rate(self) -> int:
        return self.generator.sample_rate

    def load(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        from generator import load_miso_8b  # imported lazily; provided by the misotts package

        self.generator = load_miso_8b(
            device=settings.device,
            model_path_or_repo_id=settings.miso_repo,
            dtype=torch.bfloat16,
        )

    def warmup(self) -> None:
        """Pay the torch.compile + CUDA-graph capture cost before serving traffic."""
        for _ in range(settings.warmup_iters):
            self.generator.generate(text="warm up.", speaker=0, context=[], max_audio_length_ms=2000)
        if settings.device.startswith("cuda"):
            torch.cuda.synchronize()
        self._ready = True
        MODEL_READY.set(1)

    def build_context(self, reference_text: str, reference_audio: bytes) -> list:
        from generator import Segment

        ref = audio.load_reference(reference_audio, self.sample_rate)
        return [Segment(speaker=0, text=reference_text, audio=ref)]

    def synthesize(
        self,
        text: str,
        speaker: int,
        response_format: str,
        context: Optional[list] = None,
        max_audio_length_ms: float = settings.default_max_audio_ms,
        temperature: float = settings.default_temperature,
        topk: int = settings.default_topk,
    ) -> tuple[bytes, str]:
        """Blocking, full-clip synthesis (watermarked by upstream generate())."""
        t0 = time.perf_counter()
        wav = self.generator.generate(
            text=text, speaker=speaker, context=context or [],
            max_audio_length_ms=max_audio_length_ms, temperature=temperature, topk=topk,
        )
        secs = wav.shape[-1] / self.sample_rate
        AUDIO_SECONDS.inc(secs)
        RTF.set((time.perf_counter() - t0) / max(secs, 1e-6))
        return audio.encode(wav, response_format, self.sample_rate)

    def stream(
        self,
        text: str,
        speaker: int,
        response_format: str,
        context: Optional[list] = None,
        max_audio_length_ms: float = settings.default_max_audio_ms,
        temperature: float = settings.default_temperature,
        topk: int = settings.default_topk,
    ) -> tuple[Iterator[bytes], str]:
        """Return (byte iterator, content-type) for chunked streaming responses."""
        fmt = response_format.lower()
        pcm_iter = self._pcm_stream(
            text, speaker, context or [], max_audio_length_ms, temperature, topk
        )

        if fmt == "pcm":
            return pcm_iter, audio.CONTENT_TYPES["pcm"]
        if fmt == "wav":
            return self._wav_stream(pcm_iter), audio.CONTENT_TYPES["wav"]
        return (
            audio.ffmpeg_pipe_stream(pcm_iter, fmt, self.sample_rate),
            audio.CONTENT_TYPES[fmt],
        )

    def _pcm_stream(self, text, speaker, context, max_ms, temperature, topk) -> Iterator[bytes]:
        from watermarking import MISO_TTS_WATERMARK, watermark

        import torchaudio

        t0 = time.perf_counter()
        total_secs = 0.0
        for chunk in streaming.stream_waveform(
            self.generator, text, speaker, context, max_ms, temperature, topk,
            settings.stream_chunk_frames,
        ):
            if settings.stream_watermark:
                chunk, wm_sr = watermark(
                    self.generator._watermarker, chunk, self.sample_rate, MISO_TTS_WATERMARK
                )
                if wm_sr != self.sample_rate:
                    chunk = torchaudio.functional.resample(chunk, wm_sr, self.sample_rate)
            secs = chunk.shape[-1] / self.sample_rate
            total_secs += secs
            AUDIO_SECONDS.inc(secs)
            yield audio.tensor_to_pcm16(chunk)
        if total_secs > 0:
            RTF.set((time.perf_counter() - t0) / total_secs)

    def _wav_stream(self, pcm_iter: Iterator[bytes]) -> Iterator[bytes]:
        yield audio.wav_stream_header(self.sample_rate)
        yield from pcm_iter


engine = TTSEngine()
