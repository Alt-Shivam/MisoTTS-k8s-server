import io
import struct
import subprocess
import threading
import wave
from typing import Iterator

import torch
import torchaudio

# OpenAI response_format -> (ffmpeg format, content-type)
_FFMPEG_FORMATS = {
    "mp3": ("mp3", "audio/mpeg"),
    "opus": ("opus", "audio/opus"),
    "aac": ("adts", "audio/aac"),
    "flac": ("flac", "audio/flac"),
}
CONTENT_TYPES = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
}


def tensor_to_pcm16(audio: torch.Tensor) -> bytes:
    """1-D float waveform in [-1, 1] -> raw signed 16-bit little-endian mono."""
    clamped = audio.detach().clamp(-1.0, 1.0).cpu()
    return (clamped * 32767.0).to(torch.int16).numpy().tobytes()


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def encode(audio: torch.Tensor, fmt: str, sample_rate: int) -> tuple[bytes, str]:
    """Encode a 1-D waveform tensor into the requested container/format."""
    fmt = fmt.lower()
    pcm = tensor_to_pcm16(audio)
    if fmt == "pcm":
        return pcm, CONTENT_TYPES["pcm"]
    if fmt == "wav":
        return pcm16_to_wav(pcm, sample_rate), CONTENT_TYPES["wav"]
    if fmt not in _FFMPEG_FORMATS:
        raise ValueError(f"Unsupported response_format: {fmt}")
    wav_bytes = pcm16_to_wav(pcm, sample_rate)
    ff_fmt, ctype = _FFMPEG_FORMATS[fmt]
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", ff_fmt, "pipe:1"],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    return out, ctype


def wav_stream_header(sample_rate: int) -> bytes:
    """A WAV header with unknown (max) sizes, for streaming raw PCM behind it."""
    byte_rate = sample_rate * 2  # mono, 16-bit
    return (
        b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16)
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    )


def ffmpeg_pipe_stream(pcm_chunks: Iterator[bytes], fmt: str, sample_rate: int) -> Iterator[bytes]:
    """Transcode a live PCM stream to a compressed format via a single ffmpeg process."""
    if fmt not in _FFMPEG_FORMATS:
        raise ValueError(f"Unsupported streaming response_format: {fmt}")
    ff_fmt, _ = _FFMPEG_FORMATS[fmt]
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error",
         "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
         "-f", ff_fmt, "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )

    def _feed():
        try:
            for chunk in pcm_chunks:
                proc.stdin.write(chunk)
        except (BrokenPipeError, ValueError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    writer = threading.Thread(target=_feed, daemon=True)
    writer.start()
    try:
        while True:
            data = proc.stdout.read(4096)
            if not data:
                break
            yield data
    finally:
        proc.stdout.close()
        proc.wait()
        writer.join(timeout=1)


def load_reference(raw: bytes, target_sr: int) -> torch.Tensor:
    """Decode an uploaded reference clip into a mono 1-D tensor at target_sr."""
    wav, sr = torchaudio.load(io.BytesIO(raw))
    mono = wav.mean(dim=0)
    if sr != target_sr:
        mono = torchaudio.functional.resample(mono, orig_freq=sr, new_freq=target_sr)
    return mono
