from typing import Optional

from pydantic import BaseModel, Field

from .config import settings

# OpenAI's named voices mapped to MisoTTS integer speaker IDs.
VOICE_MAP = {"alloy": 0, "echo": 1, "fable": 2, "onyx": 3, "nova": 4, "shimmer": 5}
SUPPORTED_FORMATS = {"mp3", "opus", "aac", "flac", "wav", "pcm"}


class SpeechRequest(BaseModel):
    model: str = settings.model_id
    input: str = Field(..., min_length=1)
    voice: str = "alloy"
    response_format: str = "mp3"
    speed: float = 1.0  # accepted for OpenAI compatibility; not applied (see README)
    stream: bool = False

    # MisoTTS extensions (ignored by standard OpenAI clients).
    max_audio_length_ms: float = settings.default_max_audio_ms
    temperature: float = settings.default_temperature
    topk: int = settings.default_topk

    def speaker_id(self) -> int:
        return VOICE_MAP.get(self.voice, 0)
