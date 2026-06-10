"""Incremental streaming generation.

This mirrors MisoTTS's `Generator.generate()` frame loop (generator.py) but yields
decoded audio in windows instead of returning a single tensor at the end. That is
what gives low time-to-first-byte. Because it binds to upstream internals
(`_model`, `_audio_tokenizer`, the `generate_frame` contract), it is pinned to a
specific MisoTTS commit via the Docker build.

NOTE: the streaming decode path must be validated on real GPU hardware — it could
not be executed in the environment where it was written. The non-streaming path
(engine.synthesize) calls upstream `generate()` directly and is unaffected.
"""
from __future__ import annotations

import contextlib
from typing import Iterator, List

import torch

# Frame rate is fixed by Mimi: each generated frame is 80ms of audio (12.5 Hz).
MS_PER_FRAME = 80
MAX_SEQ_LEN = 2048


@torch.inference_mode()
def stream_waveform(
    generator,
    text: str,
    speaker: int,
    context: list,
    max_audio_length_ms: float,
    temperature: float,
    topk: int,
    chunk_frames: int,
) -> Iterator[torch.Tensor]:
    """Yield 1-D float waveform tensors (un-watermarked) as frames are produced."""
    model = generator._model
    device = generator.device
    model.reset_caches()

    max_generation_len = int(max_audio_length_ms / MS_PER_FRAME)

    tokens: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    for segment in context:
        seg_tokens, seg_mask = generator._tokenize_segment(segment)
        tokens.append(seg_tokens)
        masks.append(seg_mask)
    gen_tokens, gen_mask = generator._tokenize_text_segment(text, speaker)
    tokens.append(gen_tokens)
    masks.append(gen_mask)

    prompt = torch.cat(tokens, dim=0).long().to(device)
    prompt_mask = torch.cat(masks, dim=0).bool().to(device)

    curr_tokens = prompt.unsqueeze(0)
    curr_mask = prompt_mask.unsqueeze(0)
    curr_pos = torch.arange(0, prompt.size(0)).unsqueeze(0).long().to(device)

    max_context_len = MAX_SEQ_LEN - max_generation_len
    if curr_tokens.size(1) >= max_context_len:
        raise ValueError(
            f"Input too long: prompt must be below {max_context_len} frames "
            f"(max_seq_len - max_generation_len)"
        )

    eos_pad = torch.zeros(1, 1, dtype=torch.long, device=device)

    # Use Mimi's streaming state when available so consecutive window decodes are
    # gapless (the convolutional decoder keeps state across calls).
    stream_factory = getattr(generator._audio_tokenizer, "streaming", None)
    decode_ctx = stream_factory(1) if callable(stream_factory) else contextlib.nullcontext()

    buffer: List[torch.Tensor] = []
    with decode_ctx:
        for _ in range(max_generation_len):
            sample = model.generate_frame(curr_tokens, curr_mask, curr_pos, temperature, topk)
            if torch.all(sample == 0):
                break  # EOS
            buffer.append(sample)

            curr_tokens = torch.cat([sample, eos_pad], dim=1).unsqueeze(1)
            curr_mask = torch.cat(
                [torch.ones_like(sample).bool(), torch.zeros(1, 1, dtype=torch.bool, device=device)],
                dim=1,
            ).unsqueeze(1)
            curr_pos = curr_pos[:, -1:] + 1

            if len(buffer) >= chunk_frames:
                yield _decode(generator, buffer)
                buffer = []

        if buffer:
            yield _decode(generator, buffer)


def _decode(generator, frames: List[torch.Tensor]) -> torch.Tensor:
    stacked = torch.stack(frames).permute(1, 2, 0)  # (1, K, T)
    return generator._audio_tokenizer.decode(stacked).squeeze(0).squeeze(0)
