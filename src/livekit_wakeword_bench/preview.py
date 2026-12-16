"""A few clean clips of the wake word, to listen to before generating a whole dataset.

TTS voices do not all say a phrase the same way, and a brand name can come out wrong from every
one of them. A model trained on a wrong pronunciation misses the real wake word without any
error, so the clips are worth a listen first: they are made exactly as `generate` would make the
positives (same voices, text, phonemes and cache), without noise or rooms.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from .config import BenchConfig, make_config
from .generate import generation_voices
from .phonemes import provider_options, render_phrase
from .tts import Synthesizer, TTSRequest
from .voices import Voice, split_voices


@dataclass(frozen=True)
class PreviewClip:
    path: Path | None  # None: the request failed
    model: str  # "provider/model"
    voice: str  # the voice's name
    text: str  # what the voice was asked to say (before phonemes)

    @property
    def provider(self) -> str:
        return self.model.split("/")[0]


def _pick(voices: list[Voice], n: int, per_model: int, seed: int) -> list[Voice]:
    """Up to `per_model` voices from each model, alternating models, `n` at most."""
    by_model: dict[str, list[Voice]] = {}
    for v in sorted(
        voices, key=lambda v: hashlib.sha1(f"{seed}:preview:{v.key}".encode()).hexdigest()
    ):
        by_model.setdefault(v.model, []).append(v)
    picked: list[Voice] = []
    for i in range(per_model):
        for m in sorted(by_model):
            if i < len(by_model[m]) and len(picked) < n:
                picked.append(by_model[m][i])
    return picked


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "voice"


def preview_config(
    cfg: BenchConfig, out: str | Path, n: int = 8, per_model: int = 2
) -> list[PreviewClip]:
    """Synthesize `n` clean positives with the voices training would use (`per_model` from each
    model) into `out` as `NN_<provider>_<voice>.wav`, replacing earlier preview clips (and no
    other file). Raises ValueError when no voice speaks the phrase and RuntimeError when every
    request failed."""
    out = Path(out)
    voices = split_voices(generation_voices(cfg), cfg.tts.test_voice_fraction, cfg.seed)[0]
    picked = _pick(voices, n, per_model, cfg.seed)
    texts = cfg.positive_texts or [cfg.wake_word]
    phonemes = cfg.tts.phonemes

    def request(i: int, v: Voice) -> tuple[str, TTSRequest]:
        text = texts[i % len(texts)]
        said = render_phrase(text, v.model, cfg.pronunciations) if phonemes else text
        extra = provider_options(v.model) if phonemes else {}
        return text, TTSRequest(v.model, v.id, said or text, 1.0, cfg.language, extra=extra)

    reqs = [request(i, v) for i, v in enumerate(picked)]

    async def run() -> list[Any]:
        async with Synthesizer(
            cfg.cache_path, cfg.tts.max_concurrency(), cfg.tts.sample_rate, retries=2
        ) as s:
            return await asyncio.gather(*(s.synthesize(r) for _, r in reqs))

    audio = asyncio.run(run())
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("[0-9][0-9]_*.wav"):  # earlier preview clips only
        old.unlink()
    clips = []
    for i, (v, (text, _), a) in enumerate(zip(picked, reqs, audio, strict=True)):
        path = None if a is None else out / f"{i + 1:02d}_{v.provider}_{_slug(v.name)}.wav"
        if path is not None:
            sf.write(path, a, cfg.tts.sample_rate)
        clips.append(PreviewClip(path, v.model, v.name, text))
    if clips and all(c.path is None for c in clips):
        raise RuntimeError(
            "every preview request failed: " + ", ".join(f"{c.model} {c.voice}" for c in clips)
        )
    return clips


def preview(
    wake_word: str | None = None,
    out: str | Path = "out/preview",
    *,
    config: str | Path | None = None,
    plan: str | None = None,
    n: int = 8,
    per_model: int = 2,
    **knobs: Any,
) -> list[PreviewClip]:
    """Preview clips of a wake word. Knobs are config paths with "__" for ".", as in `generate`:

    preview("hey livekit", "out/preview", pronunciations__livekit="L AY1 V | K IH2 T")
    """
    kv = {k.replace("__", "."): v for k, v in knobs.items()}
    cfg = make_config(wake_word, config, None, plan, kv)
    return preview_config(cfg, out, n=n, per_model=per_model)
