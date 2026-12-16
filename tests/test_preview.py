"""Preview clips and pronunciation readings (offline: TTS is faked)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from livekit_wakeword_bench.config import make_config
from livekit_wakeword_bench.phonemes import read_phrase
from livekit_wakeword_bench.preview import preview_config
from livekit_wakeword_bench.tts import Synthesizer, TTSRequest


def test_read_phrase_says_where_each_reading_comes_from() -> None:
    hey, livekit = read_phrase("Hey LiveKit!")
    assert (hey.word, hey.source, hey.arpabet) == ("hey", "dictionary", "HH EY1")
    assert livekit.source == "compound" and livekit.parts == ("live", "kit")
    assert livekit.arpabet == "L AY1 V | K IH2 T"  # the reading render_phrase uses
    assert "L IH1 V | K IH2 T" in livekit.alternatives  # "live" as in "live music"
    assert livekit.ipa == "ˈlaɪvˌkɪt"

    (given,) = read_phrase("livekit", {"LiveKit": "L IH1 V | K IH2 T"})
    assert given.source == "given" and given.arpabet == "L IH1 V | K IH2 T"
    assert given.alternatives == ("L AY1 V | K IH2 T",)

    (read,) = read_phrase("read")
    assert read.source == "dictionary" and read.alternatives  # red / reed
    (zork,) = read_phrase("zork")
    assert (zork.source, zork.arpabet, zork.ipa) == ("unknown", None, None)


@pytest.fixture
def fake_tts(monkeypatch: pytest.MonkeyPatch) -> list[TTSRequest]:
    """Synthesizer.synthesize returns a short tone (None for xai) and records the requests."""
    seen: list[TTSRequest] = []

    async def synthesize(self: Synthesizer, req: TTSRequest, load: bool = True) -> Any:
        seen.append(req)
        await asyncio.sleep(0)
        if req.provider == "xai":
            return None
        return np.full(2400, 0.1, dtype=np.float32)

    monkeypatch.setattr(Synthesizer, "synthesize", synthesize)
    return seen


def test_preview_uses_the_training_voices_and_phonemes(
    tmp_path: Path, fake_tts: list[TTSRequest]
) -> None:
    cfg = make_config("hey livekit", None, None, None, {"cache_dir": str(tmp_path / "cache")})
    out = tmp_path / "preview"
    out.mkdir()
    (out / "03_xai_Old.wav").write_bytes(b"")  # not listed by an earlier preview: kept
    (out / "mine.wav").write_bytes(b"")
    old = preview_config(cfg, out, n=3)  # this preview's clips are replaced by the next one
    fake_tts.clear()
    res = preview_config(cfg, out, n=8)

    assert len(fake_tts) == 8
    models = {r.model for r in fake_tts}
    assert len(models) == 4 and all(sum(r.model == m for r in fake_tts) == 2 for m in models)
    assert all(r.speed == 1.0 for r in fake_tts)
    cartesia = next(r for r in fake_tts if r.provider == "cartesia")
    assert "<<" in cartesia.text  # phoneme-steered, as `generate` sends it
    rime = next(r for r in fake_tts if r.provider == "rime")
    assert rime.extra == {"phonemize_between_brackets": True}

    made = [c.path for c in res if c.path]
    assert len(made) == 6 and {c.provider for c in res if not c.path} == {"xai"}
    kept = [out / "mine.wav", out / "03_xai_Old.wav"]
    assert sorted(out.glob("*.wav")) == sorted([*made, *kept])
    assert all(c.path is None or c.path in made or not c.path.exists() for c in old)
    audio, sr = sf.read(made[0])
    assert sr == cfg.tts.sample_rate and len(audio) == 2400
    assert {c.text for c in res} <= set(cfg.positive_texts)


def test_preview_in_plain_text(tmp_path: Path, fake_tts: list[TTSRequest]) -> None:
    knobs = {
        "language": "es",
        "tts.phonemes": False,
        "positive_texts": ["Hola, Laivkit"],  # what TTS should say
        "cache_dir": str(tmp_path),
    }
    cfg = make_config("hola livekit", None, None, None, knobs)
    res = preview_config(cfg, tmp_path / "p", n=3)
    assert [r.text for r in fake_tts] == ["Hola, Laivkit"] * 3
    assert all(r.extra == {} and r.language == "es" for r in fake_tts)
    assert len({r.model for r in fake_tts}) == 3  # one each from three providers first
    assert sum(c.path is not None for c in res) == 3 - sum(r.provider == "xai" for r in fake_tts)


def test_preview_fails_when_every_request_fails(tmp_path: Path, fake_tts: list[TTSRequest]) -> None:
    knobs = {"tts.models": ["xai/tts-1"], "cache_dir": str(tmp_path)}
    cfg = make_config("hey livekit", None, None, None, knobs)
    with pytest.raises(RuntimeError, match="every preview request failed"):
        preview_config(cfg, tmp_path / "p", n=2)


def test_generate_reports_progress(
    tmp_path: Path, fake_tts: list[TTSRequest], monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    from livekit_wakeword_bench.generate import Generator, Plan
    from livekit_wakeword_bench.text import Utterance

    module = importlib.import_module("livekit_wakeword_bench.generate")  # not the function
    monkeypatch.setattr(module, "load_pools", lambda *a: None)  # no noise downloads
    cfg = make_config("hey livekit", None, None, None, {"cache_dir": str(tmp_path)})
    g = Generator(cfg, tmp_path / "out")
    utt = Utterance(["Hey LiveKit"], 0, "isolated", "Hey LiveKit")
    plans = [Plan(f"p{i}", "positive", utt, g.train_voices[i], 1.0) for i in range(3)]
    plans.append(Plan("n0", "noise", None, None, 1.0))  # no TTS: not counted
    calls: list[tuple[str, int, int]] = []
    asyncio.run(g._synth_all(plans, progress=lambda *a: calls.append(a)))
    assert calls == [("tts", i, 3) for i in range(4)]


def test_respell() -> None:
    from livekit_wakeword_bench.phonemes import respell

    assert respell("SAN-uh") == respell("san nuh") == "S AE1 N AH0"  # one N between syllables
    assert respell("LYVE-kit") == "L AY1 V K IH0 T"  # silent e: the long vowel
    assert respell("an-THROP-ik") == "AE0 N TH R AA1 P IH0 K"  # CAPS: the stressed syllable
    assert respell("HEY") == "HH EY1" and respell("yes") == "Y EH1 S"
    assert respell("oh-KAY") == "OW0 K EY1" and respell("JAR-vis") == "JH AA1 R V IH0 S"
    assert respell("JEFF") == "JH EH1 F" and respell("BELL-uh") == "B EH1 L AH0"  # one sound
    assert respell("uh-uh-uh") == "AH1 AH0 AH0"  # vowels are never merged across syllables
    assert respell("BUUK") == "B UH1 K" and respell("dye") == "D AY1"
    assert respell("LYE-ter") == "L AY1 T ER0" and respell("quite") == "K W AY1 T"
    for bad in ("", "b-b", "sant4", "san_tuh", "santa"):  # "santa": two vowels, one syllable
        assert respell(bad) is None


def test_preview_refuses_text_generate_would(tmp_path: Path, fake_tts: list[TTSRequest]) -> None:
    kv = {"cache_dir": str(tmp_path), "positive_texts": ["hey santa", "hey santa zorbly"]}
    cfg = make_config("hey santa", None, None, None, kv)
    with pytest.raises(ValueError, match="zorbly"):  # never previewed as plain text instead
        preview_config(cfg, tmp_path / "p", n=8)
    with pytest.raises(ValueError, match="at least 1"):
        preview_config(cfg, tmp_path / "p", n=0)
