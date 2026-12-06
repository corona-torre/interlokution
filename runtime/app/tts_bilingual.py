"""Bilingual TTS: picks voice and engine per sentence (English / Mexican Spanish).

Natural voice: when the profile has a designed voice (voice.designed) and the tts service is up,
every sentence, in either language, is spoken by Qwen3-TTS with that one voice. Otherwise, or if
the service fails, Kokoro/Piper speak (the switch happens only at the start of a reply, so a voice
never changes mid-answer).

Kokoro (Apache-2.0, GPU via onnxruntime-gpu when available) and Piper (voice
es_MX-claude-high, Apache-2.0 dataset). Models are loaded once per process and
shared by every call, so a call starts without reloading them from disk.
"""

from __future__ import annotations

import re as _re

_EMOJI = _re.compile("[🀀-🫿☀-➿️‍]")

import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro
from lingua import Language as LinguaLanguage
from lingua import LanguageDetectorBuilder
from loguru import logger
from piper import PiperVoice, SynthesisConfig
from piper.download_voices import download_voice

import aiohttp

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.kokoro.tts import KOKORO_MODEL_URL, KOKORO_VOICES_URL, KokoroTTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from app.profiles import Profile, VoiceSpec

_KOKORO_LANG = {"en": "en-us", "es": "es"}
# The call rings until everything is ready: the greeting waits this long for the natural voice
# (it loads after the avatar) before falling back to Kokoro/Piper.
NATURAL_WAIT_SECS = 180

# ---- process-wide model cache ---------------------------------------------

_kokoro: Kokoro | None = None
_piper: dict[str, PiperVoice] = {}
_detector = LanguageDetectorBuilder.from_languages(LinguaLanguage.ENGLISH, LinguaLanguage.SPANISH).build()


def _download(url: str, dest: Path) -> None:
    import urllib.request

    logger.info(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def get_kokoro(kokoro_dir: Path) -> Kokoro:
    global _kokoro
    if _kokoro is None:
        kokoro_dir.mkdir(parents=True, exist_ok=True)
        model, voices = kokoro_dir / "kokoro-v1.0.onnx", kokoro_dir / "voices-v1.0.bin"
        if not model.exists():
            _download(KOKORO_MODEL_URL, model)
        if not voices.exists():
            _download(KOKORO_VOICES_URL, voices)
        _kokoro = Kokoro(str(model), str(voices))
        logger.info(f"Kokoro providers: {_kokoro.sess.get_providers()}")
    return _kokoro


def get_piper(voice_id: str, piper_dir: Path) -> PiperVoice:
    if voice_id not in _piper:
        piper_dir.mkdir(parents=True, exist_ok=True)
        model = piper_dir / f"{voice_id}.onnx"
        if not model.exists():
            logger.info(f"Downloading Piper voice {voice_id}")
            download_voice(voice_id, piper_dir)
        _piper[voice_id] = PiperVoice.load(model)
    return _piper[voice_id]


def preload(profiles: list[Profile], kokoro_dir: Path, piper_dir: Path) -> None:
    """Load and warm every voice the profiles use (first ONNX runs are slow)."""
    kokoro = get_kokoro(kokoro_dir)
    for p in profiles:
        for lang, spec in p.voices.items():
            try:
                if spec.engine == "kokoro":
                    kokoro.create("ok", voice=spec.id, lang=_KOKORO_LANG[lang])
                else:
                    list(get_piper(spec.id, piper_dir).synthesize("ok"))
            except Exception as e:
                logger.warning(f"Voice warm-up failed for {p.id}/{lang}: {e}")
    logger.info("TTS voices loaded and warmed up")


# ---- service ----------------------------------------------------------------


_QUOTED = re.compile(r'("[^"]+"|“[^”]+”|«[^»]+»)')
_CLAUSE = re.compile(r"(?<=[,;:])\s+")
_LINGUA = {LinguaLanguage.ENGLISH: "en", LinguaLanguage.SPANISH: "es"}
# Used when a profile has no voice for a language it suddenly needs (e.g. an English
# phrase inside a Spanish-only profile). Kokoro voices can speak either language.
_FALLBACK_KOKORO = {"female": "af_heart", "male": "am_michael"}


def _lang_of(text: str, min_words: int, margin: float = 0.2) -> str | None:
    """Language of a span, or None when it is too short or too ambiguous to tell."""
    if len(text.split()) < min_words or not re.search(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]", text):
        return None
    conf = {_LINGUA.get(c.language): c.value for c in _detector.compute_language_confidence_values(text)}
    en, es = conf.get("en", 0.0), conf.get("es", 0.0)
    if abs(en - es) < margin:
        return None
    return "en" if en > es else "es"


def split_languages(text: str, base: str) -> list[tuple[str, str]]:
    """Split one sentence into (lang, text) runs.

    Quoted spans ("I'd like a coffee") get their own language, even a single word.
    Unquoted text is checked clause by clause (2+ words); anything unclear keeps
    the sentence's base language.
    """
    # Sentence splitting can cut a quote in two ('Se dice "I like it.' + '" Ahora tú.'):
    # drop a lone closing quote at the start, close a lone opening quote at the end.
    if text.count('"') % 2:
        stripped = text.lstrip()
        text = stripped[1:] if stripped.startswith('"') else text + '"'
    runs: list[tuple[str, str]] = []
    for part in _QUOTED.split(text):
        if not part.strip():
            continue
        if _QUOTED.fullmatch(part):
            inner = part[1:-1].strip()
            # Ambiguous quoted word ("do", "me"): when quoting, it is usually the other language.
            other = "en" if base == "es" else "es"
            lang = _lang_of(inner, 1, margin=0.2 if len(inner.split()) >= 3 else 0.8)
            runs.append((lang or other, inner))
            continue
        for clause in _CLAUSE.split(part):
            if clause.strip():
                runs.append((_lang_of(clause, 2) or base, clause))
    merged: list[tuple[str, str]] = []
    for lang, chunk in runs:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, f"{merged[-1][1]} {chunk}".strip())
        else:
            merged.append((lang, chunk.strip()))
    # Punctuation-only runs (a lone "?") sound odd on their own: attach them to the previous run.
    out: list[tuple[str, str]] = []
    for lang, chunk in merged:
        if out and not re.search(r"\w", chunk):
            out[-1] = (out[-1][0], out[-1][1] + chunk)
        else:
            out.append((lang, chunk))
    return out


class BilingualTTSService(TTSService):
    """Speaks each sentence with the voice of its language, switching voice and
    pronunciation inside a sentence for quoted phrases in the other language."""

    Settings = KokoroTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        voices: dict[str, VoiceSpec],
        default_lang: str,
        kokoro_dir: Path,
        piper_dir: Path,
        gender: str = "female",
        designed_voice: str = "",
        tts_url: str = "",
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            # The natural voice returns a whole sentence at once (~1-2 s, more while the GPU is busy):
            # don't give up on a sentence after the default 3 s without audio.
            stop_frame_timeout_s=12.0 if designed_voice and tts_url else 3.0,
            settings=KokoroTTSSettings(model=None, voice=None, language=Language.EN, speed=1.0),
            **kwargs,
        )
        self._kokoro = get_kokoro(kokoro_dir)
        self._voices = dict(voices)
        for lang in ("es", "en"):
            if lang not in self._voices:
                self._voices[lang] = self._fallback_voice(gender)
        self._last_lang = default_lang if default_lang in voices else next(iter(voices))
        self._rate = 1.0  # changed in-call when the user asks to speak slower / faster
        self._piper = {
            spec.id: get_piper(spec.id, piper_dir) for spec in self._voices.values() if spec.engine == "piper"
        }
        for spec in self._voices.values():
            if spec.engine == "kokoro" and spec.id not in self._kokoro.voices:
                raise ValueError(f"Kokoro voice {spec.id!r} not found")
        # Natural voice (Qwen3-TTS service)
        self._designed = designed_voice if tts_url else ""
        self._tts_url = tts_url.rstrip("/")
        self._use_natural = False      # decided at the start of each reply
        self._reply_start = True       # the greeting is the first reply
        self._natural_warned = False
        self._greeting = True
        self.prefer_natural = True  # False: the user picked the fast voice for now
        self._text_open = False
        self._in_tts = 0
        self.on_waiting_for_voice = None  # set by the bot: lets the avatar load meanwhile
        self._http: aiohttp.ClientSession | None = None

    def _fallback_voice(self, gender: str) -> VoiceSpec:
        # Prefer the profile's own Kokoro voice (same timbre, other pronunciation).
        for spec in self._voices.values():
            if spec.engine == "kokoro":
                return spec
        return VoiceSpec(engine="kokoro", id=_FALLBACK_KOKORO.get(gender, "af_heart"), speed=1.0)

    # ---- natural voice ------------------------------------------------------------------------
    def _session(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        return self._http

    async def _natural_ready(self) -> bool:
        try:
            async with self._session().get(f"{self._tts_url}/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                h = await r.json()
            if h.get("ready") and self._designed in h.get("voices", []):
                return True
            if h.get("state") in ("unloaded", "error"):
                from app.natural_voice import warm_voice

                warm_voice()  # after the avatar has its GPU memory
            if not self._natural_warned:
                self._natural_warned = True
                why = "not designed yet" if h.get("ready") else h.get("state")
                logger.info(f"{self}: natural voice {self._designed!r} {why}; Kokoro/Piper meanwhile")
        except Exception as e:
            if not self._natural_warned:
                self._natural_warned = True
                logger.warning(f"{self}: natural voice service unreachable ({e!r}); Kokoro/Piper")
        return False

    async def _wait_natural(self) -> bool:
        """Greeting only: wait (the page keeps ringing) until the natural voice is ready."""
        if self.on_waiting_for_voice:
            self.on_waiting_for_voice()
        logger.info(f"{self}: greeting waits for the natural voice (up to {NATURAL_WAIT_SECS}s)")
        deadline = asyncio.get_running_loop().time() + NATURAL_WAIT_SECS
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(2)
            if await self._natural_ready():
                logger.info(f"{self}: natural voice ready")
                return True
        logger.warning(f"{self}: natural voice not ready after {NATURAL_WAIT_SECS}s; Kokoro/Piper")
        return False

    @property
    def natural_active(self) -> bool:
        return self._use_natural

    @property
    def reply_pending(self) -> bool:
        """The LLM is still writing this reply, or a sentence of it is being synthesized."""
        return self._text_open or self._in_tts > 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, LLMFullResponseStartFrame):
            self._reply_start = True
            self._text_open = True
        elif isinstance(frame, (LLMFullResponseEndFrame, InterruptionFrame)):
            self._text_open = False
        await super().process_frame(frame, direction)

    async def cleanup(self):
        await super().cleanup()
        if self._http and not self._http.closed:
            await self._http.close()

    async def _run_natural(self, text: str, lang: str, context_id: str) -> AsyncGenerator[Frame, None]:
        body = {"voice": self._designed, "text": text, "lang": lang}
        async with self._session().post(f"{self._tts_url}/speak", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"natural voice HTTP {r.status}: {(await r.text())[:120]}")
            sr = int(r.headers.get("X-Sample-Rate", "24000"))
            pcm = await r.read()
        # 40 ms frames: the avatar lip-syncs and the transport paces them like any other TTS.
        step = sr // 25 * 2
        for i in range(0, len(pcm), step):
            yield TTSAudioRawFrame(audio=pcm[i:i + step], sample_rate=sr, num_channels=1, context_id=context_id)

    @staticmethod
    def _short_runs(runs: list[tuple[str, str]], max_words: int = 14) -> list[tuple[str, str]]:
        """Natural voice: long sentences are said in clauses. Its GPU memory grows with the length of
        the audio, and on a full 12 GB card a long sentence pushed the LLM into shared memory."""
        out = []
        for lang, chunk in runs:
            while len(chunk.split()) > max_words:
                cuts = [m.end() for m in re.finditer(r"[,;:]\s+|\s+(?=(y|o|pero|que|porque|and|but|or|so)\s)", chunk)
                        if 4 <= len(chunk[: m.end()].split()) <= max_words and len(chunk[m.end():].split()) >= 3]
                if not cuts:
                    break
                cut = cuts[-1]
                out.append((lang, chunk[:cut].strip()))
                chunk = chunk[cut:].strip()
            out.append((lang, chunk))
        return out

    def can_generate_metrics(self) -> bool:
        return True

    @property
    def rate(self) -> float:
        return self._rate

    def change_rate(self, step: int) -> float:
        """step -1 slower, +1 faster; returns the new factor."""
        self._rate = round(min(1.3, max(0.6, self._rate + 0.1 * step)), 2)
        logger.info(f"{self}: speaking rate x{self._rate}")
        return self._rate

    def _base_lang(self, text: str) -> str:
        unquoted = _QUOTED.sub(" ", text)
        lang = _lang_of(unquoted, 3) or self._last_lang
        self._last_lang = lang
        return lang

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        # Emojis and pictographs are not spoken (the model sometimes adds a smiley).
        text = _EMOJI.sub("", text).strip()
        if not text:
            return
        base = self._base_lang(text)
        runs = split_languages(text, base)
        first = self._reply_start
        if first:
            self._reply_start = False
            self._use_natural = False
            if self._designed and self.prefer_natural:
                self._use_natural = await self._natural_ready()
                if not self._use_natural and self._greeting:
                    self._use_natural = await self._wait_natural()
            self._greeting = False
        self._in_tts += 1
        try:
            await self.start_tts_usage_metrics(text)
            if self._use_natural:
                try:
                    for lang, chunk in self._short_runs(runs):
                        async for frame in self._run_natural(chunk, lang, context_id):
                            await self.stop_ttfb_metrics()
                            yield frame
                    return
                except Exception as e:
                    logger.warning(f"{self}: natural voice failed ({e}); Kokoro/Piper until the next reply")
                    self._use_natural = False  # this sentence falls through to Kokoro/Piper below
            for lang, chunk in runs:
                spec = self._voices[lang]
                # Phrases in the other language are usually examples to learn: say them a bit slower.
                example = 0.9 if lang != base else 1.0
                spec = VoiceSpec(engine=spec.engine, id=spec.id, speed=spec.speed * self._rate * example)
                if spec.engine == "piper":
                    gen = self._run_piper(chunk, spec, context_id)
                else:
                    gen = self._run_kokoro(chunk, lang, spec, context_id)
                async for frame in gen:
                    await self.stop_ttfb_metrics()
                    yield frame
        except Exception as e:
            logger.exception(f"{self} TTS error")
            yield ErrorFrame(error=f"TTS error: {e}")
        finally:
            self._in_tts -= 1
            await self.stop_ttfb_metrics()

    async def _run_kokoro(
        self, text: str, lang: str, spec: VoiceSpec, context_id: str
    ) -> AsyncGenerator[Frame, None]:
        stream = self._kokoro.create_stream(text, voice=spec.id, lang=_KOKORO_LANG[lang], speed=spec.speed)
        async for samples, sample_rate in stream:
            yield TTSAudioRawFrame(
                audio=(samples * 32767).astype(np.int16).tobytes(),
                sample_rate=sample_rate,
                num_channels=1,
                context_id=context_id,
            )

    async def _run_piper(self, text: str, spec: VoiceSpec, context_id: str) -> AsyncGenerator[Frame, None]:
        voice = self._piper[spec.id]
        cfg = SynthesisConfig(length_scale=1.0 / max(spec.speed, 0.1))

        def _next(it):
            try:
                return next(it)
            except StopIteration:
                return None

        async def chunks(iterator) -> AsyncIterator[bytes]:
            while True:
                item = await asyncio.to_thread(_next, iterator)
                if item is None:
                    return
                yield item.audio_int16_bytes

        async for frame in self._stream_audio_frames_from_iterator(
            chunks(voice.synthesize(text, syn_config=cfg)),
            in_sample_rate=voice.config.sample_rate,
            context_id=context_id,
        ):
            yield frame
