"""Bridge between the call pipeline and the live avatar service (FlashHead, see avatar/server.py).

Sits between the TTS and the transport output. Speech audio from the TTS is not played directly:
it is sent to the avatar service, which returns 0.96 s chunks of 24 frames together with the exact
audio they were generated from. A 25 fps player releases each frame together with its 40 ms of
audio, so lips and voice stay in sync. Idle chunks (no speech) keep the face blinking and breathing.

If the avatar service is unavailable, audio passes straight through: the call stays voice-only.
"""

from __future__ import annotations

import asyncio
import io
import json
import struct
import time
from collections import deque

import websockets
from loguru import logger
from PIL import Image
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    OutputImageRawFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

SR = 16000
# After a PC/Docker start the avatar service needs ~1 min to load. A call placed meanwhile keeps
# "ringing" (the page waits for speech_ready) while this bridge retries; only after this long
# does it give up and fall back to a voice-only call.
CONNECT_WAIT_SECS = 240
FPS = 25
SIZE = 512


class AvatarBridge(FrameProcessor):
    def __init__(self, url: str, image: str | None, on_speech_ready=None, on_notice=None, **kwargs):
        super().__init__(**kwargs)
        # Gate: while the page is still "ringing", speech is prepared but held back. The first
        # time speech is ready, on_speech_ready() is awaited (the bot tells the page it can
        # answer); open_gate() (the page answered) releases it, so she talks the instant she
        # picks up.
        self._gate_open = False
        self._held: list[Frame] = []  # voice-only mode: TTS audio held while the gate is closed
        self._on_speech_ready = on_speech_ready
        self._on_notice = on_notice  # short message for the page (e.g. not enough GPU memory)
        self._speech_ready_sent = False
        self._url = url
        self._image = image
        self._ws = None
        self._rx_task = None
        self._resampler = create_stream_resampler()
        self._epoch = 0
        self._voice: deque = deque()
        self._idle: deque = deque()
        self._player = None
        self._chunks = 0
        self.active = False
        # While the avatar is still loading, the greeting's TTS audio waits here.
        self._connecting = bool(url and image)
        self._pre: list[TTSAudioRawFrame] = []
        self._connect_task = None
        self._greeting_audio = asyncio.Event()
        # Lip-synced speech switches on at a reply boundary if the video joins mid-call (never
        # mid-sentence), e.g. after a lost link is re-established.
        self._route = True
        self._bot_speaking = False
        # Natural voice: its model shares the GPU with the avatar. Synthesizing the next sentence
        # while the avatar animates the current one made both slower than real time (chunks of
        # 1.0-1.8 s for 0.96 s of video: stutter, then bursts). So a reply's audio is collected
        # while the TTS works alone, then the avatar animates it with the GPU to itself.
        self.tts_state = None  # the TTS service (natural_active, reply_pending)
        self._reply_buf: list[TTSAudioRawFrame] = []
        self._reply_t0 = 0.0
        self._reply_last = 0.0
        self._reply_task = None

    async def open_gate(self) -> None:
        if self._gate_open:
            return
        self._gate_open = True
        held, self._held = self._held, []
        for f in held:
            await self.push_frame(f)

    def greeting_written(self) -> None:
        """The greeting text exists (its audio may still wait for the natural voice): the avatar
        can start loading now instead of waiting for that audio."""
        self._greeting_audio.set()

    async def _speech_ready(self) -> None:
        if not self._speech_ready_sent and self._on_speech_ready:
            self._speech_ready_sent = True
            await self._on_speech_ready()

    # ---- connection -------------------------------------------------------------------------
    async def _connect_loop(self) -> None:
        if not (self._url and self._image):
            logger.info("Avatar: no face for this profile, voice-only call")
            return
        # Cold start: loading the LLM and the avatar at the same time slows both down a lot
        # (measured: 112 s vs ~80 s in sequence). If the avatar is not loaded, let the greeting
        # be written first (LLM alone, ~10 s), then load the avatar.
        if not await asyncio.to_thread(self._avatar_ready):
            try:
                await asyncio.wait_for(self._greeting_audio.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass
        deadline = time.monotonic() + CONNECT_WAIT_SECS
        tries = 0
        while True:
            tries += 1
            err = await self._connect()
            if err is None:
                break
            if "no_vram" in err:
                msg = err.split("no_vram:", 1)[-1].split(";")[0].strip()
                logger.warning(f"Avatar: not enough GPU memory ({msg}); voice-only call")
                if self._on_notice:
                    await self._on_notice(f"Video del avatar no disponible: {msg}. Cierra otras aplicaciones que usen la tarjeta y vuelve a llamar.")
                break
            if time.monotonic() > deadline:
                logger.warning(f"Avatar unavailable after {CONNECT_WAIT_SECS}s ({err}); voice-only call")
                break
            if tries == 1:
                logger.info(f"Avatar not ready yet ({err}); the call keeps ringing while it loads")
            await asyncio.sleep(2)
        self._connecting = False
        pre, self._pre = self._pre, []
        for f in pre:  # greeting generated while the avatar was loading
            await self._handle_tts(f)

    def _avatar_ready(self) -> bool:
        import urllib.request

        url = self._url.replace("ws://", "http://").rsplit("/ws", 1)[0] + "/health"
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                return bool(json.loads(r.read()).get("ready"))
        except Exception:
            return False

    async def _connect(self) -> str | None:
        """One attempt. Returns None when streaming, otherwise the reason it failed."""
        try:
            self._ws = await websockets.connect(self._url, max_size=32 * 2**20, open_timeout=5)
            await self._ws.send(json.dumps({"type": "start", "image": self._image, "epoch": self._epoch}))
            msg = json.loads(await asyncio.wait_for(self._ws.recv(), timeout=30))
            if msg.get("type") != "ready":
                raise RuntimeError(f"unexpected reply {msg}")
            self.active = True
            # An interruption may have arrived while connecting: resync the epoch.
            await self._ws.send(json.dumps({"type": "flush", "epoch": self._epoch}))
            self._rx_task = self.create_task(self._receive())
            logger.info(f"Avatar: streaming {self._image}")
            return None
        except Exception as e:
            if self._ws:
                try:
                    await self._ws.close()
                except Exception:
                    pass
            self._ws, self.active = None, False
            return str(e)[:120]

    async def _close(self) -> None:
        self.active = False
        if self._connect_task:
            await self.cancel_task(self._connect_task)
            self._connect_task = None
        if self._rx_task:
            await self.cancel_task(self._rx_task)
            self._rx_task = None
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    # ---- pipeline ---------------------------------------------------------------------------
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            self._connect_task = self.create_task(self._connect_loop())
            return
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        if isinstance(frame, (EndFrame, CancelFrame)):
            await self._close()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InterruptionFrame):
            self._held.clear()
            self._pre.clear()
            self._reply_buf.clear()
            self._epoch += 1
            self._voice.clear()  # stop talking now; idle frames keep the face alive
            if self.active:
                try:
                    await self._ws.send(json.dumps({"type": "flush", "epoch": self._epoch}))
                except Exception:
                    pass
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, LLMFullResponseStartFrame) and self.active:
            # The LLM starts writing: pause idle generation so it gets the whole GPU.
            try:
                await self._ws.send(json.dumps({"type": "hold", "secs": 20}))
            except Exception:
                pass
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, TTSAudioRawFrame):
            self._greeting_audio.set()
            if self._connecting:
                self._pre.append(frame)  # avatar still loading: keep it for when it is up
            else:
                await self._handle_tts(frame)
            return

        await self.push_frame(frame, direction)

    async def _handle_tts(self, frame: TTSAudioRawFrame) -> None:
        if self.active and not self._route and not self._bot_speaking:
            self._route = True
            logger.info("Avatar: video ready, lip-synced speech from this reply on")
        if self.active and self._route and self.tts_state is not None and self.tts_state.natural_active:
            now = time.monotonic()
            if not self._reply_buf:
                self._reply_t0 = now
            self._reply_buf.append(frame)
            self._reply_last = now
            if self._reply_task is None or self._reply_task.done():
                self._reply_task = self.create_task(self._release_reply())
            return
        await self._send_tts(frame)

    async def _release_reply(self) -> None:
        """Send the collected reply audio to the avatar once the TTS has finished the reply (or it is
        getting long), so the avatar and the TTS never run on the GPU at the same time."""
        while self._reply_buf:
            await asyncio.sleep(0.1)
            now = time.monotonic()
            secs = sum(len(f.audio) / 2 / f.sample_rate / f.num_channels for f in self._reply_buf)
            done = now - self._reply_last > 0.4 and not self.tts_state.reply_pending
            if done or secs > 25 or now - self._reply_t0 > 20:
                frames, self._reply_buf = self._reply_buf, []
                logger.debug(f"Avatar: reply audio {secs:.1f}s ready after {now - self._reply_t0:.1f}s -> avatar")
                for fr in frames:
                    await self._send_tts(fr)

    async def _send_tts(self, frame: TTSAudioRawFrame) -> None:
        if self.active and self._route:
            self._sent_bytes = getattr(self, "_sent_bytes", 0) + len(frame.audio)
            if self._sent_bytes == len(frame.audio):
                logger.debug(f"Avatar: first TTS audio -> avatar ({frame.sample_rate} Hz)")
            pcm = frame.audio
            if frame.num_channels == 2:  # downmix (TTS here is mono, but be safe)
                import numpy as np

                a = np.frombuffer(pcm, np.int16).reshape(-1, 2).mean(1).astype(np.int16)
                pcm = a.tobytes()
            pcm = await self._resampler.resample(pcm, frame.sample_rate, SR)
            try:
                await self._ws.send(pcm)
            except Exception as e:
                logger.warning(f"Avatar link lost ({e}); voice-only from now on")
                self.active = False
                await self.push_frame(frame)
            return
        if not self._gate_open:
            self._held.append(frame)  # voice-only call, page still ringing
            await self._speech_ready()
            return
        await self.push_frame(frame)

    # ---- avatar -> transport ----------------------------------------------------------------
    # The service sends 24-frame chunks (0.96 s). A player task releases them at exactly 25 fps:
    # every 40 ms one image goes to the live video queue and, while speaking, its 40 ms of audio
    # goes out at the same moment (audio sent AHEAD frames early so the audio queue never runs dry).
    AHEAD = 2

    async def _receive(self) -> None:
        self._voice: deque = deque()  # (audio 40 ms, image) of speech, in order
        self._idle: deque = deque()  # idle images (no speech)
        self._player = self.create_task(self._play())
        try:
            async for msg in self._ws:
                if isinstance(msg, str):
                    continue
                (hlen,) = struct.unpack("<I", msg[:4])
                h = json.loads(msg[4 : 4 + hlen])
                off = 4 + hlen
                audio = msg[off : off + h["audio_len"]]
                off += h["audio_len"]
                if h["voice"] and h["epoch"] != self._epoch:
                    logger.debug(f"Avatar: dropped interrupted chunk (epoch {h['epoch']} != {self._epoch})")
                    continue  # speech the user already interrupted
                images = []
                for n in h["frame_lens"]:
                    images.append(await asyncio.to_thread(_decode, msg[off : off + n]))
                    off += n
                if h["voice"]:
                    per = len(audio) // len(images)
                    per -= per % 2
                    self._voice.extend((audio[i * per : (i + 1) * per], img) for i, img in enumerate(images))
                    self._idle.clear()  # speech replaces any idle frames not shown yet
                    self._chunks += 1
                    if self._chunks == 1:
                        await self._speech_ready()
                    if self._chunks % 10 == 1:
                        logger.debug(f"Avatar: voice chunk {self._chunks}, gen {h['gen_ms']} ms, queued {len(self._voice)}")
                else:
                    self._idle.extend(images)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Avatar stream ended: {e}")
            self.active = False
        finally:
            await self.cancel_task(self._player)

    async def _play(self) -> None:
        period = 1 / FPS
        nxt = time.monotonic()
        sent_audio = 0  # voice items whose audio is already out
        last = None
        recent: deque = deque(maxlen=FPS)  # last second of idle, looped back and forth when starved
        loop_i, loop_dir = 0, -1
        while True:
            nxt += period
            if self._voice and self._gate_open:
                # Keep the audio AHEAD frames in front of the image being shown.
                while sent_audio < min(len(self._voice), self.AHEAD + 1):
                    a, _ = self._voice[sent_audio]
                    await self.push_frame(TTSAudioRawFrame(audio=a, sample_rate=SR, num_channels=1))
                    sent_audio += 1
                _, img = self._voice.popleft()
                sent_audio -= 1
                recent.clear()  # after speech, never loop back to the pose from before it
            elif self._idle:
                img = self._idle.popleft()
                recent.append(img)
                loop_i, loop_dir, sent_audio = len(recent) - 1, -1, 0
            elif len(recent) > 1:
                # Starved (idle paused while the LLM thinks): ping-pong over the last idle
                # second, so the face keeps its subtle motion instead of freezing.
                if not 0 <= loop_i + loop_dir < len(recent):
                    loop_dir = -loop_dir
                loop_i += loop_dir
                img, sent_audio = recent[loop_i], 0
            else:
                img, sent_audio = last, 0
            if img is not None:
                await self.push_frame(img)
                last = img
            delay = nxt - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.2:
                nxt = time.monotonic()  # fell behind: re-anchor the clock


def _decode(jpeg: bytes) -> OutputImageRawFrame:
    rgb = Image.open(io.BytesIO(jpeg)).convert("RGB")
    return OutputImageRawFrame(image=rgb.tobytes(), size=rgb.size, format="RGB")
