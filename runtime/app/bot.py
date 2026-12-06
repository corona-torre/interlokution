"""One voice call: WebRTC in -> VAD/Smart Turn -> Whisper -> LLM -> bilingual TTS -> WebRTC out."""

from __future__ import annotations

import asyncio
import time

from faster_whisper import WhisperModel
from loguru import logger

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, VADUserStartedSpeakingFrame
from pipecat.turns.user_start.min_words_user_turn_start_strategy import MinWordsUserTurnStartStrategy
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy


class _ListeningVADStart(VADUserTurnStartStrategy):
    """Voice starts the user's turn at once only while the avatar is NOT speaking. While she speaks,
    the turn (and the interruption) needs 3+ transcribed words (MinWords below), so "mm-hmm", "ajá"
    or "sí" while listening to her no longer cut her off mid-sentence."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._bot_speaking = False

    async def handle_user_turn_started(self):
        self._bot_speaking = False

    async def process_frame(self, frame):
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif isinstance(frame, VADUserStartedSpeakingFrame) and not self._bot_speaking:
            await self.report_user_turn_started()
from pipecat.frames.frames import LLMMessagesAppendFrame, LLMTextFrame, TTSSpeakFrame
from pipecat.processors.frameworks.rtvi import RTVIObserver, RTVIProcessor
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.utils.text.markdown_text_filter import MarkdownTextFilter
from pipecat.workers.runner import WorkerRunner

from app import config
from app import memory
from app.clock import greeting_cue, now_block
from app.natural_voice import release_voice, warm_voice
from app import websearch
from app.guard import ConversationGuard, HangupWatcher, RepeatFilter, guard_note, hangup_request, speed_request
from app.avatar import AvatarBridge
from app.perception import PERCEPTION_HEADER, PerceptionState
from app.profiles import IDLE_SECS, TURN_PACES, Profile, compose_system_prompt
from app.tts_bilingual import BilingualTTSService

_STT_LANG = {"auto": None, "es": Language.ES, "en": Language.EN}
# Seconds to wait for the page to "answer" (ringing ends once the avatar video flows).
GREET_FALLBACK_SECS = 260  # > avatar CONNECT_WAIT_SECS: a call may ring while the avatar loads

_WHISPER_CACHE: dict[tuple[str, str, str], WhisperModel] = {}
# On demand: Whisper loads when a call starts and is released this long after the last call ends,
# so the GPU memory is free for other work between calls.
WHISPER_IDLE_UNLOAD_SECS = 600
_calls = {"active": 0, "last_end": 0.0, "unloader": None}



class _SpokenTextObserver(RTVIObserver):
    """The page's chat shows the bot text from the repeat filter only. Without this it got every
    sentence twice (the LLM's raw tokens and the filter's sentence) plus sentences that were dropped
    as repeats and never spoken."""

    def __init__(self, *args, text_source=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._text_source = text_source

    async def on_push_frame(self, data):
        if isinstance(data.frame, LLMTextFrame) and data.source is not self._text_source:
            return
        await super().on_push_frame(data)


class _SpokenTextRTVI(RTVIProcessor):
    def __init__(self, text_source, **kwargs):
        super().__init__(**kwargs)
        self._text_source = text_source

    def create_rtvi_observer(self, *, params=None, **kwargs):
        return _SpokenTextObserver(self, params=params, text_source=self._text_source, **kwargs)

async def _whisper_unloader() -> None:
    import gc

    while True:
        await asyncio.sleep(30)
        if _calls["active"] == 0 and _WHISPER_CACHE and time.time() - _calls["last_end"] > WHISPER_IDLE_UNLOAD_SECS:
            _WHISPER_CACHE.clear()
            gc.collect()
            logger.info("No calls for 10 min: Whisper unloaded (GPU memory freed)")


def get_whisper_model() -> WhisperModel:
    """Load Whisper once and share it between calls (saves VRAM and seconds)."""
    key = (config.WHISPER_MODEL, config.WHISPER_DEVICE, config.WHISPER_COMPUTE)
    if key not in _WHISPER_CACHE:
        logger.info(f"Loading Whisper {key}")
        _WHISPER_CACHE[key] = WhisperModel(
            config.WHISPER_MODEL, device=config.WHISPER_DEVICE, compute_type=config.WHISPER_COMPUTE
        )
    return _WHISPER_CACHE[key]


class SharedWhisperSTTService(WhisperSTTService):
    def _load(self):
        self._model = get_whisper_model()
        unsupported = self._unsupported_language()
        if unsupported:
            raise ValueError(unsupported)


def _turn_strategies(profile: Profile) -> UserTurnStrategies:
    """End of the user's turn = Smart Turn says the sentence is complete AND at
    least `min_silence` seconds of silence. Smart Turn's `max_silence` forces the
    end if the model keeps saying "incomplete" (a long thinking pause)."""
    pace = TURN_PACES[profile.turn_pace]
    logger.info(f"Turn pace {profile.turn_pace}: {pace}")
    return UserTurnStrategies(
        start=[_ListeningVADStart(), MinWordsUserTurnStartStrategy(min_words=3, use_interim=False)],
        stop=[
            TurnAnalyzerUserTurnStopStrategy(
                turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=pace["max_silence"]))
            ),
            SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=pace["min_silence"]),
        ]
    )


async def run_bot(connection: SmallWebRTCConnection, profile: Profile, fresh: bool = False,
                  natural_voice: bool = True) -> None:
    logger.info(f"Starting call with profile {profile.id} ({'fresh start' if fresh else 'with memory'})")
    started_at = time.time()
    _calls["active"] += 1
    if _calls["unloader"] is None:
        _calls["unloader"] = asyncio.get_running_loop().create_task(_whisper_unloader())
    try:
        # Load Whisper off the event loop (first call after an unload: a few seconds, while ringing).
        await asyncio.to_thread(get_whisper_model)
        await _run_call(connection, profile, fresh, started_at, natural_voice)
    finally:
        _calls["active"] -= 1
        _calls["last_end"] = time.time()


async def _run_call(connection: SmallWebRTCConnection, profile: Profile, fresh: bool, started_at: float, natural_voice: bool = True) -> None:

    face = f"{config.DATA_DIR}/faces/{profile.face}" if profile.face else None
    with_video = bool(face and config.AVATAR_URL)
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            # Live avatar video (FlashHead Lite, 512x512 at 25 fps), see app/avatar.py.
            video_out_enabled=with_video,
            video_out_is_live=with_video,
            video_out_width=512,
            video_out_height=512,
            video_out_framerate=25,
        ),
    )

    stt = SharedWhisperSTTService(
        device=config.WHISPER_DEVICE,
        compute_type=config.WHISPER_COMPUTE,
        settings=WhisperSTTService.Settings(
            model=config.WHISPER_MODEL,
            language=_STT_LANG[profile.stt_language],
        ),
    )

    llm = OLLamaLLMService(
        base_url=config.LLM_BASE_URL,
        # Mild penalties: a 4B model otherwise copies its own previous question pattern.
        settings=OLLamaLLMService.Settings(
            model=config.LLM_MODEL, temperature=0.7, frequency_penalty=0.3, presence_penalty=0.3
        ),
    )

    tts = BilingualTTSService(
        voices=profile.voices,
        default_lang="es" if profile.default_lang == "es-MX" else "en",
        kokoro_dir=config.KOKORO_DIR,
        piper_dir=config.PIPER_DIR,
        gender=str(profile.identity.get("gender", "female")),
        designed_voice=profile.designed_voice,
        tts_url=config.TTS_URL,
        text_filters=[MarkdownTextFilter()],
    )

    base_prompt = compose_system_prompt(profile, memory="" if fresh else memory.recall_block(profile.id))
    # Web search (only for what the avatar does not know; transparent to the user, see websearch.py).
    if websearch.SEARCH_URL:
        base_prompt += websearch.PROMPT_BLOCK
        context = LLMContext([{"role": "system", "content": base_prompt}], tools=websearch.TOOLS)
        fillers = websearch.FillerPicker()

        def _last_user_text() -> str:
            # The user's own words (skips bracketed system cues such as research notes or silences).
            for m in reversed(context.get_messages()):
                c = m.get("content")
                if m.get("role") == "user" and isinstance(c, str) and not c.startswith("["):
                    return c
            return ""

        async def research_and_answer(question: str) -> None:
            from app.clock import _now

            n = _now()
            today = n.strftime("%d/%m/%Y")
            try:
                query = await asyncio.to_thread(websearch._write_query_sync, question, today)
            except Exception:
                query = question[:120]
            english = websearch._EN_HINT.search(query) and not any(c in query for c in "áéíóúñ")
            t0 = time.time()
            notes = await websearch.search(query, "en-US" if english else "es-MX")
            logger.info(f"Research «{query}»: {len(notes)} chars in {time.time() - t0:.1f}s")
            await worker.queue_frames([LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": "[" + websearch.result_for_llm(query, notes)
                           + " Responde a la última pregunta del usuario.]"}],
                run_llm=True,
            )])

        research_gate = websearch.ResearchGate(
            _last_user_text, fillers, "en" if profile.default_lang == "en" else "es", research_and_answer
        )

        async def investigar(params):
            query = str(params.arguments.get("consulta", "")).strip()[:120]
            english = websearch._EN_HINT.search(query) and not any(c in query for c in "áéíóúñ")
            lang = "en-US" if english else "es-MX"
            t0 = time.time()
            notes = await websearch.search(query, lang) if query else ""
            logger.info(f"Research «{query}» ({lang}): {len(notes)} chars in {time.time() - t0:.1f}s")
            await params.result_callback(websearch.result_for_llm(query, notes))

        llm.register_function(websearch.TOOL_NAME, investigar, cancel_on_interruption=True, timeout_secs=20)

        @llm.event_handler("on_function_calls_started")
        async def on_research_started(service, _calls):
            # A natural, varied "thinking" line covers the search time.
            line = fillers.pick(_last_user_text(), "en" if profile.default_lang == "en" else "es")
            await service.push_frame(TTSSpeakFrame(text=line))
    else:
        context = LLMContext([{"role": "system", "content": base_prompt}])
        research_gate = None
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=_turn_strategies(profile),
            user_turn_stop_timeout=TURN_PACES[profile.turn_pace]["max_silence"] + 2,
            user_idle_timeout=IDLE_SECS[profile.turn_pace],
        ),
    )

    perception = PerceptionState()

    speed_state = {"seen": 0, "note": ""}

    _NOTE_TAG = "[NOTA PARA ESTA RESPUESTA] "

    async def on_repeat(question: str) -> None:
        await worker.queue_frames([LLMMessagesAppendFrame(
            messages=[{"role": "system", "content": _NOTE_TAG + (
                f"Ibas a repetir «{question}», pero ya lo preguntaste y el usuario ya respondió. Menciona en una "
                "frase algo concreto de lo que te contó y haz la siguiente pregunta de la entrevista o actividad, "
                "una que todavía no hayas hecho.")}],
            run_llm=True,
        )])

    repeat_filter = RepeatFilter(lambda: context.get_messages(), on_repeat,
                                 own_name=str(profile.identity.get("name") or ""))

    async def end_by_request() -> None:
        logger.info("Goodbye said: hanging up")
        await worker.rtvi.send_server_message({"type": "hangup"})

    hang_watch = HangupWatcher(end_by_request)

    def _refresh_system(ctx: LLMContext) -> None:
        """System prompt = profile + camera cues + loop/clarification guard note."""
        messages = ctx.get_messages()
        if not messages or messages[0].get("role") != "system":
            return
        hint = perception.hint() if profile.perception else ""
        note = guard_note(messages)
        # "Más despacio" / "slower": adjust the voice once per new user message.
        user_msgs = [m for m in messages if m.get("role") == "user"]
        if user_msgs and len(user_msgs) != speed_state["seen"]:
            speed_state["seen"] = len(user_msgs)
            last_text = str(user_msgs[-1].get("content") or "")
            step = speed_request(last_text)
            speed_state["note"] = ""
            # M2 live salience: "recuerda que…" / "olvida eso" take effect right away.
            if not last_text.startswith("["):
                speed_state["note"] += memory.live_command(profile.id, last_text, started_at)
                if hangup_request(last_text):
                    hang_watch.pending = hang_watch.ending = True
                    logger.info("User asked to end the call")
                    speed_state["note"] += (
                        "\n- El usuario se despide o pidió terminar la llamada (si propuso seguir otro día, acéptalo). "
                        "Despídete en UNA o DOS frases cortas y cálidas, sin preguntas, sin retomar el tema y sin "
                        "llamarlo por tu propio nombre. Si hay [PRESENCIA EN ESTA LLAMADA], una de esas frases puede "
                        "ser una observación breve sobre su presencia. La llamada se cortará al terminar."
                    )
            if step:
                rate = tts.change_rate(step)
                speed_state["note"] += (
                    "\n- El usuario pidió hablar "
                    + ("más despacio" if step < 0 else "más rápido")
                    + f": la velocidad de tu voz ya se ajustó (x{rate}). Confírmalo en una frase"
                    + (" y usa frases más cortas y sencillas." if step < 0 else ".")
                )
        if speed_state["note"]:
            note = (note or "\n\n## Nota para tu próxima respuesta (prioridad alta)") + speed_state["note"]
        if note:
            logger.info(f"Guard note: {note.splitlines()[-1][:120]}")
        said = str(user_msgs[-1].get("content") or "") if user_msgs else ""
        facts = "" if fresh else memory.facts_block(profile.id, said)
        presence = perception.summary() if profile.perception else ""
        presence_block = (
            "\n\n[PRESENCIA EN ESTA LLAMADA (cámara, medido en su equipo)] " + presence + "\nÚsalo solo en el cierre "
            "de la sesión o si el usuario pide retroalimentación: da UNA observación concreta y útil para su objetivo "
            "(contacto visual, expresividad, atención), con tacto y sin porcentajes exactos. No lo menciones en "
            "cada turno." if presence else "")
        content = base_prompt + facts + (PERCEPTION_HEADER + hint if hint else "") + presence_block + now_block()
        messages[0] = {"role": "system", "content": content}
        # The greeting cue stays in the context; once she greeted, make it inert so the small model
        # does not greet again on the next turn (seen: "¡Buenas tardes! Soy Ernesto..." twice).
        for i, m in enumerate(messages[1:], 1):
            c = str(m.get("content") or "")
            if m.get("role") == "user" and c.startswith("[La videollamada acaba de comenzar") and any(
                    x.get("role") == "assistant" for x in messages[i + 1:]):
                messages[i] = {"role": "user", "content": "[La videollamada comenzó y ya saludaste: no vuelvas a "
                               "saludar ni a presentarte; responde a lo que el usuario dice.]"}
        # The steering note goes LAST, right after the user's words: a 4B model ignores it at the top of a
        # long system prompt. Old notes are removed so they never pile up in the history.
        messages = [m for i, m in enumerate(messages)
                    if not (i > 0 and m.get("role") == "system" and str(m.get("content", "")).startswith(_NOTE_TAG))]
        if note:
            messages.append({"role": "system", "content": _NOTE_TAG + note.strip()})
        ctx.set_messages(messages)


    async def speech_ready() -> None:
        # The greeting is generated and waiting: the page may stop ringing and "answer".
        logger.info("Speech ready: telling the page to answer")
        await worker.rtvi.send_server_message({"type": "speech_ready"})

    async def notice(text: str) -> None:
        await worker.rtvi.send_server_message({"type": "notice", "text": text})

    avatar = AvatarBridge(
        config.AVATAR_URL if with_video else "", face, on_speech_ready=speech_ready, on_notice=notice
    )
    tts.on_waiting_for_voice = avatar.greeting_written
    tts.prefer_natural = natural_voice  # the page's voice button (natural / fast Kokoro-Piper)
    if not natural_voice:
        release_voice()  # fast voice: keep the GPU margin for the avatar and the LLM
    avatar.tts_state = tts  # natural voice: whole reply synthesized before the avatar animates it

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            aggregators.user(),
            ConversationGuard(_refresh_system),
            llm,
            *([research_gate] if research_gate else []),
            repeat_filter,
            tts,
            avatar,
            hang_watch,
            transport.output(),
            aggregators.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        rtvi_processor=_SpokenTextRTVI(repeat_filter),
    )

    # While the page "rings", the greeting is generated (text, voice, avatar video) but held in
    # the avatar bridge. When it is ready the page is told ("speech_ready"), it "answers" and
    # sends "call_answered", and the avatar starts talking at that exact moment.
    async def answer_fallback() -> None:
        await asyncio.sleep(GREET_FALLBACK_SECS)
        if not avatar._gate_open:
            logger.info("No call_answered from the page: releasing the greeting anyway")
            await avatar.open_gate()

    @worker.rtvi.event_handler("on_client_message")
    async def on_client_message(_rtvi, message):
        if message.type == "perception" and isinstance(message.data, dict):
            perception.update(message.data)
        elif message.type == "call_answered":
            await avatar.open_gate()
        elif message.type == "voice_mode" and isinstance(message.data, dict):
            tts.prefer_natural = bool(message.data.get("natural"))
            (warm_voice if tts.prefer_natural else release_voice)()
            logger.info(f"Voice switched by the user: {'natural' if tts.prefer_natural else 'fast (Kokoro/Piper)'}"
                        " from the next reply")

    # Silence rescue: when the user stays quiet on their turn, the avatar applies its
    # silence tactic (encourage, offer the start of the sentence, rephrase). Twice at most.
    idle = {"count": 0}

    @aggregators.user().event_handler("on_user_turn_started")
    async def on_user_turn_started(_aggregator, *_args):
        idle["count"] = 0

    @aggregators.user().event_handler("on_user_turn_idle")
    async def on_user_turn_idle(_aggregator, *_args):
        if idle["count"] >= 2 or hang_watch.ending:  # never chase a user who already said goodbye
            return
        idle["count"] += 1
        secs = IDLE_SECS[profile.turn_pace] * idle["count"]
        logger.info(f"User silent ~{secs}s, rescue {idle['count']}")
        await worker.queue_frames(
            [
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": f"[Silencio: el usuario lleva unos {secs} segundos sin hablar. "
                            "Aplica tu táctica para silencios o bloqueos en una o dos frases breves; "
                            "si no tienes una, anímalo con amabilidad o reformula lo último.]",
                        }
                    ],
                    run_llm=True,
                )
            ]
        )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        await worker.queue_frames(
            [LLMMessagesAppendFrame(messages=[{"role": "user", "content": greeting_cue()}], run_llm=True)]
        )
        asyncio.get_running_loop().create_task(answer_fallback())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info(f"Call with profile {profile.id} ended")
        # Snapshot the conversation, then consolidate it in the background ("sleep").
        episode_id = memory.save_episode(profile.id, context.get_messages(), started_at, fresh,
                                         perception.summary() if profile.perception else "")
        await worker.cancel()
        if episode_id:
            asyncio.get_running_loop().create_task(memory.consolidate(episode_id, profile.role))

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()
