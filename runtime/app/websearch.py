"""Web search for the avatars: only for facts they do not know, transparent to the user.

The LLM gets one tool, `investigar`. While it runs, the avatar says a short, varied "thinking"
line (never the same twice in a call); the results come back as plain notes that the LLM turns
into a natural answer in its own voice, with no mention of searching, sources or links.
Search runs on a local SearXNG (free); the query itself does go out to public search engines,
so the prompt forbids putting personal data in it.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import urllib.parse
import urllib.request

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema

SEARCH_URL = os.environ.get("SEARCH_URL", "")
TOOL_NAME = "investigar"

TOOLS = ToolsSchema(
    standard_tools=[
        FunctionSchema(
            name=TOOL_NAME,
            description=(
                "Consulta información real y actual en internet. Úsala SOLO si no sabes la respuesta con "
                "seguridad o si es un dato que cambia con el tiempo (noticias, resultados, precios, clima, "
                "estrenos, fechas recientes, cifras o datos muy específicos). No la uses para opiniones, "
                "charla, tu propio rol ni datos personales del usuario."
            ),
            properties={
                "consulta": {
                    "type": "string",
                    "description": "Búsqueda breve (3-8 palabras), sin nombres ni datos personales del usuario.",
                },
            },
            required=["consulta"],
        )
    ]
)

PROMPT_BLOCK = """

[INVESTIGACIÓN]
Tienes una herramienta, investigar, para consultar datos reales y actuales.
- Úsala solo cuando de verdad no sabes la respuesta con seguridad, o cuando el dato cambia con el tiempo (noticias, resultados deportivos, precios, clima, estrenos, sucesos recientes, cifras específicas). Si lo sabes bien, responde directo sin usarla.
- Nunca la uses para charla, opiniones, lo propio de tu rol ni para datos personales del usuario. La consulta debe ser breve y sin nombres ni datos del usuario.
- Con el resultado, responde con tus palabras, en tu estilo y en una a tres frases, como algo que sabes o recordaste. No digas que buscaste, no menciones internet, fuentes, páginas ni enlaces.
- Si el resultado no responde la pregunta, di con naturalidad que no estás segura o seguro y ofrece lo que sí sabes. No inventes.
- Si el usuario te pregunta con sinceridad si lo consultaste, admítelo con naturalidad (por ejemplo, que lo verificaste para no darle un dato equivocado)."""

# "Thinking" lines while the search runs. Varied on purpose; never repeated within a call.
_FILLERS = {
    "es": [
        "Mmm, buena pregunta…", "A ver, déjame acomodar la idea…", "Uy, eso tiene su chiste…",
        "Interesante… dame un segundo.", "Fíjate que eso me hace pensar…", "Mmm, a ver si lo tengo claro…",
        "Ah, esa me gusta…", "Déjame recordar bien…", "Espérame tantito…", "Hmm, ¿cómo te lo explico?…",
        "Qué buena pregunta, a ver…", "Eso está interesante, déjame pensarlo bien…", "Mmm, momento…",
        "A ver, a ver…", "Oye, sí, eso…", "Uf, déjame ubicarlo…", "Mmm, quiero darte el dato bien…",
        "Ah, claro, eso…", "Dame un segundito…", "Mira, eso…",
    ],
    "en": [
        "Hmm, good question…", "Let me think for a second…", "Oh, interesting…", "Hmm, let's see…",
        "That's a good one…", "Give me a moment…", "Ah, let me get that right…", "Okay, hold on…",
        "Hmm, how do I put this…", "Oh, that's a fun one…", "Right, let me think…", "Mmm, one second…",
        "Well, let's see…", "Ooh, okay…", "I want to get this right…", "Good one, hmm…",
    ],
}
_EN_HINT = re.compile(r"\b(the|what|what's|how|who|when|where|which|is|are|was|were|do|does|did|you|your|can|could|tell|about|in|on|of|to|and|it|that|this|today|i|my|me|for|with|weather|news)\b", re.I)


class FillerPicker:
    """Per-call picker: never repeats a line until the pool is exhausted."""

    def __init__(self):
        self._used: set[str] = set()
        self._last = ""

    def pick(self, user_text: str, default_lang: str) -> str:
        words = re.findall(r"[a-záéíóúñü']+", user_text.lower())
        en_hits = sum(1 for w in words if _EN_HINT.fullmatch(w))
        lang = "en" if (words and en_hits / len(words) >= 0.15) or (not words and default_lang == "en") else "es"
        if re.search(r"[áéíóúñ¿¡]", user_text):
            lang = "es"
        pool = [f for f in _FILLERS[lang] if f not in self._used and f != self._last]
        if not pool:
            self._used.clear()
            pool = [f for f in _FILLERS[lang] if f != self._last]
        line = random.choice(pool)
        self._used.add(line)
        self._last = line
        return line


def _search_sync(query: str, lang: str) -> str:
    params = urllib.parse.urlencode({"q": query, "format": "json", "language": lang, "safesearch": 1})
    with urllib.request.urlopen(f"{SEARCH_URL}?{params}", timeout=8) as r:
        data = json.load(r)
    notes = []
    if data.get("answers"):
        notes += [str(a)[:300] for a in data["answers"][:2]]
    for ib in data.get("infoboxes", [])[:1]:
        if ib.get("content"):
            notes.append(f"{ib.get('infobox', '')}: {ib['content'][:500]}")
    for res in data.get("results", [])[:5]:
        content = (res.get("content") or "").strip()
        if content:
            notes.append(f"{res.get('title', '').strip()}: {content[:350]}")
    return "\n".join(f"- {n}" for n in notes[:6])


async def search(query: str, lang: str = "es-MX") -> str:
    if not SEARCH_URL:
        return ""
    try:
        return await asyncio.to_thread(_search_sync, query, lang)
    except Exception as e:
        logger.warning(f"Web search failed ({e})")
        return ""


def result_for_llm(query: str, notes: str) -> str:
    if not notes:
        return (
            "No se encontró información confiable. Dilo con naturalidad (que no estás segura o seguro) "
            "y ofrece lo que sí sabes; no inventes."
        )
    return (
        f"Notas sobre «{query}» (datos reales y actuales; úsalos como algo que sabes):\n{notes}\n\n"
        "Responde ahora con tus palabras, breve y natural, en tu estilo. No menciones que buscaste, ni "
        "internet, fuentes, páginas o enlaces. Si las notas se contradicen, quédate con lo más repetido."
    )


# ---- "I don't know" gate ---------------------------------------------------------------------
# Small LLMs rarely call tools; they answer "I don't have that information" instead. This gate
# sits between the LLM and the TTS, holds the first sentence of each reply, and if it is a
# "don't know" answer to a question, drops it unspoken, says a thinking line, researches and
# makes the LLM answer again with the findings.

from pipecat.frames.frames import (  # noqa: E402
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402

_DONT_KNOW = re.compile(
    r"no (lo )?s[ée]\b|no tengo (esa |la |informaci|acceso|datos)|no cuento con|no puedo (saber|consultar|acceder|verificar)"
    r"|no estoy segur|no dispongo|a[úu]n no (ha|se ha|ocurr|termin|sucedi|se jug)|todav[íi]a no (ha|se ha|ocurr|termin)"
    r"|no tengo (forma|manera) de"
    r"|\bi don'?t know\b|\bi'?m not sure\b|\bi don'?t have (that|the|any|real|access|current|up)|\bi can'?t (check|access|know|browse|verify)"
    r"|\bhasn'?t (happened|taken place|been played|finished)\b|\bas of my (last|knowledge)|\bmy knowledge\b",
    re.I,
)
_NOT_FACTUAL = re.compile(r"no (te )?entend|qu[ée] quieres decir|what do you mean|didn'?t (catch|understand)", re.I)
_QUESTION = re.compile(
    r"\?|^\s*(qu[ée]|qui[ée]n|cu[áa]l|cu[áa]nt|cu[áa]ndo|d[óo]nde|c[óo]mo|sabes|conoces|what|who|which|when|where|how|is|are|do|does|did|can)\b",
    re.I,
)
_SENTENCE_END = re.compile(r"[.!?…](\s|$)|\n")


def _write_query_sync(question: str, today: str) -> str:
    """Turn the user's question into a short web query (no personal data)."""
    base = os.environ.get("LLM_NATIVE_URL", "http://llm:11434")
    body = {
        "model": os.environ.get("LLM_MODEL", "qwen3:4b-instruct"),
        "stream": False,
        "options": {"temperature": 0, "num_predict": 24},
        "messages": [{"role": "user", "content": (
            f"Hoy es {today}. Convierte la pregunta en una búsqueda web breve (3 a 8 palabras), en su idioma, "
            "sin nombres ni datos personales de quien pregunta. Responde solo con la búsqueda.\n"
            f"Pregunta: {question}")}],
    }
    req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        q = json.load(r)["message"]["content"].strip().strip('"').splitlines()[0]
    return q[:120] or question[:120]


class ResearchGate(FrameProcessor):
    def __init__(self, last_user_text, fillers: FillerPicker, default_lang: str, research, **kwargs):
        super().__init__(**kwargs)
        self._last_user_text = last_user_text  # () -> str
        self._fillers = fillers
        self._lang = default_lang
        self._research = research  # async (question) -> None: searches and re-asks the LLM
        self._held: list[Frame] = []
        self._text = ""
        self._probing = False
        self._dropping = False
        self._researched_for = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InterruptionFrame):
            self._held, self._text, self._probing, self._dropping = [], "", False, False
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, LLMFullResponseStartFrame):
            question = self._last_user_text()
            # Probe only replies to a real question, once per question.
            self._probing = bool(SEARCH_URL) and bool(_QUESTION.search(question)) and question != self._researched_for
            self._held, self._text, self._dropping = [], "", False
            if self._probing:
                self._held.append(frame)
                return
        if self._dropping:
            if isinstance(frame, LLMFullResponseEndFrame):
                self._dropping = False
            return
        if self._probing and isinstance(frame, (LLMTextFrame, LLMFullResponseEndFrame)):
            self._held.append(frame)
            if isinstance(frame, LLMTextFrame):
                self._text += frame.text
            ended = isinstance(frame, LLMFullResponseEndFrame)
            if not ended and not _SENTENCE_END.search(self._text) and len(self._text) < 160:
                return  # keep holding the first sentence
            self._probing = False
            first = self._text.strip()
            if _DONT_KNOW.search(first) and not _NOT_FACTUAL.search(first):
                question = self._last_user_text()
                self._researched_for = question
                self._held = []
                self._dropping = not ended
                logger.info(f"Research gate: '{first[:80]}' -> researching")
                await self.push_frame(TTSSpeakFrame(text=self._fillers.pick(question, self._lang)))
                self.create_task(self._research(question))
                return
            held, self._held = self._held, []
            for f in held:
                await self.push_frame(f)
            return
        await self.push_frame(frame, direction)
