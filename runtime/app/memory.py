"""Memory M1: episodes (one per call) + open threads, per avatar.

Brain analogy (docs/memoria.md):
- working memory  = the LLM context during the call (not stored here),
- consolidation   = `consolidate()` after hang-up ("sleep"): the LLM turns the
                    transcript into an episode summary and open threads,
- episodic memory = `episodes` table,
- recall          = `recall_block()` at call start: last episodes + open threads.

Each avatar is a separate entity: every query is scoped by avatar_id and nothing
is shared between avatars.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from app import config

DB_PATH = config.DATA_DIR / "memory.db"
MIN_USER_TURNS = 2  # shorter calls are not worth remembering

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    avatar_id TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL NOT NULL,
    fresh_start INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',       -- pending | done | failed
    summary TEXT,
    topics TEXT,                                  -- JSON list
    user_mood TEXT,
    where_left_off TEXT,
    transcript TEXT NOT NULL                      -- JSON list of {role, content}
);
CREATE INDEX IF NOT EXISTS ix_episodes_avatar ON episodes(avatar_id, ended_at);
CREATE TABLE IF NOT EXISTS threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    avatar_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    next_step TEXT,
    status TEXT NOT NULL DEFAULT 'open',          -- open | resolved
    episode_id INTEGER,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_threads_avatar ON threads(avatar_id, status);
-- M2: semantic facts about the user ("attribute = value"), per avatar, never shared.
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    avatar_id TEXT NOT NULL,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,         -- 0..1
    source TEXT NOT NULL DEFAULT 'consolidation', -- consolidation | explicit ("recuerda que...")
    episode_id INTEGER,
    status TEXT NOT NULL DEFAULT 'active',        -- active | forgotten | outdated
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_facts_avatar ON facts(avatar_id, status);
-- M3: procedural memory ("how to work with this person"), per avatar.
CREATE TABLE IF NOT EXISTS procedures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    avatar_id TEXT NOT NULL,
    kind TEXT NOT NULL,                           -- preferencia | nivel | error_recurrente | plan
    content TEXT NOT NULL,
    progress TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 0.6,
    stability REAL NOT NULL DEFAULT 2,            -- days; doubles each time it is confirmed
    reinforced INTEGER NOT NULL DEFAULT 0,
    last_used REAL,
    episode_id INTEGER,
    status TEXT NOT NULL DEFAULT 'active',        -- active | archived | forgotten | done
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_proc_avatar ON procedures(avatar_id, status);
"""

# M3 columns added to facts created by M2 (strength / forgetting / sensitivity).
_FACT_COLUMNS = {
    "stability": "REAL NOT NULL DEFAULT 2",
    "reinforced": "INTEGER NOT NULL DEFAULT 0",
    "last_used": "REAL",
    "sensitive": "INTEGER NOT NULL DEFAULT 0",
}
_migrated = False


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    global _migrated
    if not _migrated:
        if "presence" not in {r[1] for r in conn.execute("PRAGMA table_info(episodes)")}:
            conn.execute("ALTER TABLE episodes ADD COLUMN presence TEXT DEFAULT ''")
        have = {r[1] for r in conn.execute("PRAGMA table_info(facts)")}
        for col, decl in _FACT_COLUMNS.items():
            if col not in have:
                conn.execute(f"ALTER TABLE facts ADD COLUMN {col} {decl}")
        conn.commit()
        _migrated = True
    return conn


# ---- M3: strength and forgetting (simplified LTP, docs/memoria.md section 4) ----------
# R = exp(-days since last use / S). S starts at 2 days and doubles each time the memory is
# repeated or confirmed, so what keeps coming up becomes near-permanent and trivia fades.

MAX_STABILITY = 3650.0


def _retrievability(row, now: float | None = None) -> float:
    now = now or time.time()
    last = row["last_used"] or row["updated_at"]
    return math.exp(-max(0.0, now - last) / 86400 / max(0.5, row["stability"] or 2))


def prune(avatar_id: str | None = None) -> int:
    """Archive what has faded (R < 0.05) and was never important (I < 0.3). Not deleted: archived."""
    now, n = time.time(), 0
    with _db() as conn:
        for table in ("facts", "procedures"):
            q = f"SELECT * FROM {table} WHERE status='active'" + (" AND avatar_id=?" if avatar_id else "")
            for r in conn.execute(q, (avatar_id,) if avatar_id else ()).fetchall():
                if r["importance"] < 0.3 and _retrievability(r, now) < 0.05:
                    conn.execute(f"UPDATE {table} SET status='archived', updated_at=? WHERE id=?", (now, r["id"]))
                    n += 1
    if n:
        logger.info(f"Memory: archived {n} faded memories")
    return n


# ---- recall (call start) ------------------------------------------------------


def _ago(ts: float) -> str:
    days = (time.time() - ts) / 86400
    if days < 1 / 24:
        return "hace unos minutos"
    if days < 1:
        return f"hace {int(days * 24)} horas"
    if days < 2:
        return "ayer"
    if days < 30:
        return f"hace {int(days)} días"
    return datetime.fromtimestamp(ts).strftime("el %d/%m/%Y")


def recall(avatar_id: str, episodes: int = 3) -> dict[str, Any]:
    with _db() as conn:
        eps = conn.execute(
            "SELECT id, ended_at, summary, user_mood, where_left_off FROM episodes "
            "WHERE avatar_id=? AND status='done' ORDER BY ended_at DESC LIMIT ?",
            (avatar_id, episodes),
        ).fetchall()
        threads = conn.execute(
            "SELECT id, topic, next_step, updated_at FROM threads WHERE avatar_id=? AND status='open' "
            "ORDER BY updated_at DESC LIMIT 5",
            (avatar_id,),
        ).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM episodes WHERE avatar_id=?", (avatar_id,)).fetchone()[0]
    return {"episodes": [dict(e) for e in eps], "threads": [dict(t) for t in threads], "total_calls": total,
            "facts": list_facts(avatar_id), "procedures": list_procedures(avatar_id)}


# ---- M2: facts ------------------------------------------------------------------

MAX_FACTS_IN_PROMPT = 25


def list_facts(avatar_id: str, limit: int = 200, status: str = "active") -> list[dict]:
    now = time.time()
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, attribute, value, importance, source, updated_at, created_at, stability, reinforced, "
            "last_used, sensitive FROM facts "
            "WHERE avatar_id=? AND status=? ORDER BY importance DESC, updated_at DESC LIMIT ?",
            (avatar_id, status, limit),
        ).fetchall()
    return [{**dict(r), "strength": round(_retrievability(r, now), 2)} for r in rows]


_WORD = re.compile(r"\w{3,}")


def _keywords(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def select_facts(avatar_id: str, hint: str = "", limit: int = MAX_FACTS_IN_PROMPT) -> list[dict]:
    """Per-turn retrieval: score = 0.45 relevance to what the user just said + 0.25 R + 0.30 I.
    Facts that match the current turn count as "used" (their clock restarts)."""
    facts = list_facts(avatar_id)
    words = _keywords(hint)
    for f in facts:
        hits = len(words & _keywords(f["attribute"] + " " + f["value"])) if words else 0
        f["_rel"] = min(1.0, hits / 2)
        f["_score"] = 0.45 * f["_rel"] + 0.25 * f["strength"] + 0.30 * f["importance"]
    chosen = sorted(facts, key=lambda f: f["_score"], reverse=True)[:limit]
    used = [f["id"] for f in chosen if f["_rel"] > 0]
    if used:
        with _db() as conn:
            conn.executemany("UPDATE facts SET last_used=? WHERE id=?", [(time.time(), i) for i in used])
    return chosen


def facts_block(avatar_id: str, hint: str = "") -> str:
    """What the avatar knows about the user; rebuilt every turn, so facts saved mid-call apply at once."""
    facts = select_facts(avatar_id, hint)
    if not facts:
        return ""

    def line(f: dict) -> str:
        notes = []
        if f.get("sensitive"):
            notes.append("tema sensible: no lo menciones si no lo trae")
        if f["strength"] < 0.3 and f["source"] != "explicit":
            notes.append("dato de hace tiempo: confírmalo antes de darlo por hecho")
        return f"- {f['attribute']}: {f['value']}" + (f" ({'; '.join(notes)})" if notes else "")

    lines = "\n".join(line(f) for f in facts)
    return (
        "\n\n[LO QUE SABES DE ESTA PERSONA]\n"
        "Datos que te ha contado (pueden haber cambiado). Úsalos con naturalidad cuando vengan al caso; no los "
        "recites todos. Si te pregunta qué recuerdas de él o ella, cuéntaselo en pocas frases.\n" + lines
    )


def add_fact(avatar_id: str, attribute: str, value: str, importance: float = 0.6,
             source: str = "consolidation", episode_id: int | None = None, sensitive: bool = False) -> int:
    attribute, value = attribute.strip()[:80], value.strip()[:300]
    now = time.time()
    with _db() as conn:
        # Same attribute again: the newer value replaces the old one.
        old = conn.execute(
            "SELECT id, value FROM facts WHERE avatar_id=? AND status='active' AND lower(attribute)=lower(?)",
            (avatar_id, attribute),
        ).fetchone()
        if old and old["value"].strip().lower() == value.lower():
            # Repeated / confirmed: reinforce (stability doubles), like LTP.
            conn.execute(
                "UPDATE facts SET updated_at=?, last_used=?, importance=max(importance, ?), "
                "stability=min(stability*2, ?), reinforced=reinforced+1, sensitive=max(sensitive, ?) WHERE id=?",
                (now, now, importance, MAX_STABILITY, int(sensitive), old["id"]),
            )
            return old["id"]
        if old and source == "consolidation":
            conn.execute("UPDATE facts SET status='outdated', updated_at=? WHERE id=?", (now, old["id"]))
        cur = conn.execute(
            "INSERT INTO facts (avatar_id, attribute, value, importance, source, episode_id, created_at, updated_at, "
            "last_used, sensitive, stability) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (avatar_id, attribute, value, max(0.0, min(1.0, importance)), source, episode_id, now, now, now,
             int(sensitive), 30.0 if source == "explicit" else 2.0),
        )
        return cur.lastrowid


def forget_fact(avatar_id: str, fact_id: int) -> bool:
    with _db() as conn:
        return conn.execute(
            "UPDATE facts SET status='forgotten', updated_at=? WHERE avatar_id=? AND id=? AND status='active'",
            (time.time(), avatar_id, fact_id),
        ).rowcount > 0


# ---- M3: procedural memory ------------------------------------------------------

_PROCEDURAL_ATTR = re.compile(r"^(preferencia|nivel|error|plan)", re.I)
# Backup for the model's "sensitive" flag (it misses many): health, mental health, money, family pain.
_SENSITIVE = re.compile(
    r"ansiedad|depresi|terapia|psic|salud|enfermedad|diagn|medicament|c[áa]ncer|diabetes|embaraz|duelo|"
    r"falleci|muri[óo]|divorci|separaci|deuda|dinero|sueldo|salario|pr[ée]stamo|adicci|alcohol|abuso|"
    r"anxiety|depress|therapy|illness|disease|debt|divorce|grief|addiction", re.I)

PROC_KINDS = ("nivel", "preferencia", "error_recurrente", "plan")
_PROC_TITLES = {
    "nivel": "Nivel",
    "preferencia": "Preferencias",
    "error_recurrente": "Errores o dificultades que se repiten",
    "plan": "Plan en curso y avance",
}


def list_procedures(avatar_id: str, status: str = "active") -> list[dict]:
    now = time.time()
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM procedures WHERE avatar_id=? AND status=? ORDER BY kind, importance DESC, updated_at DESC",
            (avatar_id, status),
        ).fetchall()
    return [{**dict(r), "strength": round(_retrievability(r, now), 2)} for r in rows]


def add_procedure(avatar_id: str, kind: str, content: str, progress: str = "", importance: float = 0.6,
                  episode_id: int | None = None, same_as: int | None = None) -> int:
    kind = kind if kind in PROC_KINDS else "preferencia"
    content, progress = content.strip(), progress.strip()
    # Small models sometimes write the kind as the content ("error_recurrente: ...", or only the
    # kind with the real text in progress): normalise.
    for k in (kind, kind.replace("_", " ")):
        if content.lower().startswith(k):
            content = content[len(k):].lstrip(" :-–").strip()
    if not content and progress:
        content, progress = progress, ""
    if not content:
        return 0
    content, progress = content[:1].upper() + content[1:300], progress[:200]
    now = time.time()
    with _db() as conn:
        old = None
        if same_as:
            old = conn.execute("SELECT * FROM procedures WHERE id=? AND avatar_id=? AND status='active'",
                               (same_as, avatar_id)).fetchone()
        if not old:
            old = conn.execute(
                "SELECT * FROM procedures WHERE avatar_id=? AND status='active' AND kind=? AND lower(content)=lower(?)",
                (avatar_id, kind, content),
            ).fetchone()
        if not old and kind == "nivel":  # a single current level: the new one replaces it
            conn.execute("UPDATE procedures SET status='done', updated_at=? WHERE avatar_id=? AND kind='nivel' "
                         "AND status='active'", (now, avatar_id))
        if old:
            conn.execute(
                "UPDATE procedures SET content=?, progress=CASE WHEN ?<>'' THEN ? ELSE progress END, "
                "importance=max(importance, ?), stability=min(stability*2, ?), reinforced=reinforced+1, "
                "last_used=?, updated_at=? WHERE id=?",
                (old["content"], progress, progress, importance, MAX_STABILITY, now, now, old["id"]),
            )
            return old["id"]
        cur = conn.execute(
            "INSERT INTO procedures (avatar_id, kind, content, progress, importance, episode_id, last_used, "
            "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (avatar_id, kind, content, progress, max(0.0, min(1.0, importance)), episode_id, now, now, now),
        )
        return cur.lastrowid


def update_procedure(avatar_id: str, proc_id: int, **fields) -> bool:
    allowed = {k: v for k, v in fields.items() if k in ("content", "progress", "kind", "status") and v is not None}
    if not allowed:
        return False
    sets = ", ".join(f"{k}=?" for k in allowed)
    with _db() as conn:
        return conn.execute(f"UPDATE procedures SET {sets}, updated_at=? WHERE avatar_id=? AND id=?",
                            (*allowed.values(), time.time(), avatar_id, proc_id)).rowcount > 0


def update_fact(avatar_id: str, fact_id: int, attribute: str | None = None, value: str | None = None,
                sensitive: bool | None = None) -> bool:
    sets, vals = [], []
    for col, v in (("attribute", attribute), ("value", value)):
        if v is not None and v.strip():
            sets.append(f"{col}=?"); vals.append(v.strip()[:300])
    if sensitive is not None:
        sets.append("sensitive=?"); vals.append(int(sensitive))
    if not sets:
        return False
    with _db() as conn:
        # Edited by the user = confirmed: becomes explicit and strong.
        return conn.execute(
            f"UPDATE facts SET {', '.join(sets)}, source='explicit', importance=max(importance, 0.8), "
            "stability=max(stability, 30), updated_at=?, last_used=? WHERE avatar_id=? AND id=? AND status='active'",
            (*vals, time.time(), time.time(), avatar_id, fact_id),
        ).rowcount > 0


def procedures_block(avatar_id: str) -> str:
    procs = list_procedures(avatar_id)
    if not procs:
        return ""
    lines = ["", "", "[CÓMO TRABAJAR CON ESTA PERSONA]",
             "Lo que has aprendido de llamadas anteriores. Adáptate a ello sin anunciarlo. Si hay errores que se "
             "repiten o un plan en curso, retómalo con naturalidad en algún momento de la llamada."]
    for kind in PROC_KINDS:
        items = [p for p in procs if p["kind"] == kind][:6]
        if not items:
            continue
        lines.append(f"{_PROC_TITLES[kind]}:")
        for p in items:
            extra = []
            if p["progress"]:
                extra.append(f"avance: {p['progress'][:160]}")
            if p["reinforced"]:
                extra.append(f"visto {p['reinforced'] + 1} veces")
            lines.append(f"- {p['content']}" + (f" ({'; '.join(extra)})" if extra else ""))
    return "\n".join(lines)


_STOP = set("que de la el los las un una y o a en con por para lo eso esto mi me te tu su sus del al es "
            "favor please todo nada mejor ahora ya también tambien dije sobre "
            "that the a an and or of to my me you your it this about is what said".split())


def forget_matching(avatar_id: str, text: str, since: float) -> list[dict]:
    """ "olvida eso" -> the last fact saved in this call; "olvida lo de mi perro" -> facts that match."""
    words = {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in _STOP}
    facts = list_facts(avatar_id)
    if not words:
        recent = [f for f in facts if f["updated_at"] >= since]
        hits = sorted(recent, key=lambda f: f["updated_at"], reverse=True)[:1]
    else:
        hits = [f for f in facts
                if words & set(re.findall(r"\w+", (f["attribute"] + " " + f["value"]).lower()))]
    for f in hits:
        forget_fact(avatar_id, f["id"])
    return hits


_REMEMBER = re.compile(
    r"(?:^|[.,;!?¿¡]\s*)(?:(?:mejor|ya|y|ahora|también|tambien|por favor|please|oye|hey|bueno|ok|okay|and|also|just)\s+)*"
    r"(?:recuerda|acuérdate de|acuerdate de|no olvides|remember|don't forget|do not forget)\s+(?:que\s+|that\s+)?(.{4,})",
    re.I,
)
_FORGET = re.compile(
    r"(?:^|[.,;!?¿¡]\s*)(?:(?:mejor|ya|y|ahora|también|tambien|por favor|please|oye|hey|bueno|ok|okay|and|also|just)\s+)*"
    r"(?:olvida|olvídate de|olvidate de|borra de tu memoria|forget(?: about)?)\b\s*(.*)",
    re.I,
)


def live_command(avatar_id: str, user_text: str, since: float) -> str:
    """Live salience: explicit "remember / forget" orders take effect immediately.
    Returns a note for the LLM's next reply ("" if the message had no such order)."""
    m = _FORGET.search(user_text)
    if m:
        gone = forget_matching(avatar_id, m.group(1), since)
        if gone:
            items = "; ".join(f"{f['attribute']}: {f['value']}" for f in gone)
            logger.info(f"Memory: forgot {len(gone)} fact(s) for {avatar_id}")
            return f"\n- El usuario pidió que olvidaras algo y ya lo borraste de tu memoria ({items}). Confírmalo en una frase."
        return "\n- El usuario pidió que olvidaras algo, pero no tenías guardado nada así. Díselo en una frase."
    m = _REMEMBER.search(user_text)
    if m:
        value = m.group(1).strip().rstrip(".!?")
        add_fact(avatar_id, "Pidió que recordaras", value, importance=1.0, source="explicit")
        logger.info(f"Memory: explicit fact saved for {avatar_id}: {value[:80]}")
        return f"\n- El usuario pidió que recordaras: «{value}». Ya quedó guardado; confírmalo en una frase natural."
    return ""


def recall_block(avatar_id: str) -> str:
    """Memory section for the system prompt; empty when there is nothing to recall."""
    mem = recall(avatar_id)
    procs = procedures_block(avatar_id)
    if not mem["episodes"]:
        return procs.strip()
    lines = [
        "Llamadas anteriores con esta persona.",
        "Son recuerdos resumidos y pueden ser imprecisos. Úsalos con naturalidad; no los recites.",
    ]
    for i, e in enumerate(mem["episodes"]):
        label = "Última llamada" if i == 0 else "Antes"
        lines.append(f"- {label} ({_ago(e['ended_at'])}): {e['summary']}")
        if i == 0 and e.get("where_left_off"):
            lines.append(f"  Dónde se quedó: {e['where_left_off']}")
        if i == 0 and e.get("user_mood"):
            lines.append(f"  Cómo se le notó: {e['user_mood']}")
    if mem["threads"]:
        lines.append("Temas pendientes:")
        lines += [f"- {t['topic']}" + (f" (siguiente paso: {t['next_step']})" if t["next_step"] else "") for t in mem["threads"]]
    lines.append(
        "Al saludar, menciona en una frase que recuerdas la última llamada y pregunta si quiere retomar "
        "donde se quedaron o empezar algo nuevo. Si dice que quiere empezar de cero, hazlo sin volver a "
        "mencionar la memoria."
    )
    return "\n".join(lines) + procs


# ---- capture (hang-up) --------------------------------------------------------


def _clean_transcript(messages: list[dict]) -> list[dict[str, str]]:
    out = []
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = str(content).strip()
        if not content or content.startswith(("[La videollamada", "[Silencio")):
            continue
        out.append({"role": role, "content": content})
    return out


def save_episode(avatar_id: str, messages: list[dict], started_at: float, fresh_start: bool,
                 presence: str = "") -> int | None:
    transcript = _clean_transcript(messages)
    if sum(1 for t in transcript if t["role"] == "user") < MIN_USER_TURNS:
        logger.info(f"Memory: call with {avatar_id} too short, not saved")
        return None
    with _db() as conn:
        cur = conn.execute(
            "INSERT INTO episodes (avatar_id, started_at, ended_at, fresh_start, transcript, presence) VALUES (?,?,?,?,?,?)",
            (avatar_id, started_at, time.time(), int(fresh_start), json.dumps(transcript, ensure_ascii=False), presence),
        )
        return cur.lastrowid


# ---- consolidation ("sleep") ---------------------------------------------------

_CONSOLIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "user_mood": {"type": "string"},
        "where_left_off": {"type": "string"},
        "new_threads": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"topic": {"type": "string"}, "next_step": {"type": "string"}},
                "required": ["topic", "next_step"],
            },
        },
        "resolved_thread_ids": {"type": "array", "items": {"type": "integer"}},
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "attribute": {"type": "string"},
                    "value": {"type": "string"},
                    "importance": {"type": "number"},
                    "sensitive": {"type": "boolean"},
                },
                "required": ["attribute", "value", "importance", "sensitive"],
            },
        },
        "outdated_fact_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["summary", "topics", "user_mood", "where_left_off", "new_threads", "resolved_thread_ids",
                 "facts", "outdated_fact_ids"],
}

_CONSOLIDATION_PROMPT = """\
Eres el sistema de memoria de un avatar conversacional. Resume la llamada para que el avatar la recuerde \
en la próxima. Escribe en español, en tercera persona sobre "el usuario", sin inventar nada que no esté en la \
transcripción.

Rol del avatar: {role}

Temas pendientes de llamadas anteriores (id: tema):
{open_threads}

Datos que ya sabes del usuario (id: dato = valor):
{known_facts}

Devuelve JSON con:
- summary: 2 a 4 frases con lo esencial: qué se hizo, qué dijo el usuario de importante, resultados o acuerdos.
- topics: 2 a 5 temas cortos.
- user_mood: una frase sobre cómo se le notó (interesado, incómodo, cansado...), solo si se nota en el texto.
- where_left_off: en qué punto exacto quedó la conversación o la actividad (por ejemplo la etapa de la entrevista).
- new_threads: temas que quedaron pendientes para retomar, con el siguiente paso concreto. Lista vacía si no hay.
- resolved_thread_ids: ids de temas pendientes anteriores que en esta llamada quedaron resueltos.
- facts: datos NUEVOS y estables que el usuario dijo de sí mismo (no pongas aquí preferencias, nivel, errores ni planes: esos van en procedures) (nombre, edad, trabajo, ciudad, familia, mascotas, gustos, objetivos, nivel de inglés, horarios, restricciones, fechas importantes...). Cada uno con attribute corto ("Trabajo", "Objetivo con el inglés"), value concreto y importance 0-1 (1 = clave para su objetivo). Solo lo que el usuario afirmó; nada sobre el avatar; no repitas datos ya sabidos que no cambiaron. Máximo 8. Lista vacía si no hay.
- outdated_fact_ids: ids de datos ya sabidos que el usuario corrigió o que dejaron de ser ciertos.
- En cada dato de facts, sensitive = true si es de salud, salud mental, dinero, pareja, familia difícil, temas dolorosos o íntimos.

Transcripción:
{transcript}
"""


_PROC_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(PROC_KINDS)},
                    "content": {"type": "string"},
                    "progress": {"type": "string"},
                    "importance": {"type": "number"},
                    "same_as_id": {"type": "integer"},
                },
                "required": ["kind", "content", "progress", "importance", "same_as_id"],
            },
        },
        "done_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["items", "done_ids"],
}

_PROC_PROMPT = """\
Eres el sistema de memoria de un avatar conversacional. Anota CÓMO TRABAJAR con este usuario la próxima vez, \
según lo que se observó en la llamada. Escribe en español, sin inventar.

Rol del avatar: {role}

Ya sabías (id: tipo: contenido [avance]):
{known}

Tipos (kind), uno por elemento:
- "nivel": su nivel o dominio en lo que trabajan con el avatar. Ej.: "Inglés A2-B1: entiende bien, le cuesta hablar con fluidez".
- "preferencia": cómo le gusta trabajar. Ej.: "Prefiere que lo corrijan al final, no a media frase", "Le gustan los ejemplos de su trabajo".
- "error_recurrente": un error o dificultad concreta que mostró. Ej.: "Omite la -s de tercera persona (she have)", "Usa presente en lugar de pasado (yesterday I go)".
- "plan": lo que se está trabajando y el siguiente paso. Ej.: "Practicar el pasado simple con situaciones de su trabajo".

Reglas:
- content: frase corta y concreta, empezando por lo importante (no repitas el tipo).
- importance: número entre 0 y 1 (1 = clave para su objetivo).
- progress: avance observado en esta llamada (ej.: "lo corrigió solo al repetir") o "".
- Datos personales (trabajo, familia, ciudad, emociones) NO van aquí.
- Si es lo mismo que algo que ya sabías, pon su id en same_as_id; si es nuevo, same_as_id = 0.
- done_ids: ids de errores ya superados o planes terminados en esta llamada.
- Si la transcripción empieza con [PRESENCIA EN CÁMARA], puedes anotar UN patrón no verbal claro y útil para el \
rol, como "error_recurrente" o "plan" (ej.: "Mantiene poco contacto visual al responder", "Sonríe poco en la \
presentación"), solo si los números lo muestran con claridad; con progress, compáralo con lo que ya sabías.
- Máximo 6 elementos; lista vacía si la llamada no dio información de este tipo.

Transcripción:
{transcript}
"""


# Same context as the calls (OLLAMA_CONTEXT_LENGTH): a different num_ctx makes Ollama reload the
# model bigger (16k: 4.0 GB vs 3.3 GB) right after a call, while the avatar and the voice are still
# on the card; it overflowed into shared memory and everything crawled. ~18k chars ≈ 5k tokens.
LLM_CTX = 8192


def _ollama_chat(prompt: str, schema: dict | None = None) -> dict:
    """Structured output from the local LLM. Small models in JSON mode sometimes get stuck emitting
    whitespace until the token cap; then retry with another temperature/seed."""
    base = config.LLM_BASE_URL.removesuffix("/v1").rstrip("/")
    last: Exception | None = None
    for attempt, temp in enumerate((0.2, 0.6, 0.9)):
        body = {
            "model": config.LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema or _CONSOLIDATION_SCHEMA,
            "stream": False,
            "options": {"temperature": temp, "seed": 7 + attempt, "num_ctx": LLM_CTX, "num_predict": 1500},
        }
        req = urllib.request.Request(
            f"{base}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            content = json.load(r)["message"]["content"]
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            last = e
            logger.info(f"Memory: malformed JSON from the LLM (attempt {attempt + 1}), retrying")
    raise last


def _consolidate_sync(episode_id: int, role: str) -> None:
    with _db() as conn:
        ep = conn.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
        if not ep:
            return
        threads = conn.execute(
            "SELECT id, topic FROM threads WHERE avatar_id=? AND status='open'", (ep["avatar_id"],)
        ).fetchall()
    known = list_facts(ep["avatar_id"], 60)
    transcript = json.loads(ep["transcript"])
    text = "\n".join(f"{'Usuario' if t['role'] == 'user' else 'Avatar'}: {t['content']}" for t in transcript)
    presence = ep["presence"] if "presence" in ep.keys() else ""
    proc_text = (f"[PRESENCIA EN CÁMARA durante la llamada] {presence}\n\n" if presence else "") + text
    prompt = _CONSOLIDATION_PROMPT.format(
        role=role[:1500],
        open_threads="\n".join(f"{t['id']}: {t['topic']}" for t in threads) or "(ninguno)",
        known_facts="\n".join(f"{x['id']}: {x['attribute']} = {x['value']}" for x in known) or "(ninguno)",
        transcript=text[-18000:],
    )
    t0 = time.time()
    try:
        out = _ollama_chat(prompt)
    except Exception as e:
        logger.warning(f"Memory: consolidation of episode {episode_id} failed: {e}")
        with _db() as conn:
            conn.execute("UPDATE episodes SET status='failed' WHERE id=?", (episode_id,))
        return

    now = time.time()
    valid_ids = {t["id"] for t in threads}
    with _db() as conn:
        conn.execute(
            "UPDATE episodes SET status='done', summary=?, topics=?, user_mood=?, where_left_off=? WHERE id=?",
            (
                out.get("summary", "").strip(),
                json.dumps(out.get("topics", []), ensure_ascii=False),
                out.get("user_mood", "").strip(),
                out.get("where_left_off", "").strip(),
                episode_id,
            ),
        )
        for tid in out.get("resolved_thread_ids", []):
            if tid in valid_ids:
                conn.execute("UPDATE threads SET status='resolved', updated_at=? WHERE id=?", (now, tid))
        for th in out.get("new_threads", [])[:5]:
            topic = str(th.get("topic", "")).strip()
            if topic:
                conn.execute(
                    "INSERT INTO threads (avatar_id, topic, next_step, episode_id, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (ep["avatar_id"], topic, str(th.get("next_step", "")).strip(), episode_id, now, now),
                )
    known_ids = {x["id"] for x in known}
    for fid in out.get("outdated_fact_ids", []):
        if fid in known_ids:
            with _db() as conn:
                conn.execute("UPDATE facts SET status='outdated', updated_at=? WHERE id=?", (time.time(), fid))
    new_facts = 0
    for fact in out.get("facts", [])[:8]:
        attr, val = str(fact.get("attribute", "")).strip(), str(fact.get("value", "")).strip()
        if attr and val and not _PROCEDURAL_ATTR.search(attr):  # those live in procedures
            add_fact(ep["avatar_id"], attr, val, float(fact.get("importance", 0.5) or 0.5), "consolidation",
                     episode_id, sensitive=bool(fact.get("sensitive")) or bool(_SENSITIVE.search(attr + " " + val)))
            new_facts += 1
    _procedures_pass(ep["avatar_id"], role, proc_text, episode_id)
    prune(ep["avatar_id"])
    logger.info(f"Memory: {new_facts} fact(s) learned from episode {episode_id}")
    logger.info(f"Memory: episode {episode_id} consolidated in {time.time() - t0:.1f}s: {out.get('summary', '')[:120]}")


def _procedures_pass(avatar_id: str, role: str, text: str, episode_id: int) -> None:
    known = list_procedures(avatar_id)
    prompt = _PROC_PROMPT.format(
        role=role[:1200],
        known="\n".join(f"{p['id']}: {p['kind']}: {p['content']}" + (f" [{p['progress']}]" if p["progress"] else "")
                        for p in known) or "(nada)",
        transcript=text[-16000:],
    )
    try:
        out = _ollama_chat(prompt, _PROC_SCHEMA)
    except Exception as e:
        logger.warning(f"Memory: procedural pass failed: {e}")
        return
    ids = {p["id"] for p in known}
    for pid in out.get("done_ids", []):
        if pid in ids:
            update_procedure(avatar_id, pid, status="done")
    n = 0
    for pr in out.get("items", [])[:6]:
        same = pr.get("same_as_id") or None
        if add_procedure(avatar_id, str(pr.get("kind", "")), str(pr.get("content", "")), str(pr.get("progress", "")),
                         float(pr.get("importance", 0.6) or 0.6), episode_id, same if same in ids else None):
            n += 1
    logger.info(f"Memory: {n} procedural item(s) for {avatar_id}")


async def consolidate(episode_id: int, role: str) -> None:
    await asyncio.to_thread(_consolidate_sync, episode_id, role)


async def consolidate_pending(roles: dict[str, str]) -> None:
    """Retry episodes left pending or failed (runtime restarted mid-consolidation)."""
    with _db() as conn:
        rows = conn.execute("SELECT id, avatar_id FROM episodes WHERE status IN ('pending','failed')").fetchall()
    for r in rows:
        await consolidate(r["id"], roles.get(r["avatar_id"], ""))
    await asyncio.to_thread(prune)


# ---- management ---------------------------------------------------------------


def forget_all(avatar_id: str) -> int:
    with _db() as conn:
        n = conn.execute("DELETE FROM episodes WHERE avatar_id=?", (avatar_id,)).rowcount
        conn.execute("DELETE FROM threads WHERE avatar_id=?", (avatar_id,))
        conn.execute("DELETE FROM facts WHERE avatar_id=?", (avatar_id,))
        conn.execute("DELETE FROM procedures WHERE avatar_id=?", (avatar_id,))
    return n


def forget_procedure(avatar_id: str, proc_id: int) -> bool:
    return update_procedure(avatar_id, proc_id, status="forgotten")


def export(avatar_id: str) -> dict:
    """Everything this avatar remembers about the user (for the Studio's export button)."""
    with _db() as conn:
        def rows(q):
            return [dict(r) for r in conn.execute(q, (avatar_id,)).fetchall()]
        return {
            "avatar_id": avatar_id,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "facts": rows("SELECT * FROM facts WHERE avatar_id=? ORDER BY id"),
            "procedures": rows("SELECT * FROM procedures WHERE avatar_id=? ORDER BY id"),
            "threads": rows("SELECT * FROM threads WHERE avatar_id=? ORDER BY id"),
            "episodes": [{**e, "transcript": json.loads(e["transcript"] or "[]")}
                         for e in rows("SELECT * FROM episodes WHERE avatar_id=? ORDER BY id")],
        }


def forget_episode(avatar_id: str, episode_id: int) -> bool:
    with _db() as conn:
        conn.execute("DELETE FROM threads WHERE avatar_id=? AND episode_id=?", (avatar_id, episode_id))
        return conn.execute("DELETE FROM episodes WHERE avatar_id=? AND id=?", (avatar_id, episode_id)).rowcount > 0


def resolve_thread(avatar_id: str, thread_id: int) -> bool:
    with _db() as conn:
        return (
            conn.execute(
                "UPDATE threads SET status='resolved', updated_at=? WHERE avatar_id=? AND id=?",
                (time.time(), avatar_id, thread_id),
            ).rowcount
            > 0
        )


def list_episodes(avatar_id: str) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, started_at, ended_at, fresh_start, status, summary, topics, user_mood, where_left_off "
            "FROM episodes WHERE avatar_id=? ORDER BY ended_at DESC",
            (avatar_id,),
        ).fetchall()
    return [{**dict(r), "topics": json.loads(r["topics"] or "[]")} for r in rows]


def path() -> Path:
    return DB_PATH
