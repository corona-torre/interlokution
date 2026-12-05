"""Current local date/time for the prompt, so avatars can chat about the hour or day."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app import config

_DAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
           "septiembre", "octubre", "noviembre", "diciembre"]


def _now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo(config.USER_TZ))
    except Exception:
        return datetime.now(timezone(timedelta(hours=-6)))  # central Mexico, no DST since 2022


def now_block() -> str:
    n = _now()
    hour = n.strftime("%I:%M").lstrip("0")
    ampm = "de la mañana" if n.hour < 12 else ("de la tarde" if n.hour < 19 else "de la noche")
    return (
        "\n\n[CONTEXTO ACTUAL]\n"
        f"Para el usuario es {_DAYS[n.weekday()]} {n.day} de {_MONTHS[n.month - 1]} de {n.year}, "
        f"{hour} {ampm}. Si te preguntan por el clima u otro dato actual que no sabes, puedes "
        "consultarlo con tu herramienta investigar (sin decir que lo buscaste)."
    )


# Opening styles, picked at random each call so the greeting never sounds canned.
_GREETING_STYLES = [
    "cálido y breve, como quien se alegra de ver a alguien",
    "con energía y naturalidad",
    "mencionando el día de la semana con naturalidad (inicio de semana, mitad de semana, fin de semana)",
    "sereno y profesional",
    "cercano y directo",
    "agradeciendo que se haya conectado a esta hora",
]


def greeting_cue() -> str:
    """Instruction for the first turn: greet for the user's local time of day, in a varied way."""
    import random

    n = _now()
    h = n.hour
    if h < 6:
        part, es, en = "madrugada", "buenas noches (es de madrugada; puedes comentar que es muy temprano o muy tarde)", "good evening / you're up early"
    elif h < 12:
        part, es, en = "mañana", "buenos días", "good morning"
    elif h < 19:
        part, es, en = "tarde", "buenas tardes", "good afternoon"
    else:
        part, es, en = "noche", "buenas noches", "good evening"
    style = random.choice(_GREETING_STYLES)
    return (
        f"[La videollamada acaba de comenzar. Para el usuario es {_DAYS[n.weekday()]}, "
        f"{n.strftime('%I:%M').lstrip('0')} de la {part}. Saluda acorde a la hora "
        f"(en español: «{es}»; en inglés: «{en}»), en el idioma de la llamada. "
        f"Tono del saludo de hoy: {style}. Varía tus palabras: no uses una fórmula fija "
        "ni repitas saludos de llamadas anteriores. Tu turno completo: el saludo de la hora, "
        "después haz EXACTAMENTE lo que pide tu [INICIO DE LA LLAMADA] (presentarte, su pregunta). "
        "Máximo tres frases, una sola pregunta (la de tu [INICIO]); no describas el clima ni el lugar.]"
    )
