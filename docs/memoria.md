# Memoria de los avatares: diseño inspirado en el cerebro

Objetivo: que cada avatar **recuerde lo importante, retome temas pendientes y olvide lo irrelevante**,
100 % local y sin que la llamada pierda fluidez (< 50 ms extra por turno).

## 1. Del cerebro al sistema

| Cerebro | En el sistema | Dónde vive | Duración |
|---|---|---|---|
| Memoria sensorial | Audio, video y señales de cámara (sonrisa, asentir) | RAM del pipeline | 2 s, nunca se guarda |
| Memoria de trabajo | Ventana de contexto del LLM: últimos turnos + resumen rodante + recuerdos recuperados | Prompt | Lo que dura la llamada |
| Atención | **Filtro de saliencia**: decide qué vale la pena codificar | Runtime, en vivo | — |
| Hipocampo | **Índice de episodios**: cada llamada es un episodio con enlaces a los hechos que generó | SQLite + vectores | Largo plazo |
| Corteza (semántica) | **Hechos sobre el usuario**: sujeto · atributo · valor, con confianza y fuente | SQLite + vectores | Largo plazo, con olvido |
| Episódica | **Resumen de cada llamada**: fecha, temas, emoción, frases clave, temas abiertos | SQLite | Largo plazo |
| Ganglios basales / cerebelo (procedimental) | **Cómo trabajar con este usuario**: preferencias, nivel, errores recurrentes, planes en curso | SQLite | Largo plazo, se refuerza con uso |
| Amígdala | **Etiqueta emocional** (valencia, intensidad) que refuerza la fijación y marca temas sensibles | Campo en episodios y hechos | — |
| Sueño | **Consolidación offline** al colgar, cuando la GPU está libre | Tarea en segundo plano | Minutos |
| LTP / debilitamiento | **Fuerza y estabilidad** de cada recuerdo: se refuerza al repetirse y decae con el tiempo | Fórmula (sección 4) | — |
| Recuerdo reconstructivo | El LLM recibe recuerdos con su confianza y los **reformula**; si duda, pregunta | Prompt | — |

```mermaid
flowchart LR
  S[Sensorial\naudio · video · gestos] --> A{Atención\nsaliencia}
  A -->|relevante| W[Memoria de trabajo\ncontexto del LLM]
  A -->|ruido| X[(se descarta)]
  W -->|al colgar| C[Consolidación\n'sueño' offline]
  C --> E[(Episódica\nllamadas)]
  C --> F[(Semántica\nhechos)]
  C --> P[(Procedimental\ncómo trabajar contigo)]
  C --> T[(Temas abiertos)]
  E & F & P & T -->|recuperación por pistas| W
  F -.decae si no se usa.-> Z[(Archivo)]
```

## 2. Las tres etapas

### Codificación (durante la llamada, barata)
Un filtro de saliencia puntúa cada turno del usuario de 0 a 1 sin llamar al LLM:

- **Orden explícita**: "recuerda que…", "no olvides…" → 1.0 y se guarda al instante.
- **Dato personal o meta**: nombres, familia, trabajo, objetivos, fechas, compromisos ("el lunes empiezo").
- **Emoción**: texto con carga emocional o señal de cámara (sonrisa marcada, ceño) → sube la puntuación.
- **Novedad**: no coincide con un hecho ya conocido.
- **Repetición**: el tema ya salió en otras llamadas.

Lo que pasa el umbral se marca como **candidato**; nada se escribe aún en la memoria permanente
(salvo las órdenes explícitas). Así la llamada no se frena.

La memoria de trabajo tiene un presupuesto fijo (~6 000 tokens con el modelo de 4B):
reglas y rol · ficha del usuario · recuerdos recuperados · resumen rodante · últimos 8–10 turnos.
Cuando se llena, los turnos viejos se comprimen en el resumen rodante.

### Consolidación (al colgar: el "sueño")
Con la GPU libre, el mismo LLM procesa la transcripción y los candidatos, con salida JSON validada:

1. **Episodio**: resumen de 3–5 frases, temas, tono emocional, frases textuales importantes.
2. **Hechos nuevos o actualizados** sobre el usuario, cada uno con confianza y episodio de origen.
3. **Procedimental**: preferencias ("prefiere ejemplos cortos"), nivel (inglés B1), errores recurrentes, avance del plan.
4. **Temas abiertos**: lo que quedó pendiente y el siguiente paso ("practicar entrevista por competencias").
5. **Reconsolidación**: si un hecho contradice a uno viejo, se actualiza y se guarda el historial;
   si se repite, se **refuerza** (LTP). Los duplicados se fusionan.

### Recuperación (reconstructiva)
- **Al iniciar la llamada** (sin coste en vivo): ficha del usuario (hechos más fuertes),
  resumen de la última llamada y 1–2 temas abiertos. Así puede decir
  "La vez pasada quedamos en preparar tu respuesta sobre liderazgo, ¿lo retomamos?".
- **En cada turno**: búsqueda híbrida (vectores + palabras clave) con la frase del usuario como pista,
  máximo 5 recuerdos, en ~20–30 ms en CPU.
- Los recuerdos entran al prompt como **posibles e imprecisos, con su confianza**. Si la confianza es baja,
  el avatar pregunta en lugar de afirmar ("¿era tu hermana la que se mudaba a Monterrey?").
  Nunca inventa un recuerdo que no está en la memoria.

## 3. Alcance y privacidad (decisión del usuario)

**Cada avatar es una entidad única y separada: no comparte nada de lo que sabe del usuario con otros avatares.**
Toda la memoria (episodios, hechos, procedimental, temas abiertos) se guarda con la clave `avatar_id`
y ninguna consulta cruza avatares. Si el usuario quiere que otro avatar sepa algo, se lo dice a ese avatar.

Los temas **sensibles** (salud, salud mental, finanzas, temas dolorosos) se marcan y el avatar no los saca
a colación sin que el usuario los traiga.
Control del usuario: en la llamada ("olvida eso", "¿qué recuerdas de mí?") y en el Estudio (pestaña Memoria por avatar:
ver, editar, borrar, exportar). Todo se queda en tu disco.

## 4. Fuerza y olvido (LTP simplificado)

Cada recuerdo tiene:
- **importancia** `I` (0–1), fijada al consolidar (saliencia + emoción),
- **estabilidad** `S` en días: empieza en 2 y **se duplica** cada vez que el recuerdo se repite o se confirma,
- **recuperabilidad** `R = exp(-días_desde_último_uso / S)`.

Puntuación de recuperación:
`score = 0.50·similitud + 0.20·R + 0.15·I + 0.15·intensidad_emocional`

Depuración nocturna: si `R < 0.05` e `I < 0.3`, pasa al **archivo** (no se borra; sigue siendo buscable si se pide).
Así lo que se repite se vuelve casi permanente y lo trivial se desvanece, como en el cerebro.

## 5. Datos (SQLite + sqlite-vec, en un volumen de Docker)

- `episodes`: id, avatar, fecha, resumen, temas, valencia, intensidad, embedding
- `facts`: id, ámbito, avatar, sujeto, atributo, valor, confianza, I, S, último_uso, episodio_origen, sensible, embedding, historial
- `procedures`: id, avatar, tipo (preferencia, nivel, error_recurrente, plan), contenido, progreso, S, último_uso
- `threads`: id, avatar, tema, estado (abierto / resuelto), siguiente_paso, creado, último_uso
- `candidates`: turnos marcados durante la llamada, pendientes de consolidar

Embeddings: `intfloat/multilingual-e5-small` (MIT, 118 M, CPU, español e inglés). Sin coste de VRAM en llamada.

## 6. Ejemplos por rol

- **Profesora de inglés**: procedimental = nivel CEFR, errores recurrentes ("olvida el -s de tercera persona"),
  plan de estudio y avance; abre la llamada repasando un error de la última vez.
- **Entrevistadora**: episodio = desempeño por competencia; tema abierto = "respuesta débil en liderazgo";
  en la siguiente llamada sube la dificultad.
- **Coach**: hechos = objetivo, lesiones, equipo; procedimental = rutina actual; tema abierto = reto de la semana.
- **Acompañante emocional**: todo sensible y privado; recuerda lo que ayudó ("la respiración 4-7-8 te funcionó").

## 7. Entregas

| Entrega | Contenido | Resultado visible |
|---|---|---|
| **M1** | Episodios + consolidación al colgar + resumen al iniciar + temas abiertos | "La vez pasada hablamos de…" |
| **M2** | Hechos semánticos + saliencia en vivo + recuperación por turno + "recuerda / olvida" | Recuerda datos tuyos a mitad de llamada |
| **M3** | Procedimental + fuerza/olvido + pestaña Memoria en el Estudio | Se adapta a ti y puedes ver o borrar lo que sabe |

## 8. Estado de implementación (2026-12-05)

- **M1, M2 y M3 implementadas** en `runtime/app/memory.py`.
- M2: tabla `facts`; "recuerda que… / olvida eso" en vivo; hechos extraídos al colgar; bloque de hechos
  reconstruido en cada turno.
- M3: tabla `procedures` (nivel, preferencia, error_recurrente, plan + avance), extraída al colgar en una
  **segunda pasada dedicada** (el modelo de 4B mezclaba tipos al hacerlo todo en una sola);
  fuerza `S` que se duplica al repetirse, `R = exp(-días/S)`, archivo automático si `R < 0.05` e `I < 0.3`;
  marca de tema sensible (modelo + lista de palabras de respaldo); pestaña **Memoria** en el Estudio
  (ver, editar, olvidar, exportar JSON, borrar todo).
- Diferencia con el diseño: la relevancia por turno usa **coincidencia de palabras clave**, no vectores
  (sin embeddings todavía): `score = 0.45·relevancia + 0.25·R + 0.30·I`. Los vectores quedan para
  cuando haya muchos recuerdos por avatar.
- La salida JSON de Ollama a veces se atasca en espacios en blanco: tope de 1500 tokens y reintento con
  otra temperatura/semilla.
