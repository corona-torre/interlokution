# Perfiles de avatar (formato YAML)

Cada avatar es un archivo `profiles/<id>.yaml`. El runtime los valida al cargar la lista de contactos (al refrescar la página); un perfil inválido se omite y el motivo aparece en `docker compose logs runtime`. El Estudio (`/studio.html`) escribe estos mismos archivos y guarda una copia de cada versión en `profiles/.history/`.

## Cómo se convierte un perfil en el comportamiento del avatar

```mermaid
flowchart LR
    Y["profiles/&lt;id&gt;.yaml"] --> V["Validación<br/>(id, idiomas, voces, política de identidad)"]
    V --> P["Prompt de sistema:<br/>identidad + rol + contexto + tácticas +<br/>personalidad + estilo + nunca + objetivo + idioma + límites"]
    M["Memoria relevante"] --> P
    C["Señales de cámara"] --> P
    H["Fecha y hora"] --> P
    P --> L["LLM"]
    Y --> T["Voz natural diseñada<br/>(o Kokoro/Piper por idioma)"]
    Y --> R["Ritmo de turnos (VAD/Smart Turn)"]
    Y --> F["Rostro (avatar)"]
```

## Campos

| Campo | Obligatorio | Descripción |
| --- | --- | --- |
| `id` | sí | Identificador: minúsculas, dígitos y guiones, 2–41 caracteres. Debe coincidir con el nombre del archivo. |
| `display_name` | sí | Nombre en la lista de contactos. Convención: `Nombre · Rol` (lo que va después de `·` se muestra como rol). |
| `template` | no | Plantilla del Estudio de la que partió: `english_teacher`, `coach`, `wellbeing`, `interviewer`, `manager_trainer`, `technical_expert`, `public_office`, `conversation`, `custom`. |
| `identity.name` | sí | **Un solo nombre de pila ficticio** (no se aceptan nombres con apellido). |
| `identity.age`, `identity.gender`, `identity.origin` | no | Contexto del personaje (`gender`: `female` / `male`). |
| `role` | sí | Quién es, su trayectoria, qué domina y su misión. Escríbelo en segunda persona ("Eres…"). |
| `context` | no | Banco de conocimiento: datos, casos, programas, rúbricas. El avatar lo usa "una pieza a la vez". Pon aquí referencias verificadas para reducir invenciones. |
| `tactics` | no | Lista de cómo actúa: diagnóstico, cómo corrige, cómo usa escenarios, qué hace si el usuario se frustra. |
| `scope` | no | `role` (por defecto: se limita a su rol y reconduce lo demás) o `general` (conversación libre). |
| `personality` | no | Sliders 0–1: `warmth`, `directness`, `formality`, `humor`, `patience`, `verbosity`. ≤0.35 = bajo, ≥0.65 = alto, en medio = equilibrado. |
| `style_notes` | no | Estilo de habla (frases cortas, cómo dice cifras o siglas, tono). |
| `never` | no | Lo que nunca debe hacer. Muy eficaz con modelos pequeños. |
| `languages.default` | sí | `es-MX` o `en`. |
| `languages.allowed` | sí | Subconjunto de `[es-MX, en]`. Cada idioma permitido necesita su voz. |
| `stt_language` | no | `auto` (detecta), `es` o `en`. Fijarlo mejora la precisión si el avatar es de un solo idioma. |
| `voice.designed` | no (recomendado) | Voz natural: `{id, description}`. `id` = nombre del clip en `data/voices/` (por defecto el id del perfil); `description` = cómo suena (edad, origen, timbre, ritmo, personalidad). Una sola voz para español e inglés. Se crea en el Estudio. Ver [voz natural](voces-qwen3tts.md). |
| `voice.es` / `voice.en` | según idiomas | `{engine, id, speed}`: voz de respaldo (y la única si no hay `designed`). Ver voces abajo. `speed` 0.8–1.2 recomendado. |
| `session.greeting_hint` | sí | Cómo saluda (y qué hace si ya hubo sesiones). |
| `session.objective` | no | Estructura de la sesión: primera llamada, siguientes, cierre. |
| `session.turn_pace` | no | `agil` (0.4–2 s de silencio), `normal` (0.8–3 s), `pausado` (1.5–5 s): cuánto espera antes de responder. También ajusta cuándo te rescata si te quedas callado (8 / 10 / 14 s). |
| `session.turn_close` | no | Cómo termina sus turnos (p. ej. "con una pregunta que obligue a razonar"). |
| `camera.perception` | no | `true` para usar las señales de la cámara. |
| `look.prompt` | no | Descripción del rostro (la usa el generador del Estudio). |
| `look.image` | no | Ruta de la foto relativa a `data/faces/` (p. ej. `coach-ventas/laura.png`). Sin imagen: solo voz. |

## Voces disponibles

| Motor | Idioma | Voces |
| --- | --- | --- |
| `kokoro` | inglés EE. UU. (mujer) | `af_alloy`, `af_aoede`, `af_bella`, `af_heart`, `af_jessica`, `af_kore`, `af_nicole`, `af_nova`, `af_river`, `af_sarah`, `af_sky` |
| `kokoro` | inglés EE. UU. (hombre) | `am_adam`, `am_echo`, `am_eric`, `am_fenrir`, `am_liam`, `am_michael`, `am_onyx`, `am_puck`, `am_santa` |
| `kokoro` | inglés británico | `bf_alice`, `bf_emma`, `bf_isabella`, `bf_lily`, `bm_daniel`, `bm_fable`, `bm_george`, `bm_lewis` |
| `kokoro` | español | `ef_dora` (mujer), `em_alex`, `em_santa` (hombre) |
| `piper` | español de México | `es_MX-claude-high`, `es_MX-ald-medium` |

Estas son las voces de **respaldo**. La voz principal recomendada es la **voz natural diseñada** (`voice.designed`), que se crea describiéndola en el Estudio. Las voces se prueban en el Estudio (botón de vista previa). No se clonan voces de personas.

## Política de identidad

El runtime rechaza perfiles con frases que suplanten a una persona con nombre y apellido, por ejemplo: "actúa como Nombre Apellido", "imita a…", "soy Nombre Apellido", "you are Name Surname". Describe el **cargo** (responsabilidades, habilidades, estilo), no a una persona. Usa empresas y rostros ficticios.

## Buenas prácticas (modelo de 4B)

- **Estructura antes que cantidad**: un objetivo de sesión claro (diagnóstico → concepto → práctica → retroalimentación → tarea) vale más que páginas de teoría.
- **Datos verificados en `context`** cuando el dominio tiene cifras o referencias (leyes, normas): marca cuáles puede citar y pide que diga "no estoy seguro" en lo demás; esa frase activa la búsqueda web.
- **Errores observados → `never`**: si en una prueba hace algo mal (preguntas de terapeuta, inventar artículos), añádelo como regla.
- **Voz**: `style_notes` con "frases cortas, una idea a la vez, nada de listas dichas en voz alta".
- **Pruébalo**: una llamada corta con los casos difíciles de tu dominio (pedirle algo ilícito, preguntarle un dato que no sabe, despedirte).

## Ejemplo completo

Ver los perfiles incluidos en `profiles/`: `english-teacher.yaml` (Claire), `sobrecargo-instructor.yaml` (Miguel), `profesor-fiscal.yaml` (Arturo), `coach-social.yaml` (Ernesto).
