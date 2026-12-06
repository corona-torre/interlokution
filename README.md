# Interlokution

**Videollamadas en tiempo real con avatares de IA hiperrealistas para entrenar habilidades: 100 % local, privado y sin costo por uso.**

Hablas por micrófono (y opcionalmente cámara) con un personaje animado que te escucha, piensa, responde con voz y mueve la cara sincronizada con lo que dice. Cada avatar tiene un rol de entrenamiento (profesora de inglés, entrevistas de trabajo, instructor de sobrecargos, profesor de derecho fiscal, coach de habilidades sociales…), recuerda tus sesiones anteriores y se adapta a tu progreso. Todo corre en tu PC con una sola tarjeta de video de consumo: tus conversaciones, tu voz y tu imagen nunca salen de tu equipo.

> Español de México e inglés. Probado en Windows 11 + Docker Desktop (WSL2) con una RTX 4070 de 12 GB.

---

## Contenido

1. [Qué puedes hacer](#1-qué-puedes-hacer)
2. [Cómo funciona (visión general)](#2-cómo-funciona-visión-general)
3. [Flujo de una llamada](#3-flujo-de-una-llamada)
4. [Tecnologías: qué es cada una y para qué se usa](#4-tecnologías-qué-es-cada-una-y-para-qué-se-usa)
5. [Requisitos: mínimo, recomendado y óptimo](#5-requisitos-mínimo-recomendado-y-óptimo)
6. [Instalación paso a paso](#6-instalación-paso-a-paso)
7. [Uso](#7-uso)
8. [Crear tu propio avatar](#8-crear-tu-propio-avatar)
9. [Memoria de los avatares](#9-memoria-de-los-avatares)
10. [Cámara y percepción](#10-cámara-y-percepción)
11. [Búsqueda web](#11-búsqueda-web)
12. [Comportamiento conversacional (guardas)](#12-comportamiento-conversacional-guardas)
13. [Rendimiento y uso de la tarjeta de video](#13-rendimiento-y-uso-de-la-tarjeta-de-video)
14. [Configuración (`.env` y variables)](#14-configuración-env-y-variables)
15. [Estructura del repositorio](#15-estructura-del-repositorio)
16. [Privacidad, ética e identidad](#16-privacidad-ética-e-identidad)
17. [Solución de problemas](#17-solución-de-problemas)
18. [Limitaciones conocidas y hoja de ruta](#18-limitaciones-conocidas-y-hoja-de-ruta)
19. [Licencias](#19-licencias)

Documentación adicional: [perfiles (formato YAML)](docs/perfiles.md) · [API HTTP](docs/api.md) · [diseño de la memoria](docs/memoria.md) · [voz natural (Qwen3-TTS)](docs/voces-qwen3tts.md).

---

## 1. Qué puedes hacer

| Función | Descripción |
| --- | --- |
| **Videollamada con avatar animado** | Rostro fotorrealista a 25 fps con labios sincronizados, parpadeo y movimiento natural de cabeza (FlashHead Lite), afinado con restauración facial (GFPGAN). |
| **Voz natural y única por avatar** | Cada avatar tiene su propia voz diseñada a partir de una descripción (edad, origen, timbre, personalidad) con Qwen3-TTS; la misma voz habla español e inglés. Si el servicio de voz no está disponible, habla con Kokoro/Piper. Por defecto se usa la voz rápida (Kokoro/Piper) para dejar margen en la tarjeta de 12 GB; un botón en la llamada activa la voz natural. |
| **Conversación por voz natural** | Detecta cuándo terminaste de hablar, te puede interrumpir y tú a él (*barge-in*), cambia solo entre español e inglés. |
| **Avatares de rol para entrenar** | Cada avatar es un perfil con identidad ficticia, conocimientos, método de enseñanza, tácticas, límites y estilo. |
| **Estudio web** | Crea y edita avatares desde el navegador con plantillas, diseña su voz describiéndola, prueba voces y genera rostros ficticios con IA. |
| **Memoria a largo plazo** | Recuerda llamadas anteriores, datos que le contaste, tu nivel, tus errores recurrentes y el plan de trabajo. Con curva de olvido y control total: ver, editar, olvidar, exportar. |
| **Retomar o empezar de cero** | Antes de llamar eliges si continúa donde se quedaron o si la llamada empieza sin usar la memoria. |
| **Búsqueda web local** | Si el avatar no sabe algo actual, busca en internet (metabuscador local) y responde con la información. |
| **Percepción por cámara** | Detecta en tu navegador sonrisa, ceño fruncido, asentir, negar, bostezos y mirada; el avatar lo usa con tacto y al cerrar te da retroalimentación de presencia. No se envía video. |
| **Interfaz tipo Meet** | Lista de contactos, precarga del avatar mientras eliges, cronómetro, subtítulos (apagados por defecto), transcripción, panel de latencias, controles de micrófono, cámara y dispositivos. |
| **Control por voz** | "Más despacio" / "más rápido" ajusta la voz; "ya puedes colgar", "adiós" o "seguimos mañana" terminan la llamada tras la despedida; "olvida eso" borra un dato de la memoria. |

### Avatares incluidos (ejemplos)

| Avatar | Rol | Idiomas |
| --- | --- | --- |
| **Claire** | Profesora de inglés: conversación y pronunciación (A1–C2), corrección, role-plays. | es-MX / en |
| **Miguel** | Instructor de sobrecargos de aviación privada y ejecutiva: seguridad, CRM, hospitalidad VIP, inglés aeronáutico, entrevistas. | es-MX / en |
| **Arturo** | Profesor de Derecho Fiscal Mexicano: interpretación de leyes, cálculo, riesgos, planeación lícita y defensa. | es-MX |
| **Ernesto** | Coach de habilidades sociales: iniciativa con desconocidos, conversación, improvisación, humor, asertividad y retos de campo (no es terapia). | es-MX |

Las fotos de los avatares no se incluyen en el repositorio (ver [§16](#16-privacidad-ética-e-identidad)): genera las tuyas en el Estudio o usa imágenes ficticias propias.

---

## 2. Cómo funciona (visión general)

Todo son contenedores Docker en una sola máquina. El navegador se conecta por WebRTC; el resto de la comunicación es interna.

```mermaid
flowchart LR
    subgraph PC["Tu PC (Docker Desktop / WSL2)"]
        direction LR
        WEB["web<br/>nginx + UI"]
        RT["runtime<br/>Pipecat: VAD, turnos,<br/>Whisper, guardas,<br/>memoria, TTS"]
        LLM["llm<br/>Ollama<br/>Qwen3 4B"]
        AV["avatar<br/>FlashHead Lite<br/>+ GFPGAN"]
        TTS["tts<br/>Qwen3-TTS<br/>(voz natural)"]
        SR["search<br/>SearXNG"]
        TURN["turn<br/>coturn"]
        FG["forge<br/>FLUX.1-schnell<br/>(rostros)"]
        DB[("data/<br/>memory.db<br/>faces/ · voices/")]
        PR[("profiles/<br/>*.yaml")]
        VOL[("volumen<br/>avatar-models")]
    end
    B["Navegador<br/>Chrome / Edge<br/>+ MediaPipe"]
    NET(("Internet<br/>(solo búsquedas)"))

    B -- "HTTP :8080" --> WEB
    WEB -- "/api" --> RT
    B <-- "WebRTC audio+video<br/>(vía TURN local)" --> TURN
    TURN <--> RT
    RT -- "OpenAI API" --> LLM
    RT <-- "WebSocket<br/>audio → frames" --> AV
    RT -- "texto → audio" --> TTS
    TTS --- DB
    TTS --- VOL
    RT -- "consultas" --> SR
    SR --> NET
    RT --- DB
    RT --- PR
    FG --- DB
    LLM --- VOL
    AV --- VOL
    RT --- VOL
    FG --- VOL
```

| Servicio | Qué hace | Puerto expuesto | GPU |
| --- | --- | --- | --- |
| `web` | Interfaz (llamada y Estudio) servida por nginx; reenvía `/api` al runtime. | **8080** (abre http://localhost:8080) | No |
| `runtime` | Cerebro de la llamada: WebRTC, detección de voz y turnos, transcripción, prompt, guardas, memoria, voz sintética, puente con el avatar, API. | 7860 (depuración) | Sí (Whisper) |
| `llm` | Servidor de modelo de lenguaje (Ollama). Se descarga el modelo la primera vez con `llm-pull`. | interno | Sí |
| `avatar` | Genera la cara animada a partir del audio de la voz, en bloques de 24 cuadros. Se carga al abrir la página y se descarga tras 10 min sin uso. | interno | Sí |
| `tts` | Voz natural: Qwen3-TTS con una voz diseñada por avatar (`data/voices/`). Se carga después del avatar y se descarga tras 10 min sin uso. Diseña voces nuevas desde el Estudio. | interno | Sí (~1.8 GB) |
| `search` | Metabuscador local (SearXNG) para las búsquedas del avatar. | interno | No |
| `turn` | Relevo WebRTC local para que el navegador de Windows llegue a los contenedores. | 3478 | No |
| `forge` | Genera retratos ficticios con FLUX.1-schnell desde el Estudio. Libera la GPU cuando no trabaja. | interno | Sí (solo al generar) |

---

## 3. Flujo de una llamada

### 3.1 De que hablas a que el avatar responde

```mermaid
sequenceDiagram
    autonumber
    actor U as Tú (navegador)
    participant RT as runtime (Pipecat)
    participant W as Whisper
    participant L as LLM (Ollama)
    participant G as Guardas
    participant T as Voz (Qwen3-TTS · respaldo Kokoro/Piper)
    participant A as avatar (FlashHead)

    U->>RT: audio del micrófono (WebRTC)
    RT->>RT: Silero VAD detecta voz · Smart Turn decide fin de turno
    RT->>W: audio del turno
    W-->>RT: texto ("¿Puedo deducir mi computadora?")
    RT->>RT: arma el prompt: perfil + memoria relevante + señales de cámara + hora + notas
    RT->>L: contexto de la conversación
    L-->>G: respuesta en streaming (frase por frase)
    G->>G: ¿no sabe? → busca en web · ¿repite? → descarta · nombre propio mal usado → corrige
    G->>T: frases limpias
    T-->>A: audio 16 kHz
    A-->>RT: 24 cuadros JPEG por bloque (~0.96 s)
    RT-->>U: video + audio sincronizados (WebRTC)
    Note over U,RT: Si hablas mientras responde, se interrumpe (barge-in) y escucha.
```

### 3.2 Ciclo de vida completo

```mermaid
flowchart TD
    O["Abres la página"] --> P["Precarga: el avatar se carga en la GPU<br/>y después la voz natural, mientras eliges contacto"]
    P --> C["Eliges contacto:<br/>Retomar llamada / Empezar de cero"]
    C --> R["Llamar: suena (tono mexicano) + cronómetro"]
    R --> S{"¿Video del avatar listo<br/>y saludo generado?"}
    S -- no --> R
    S -- sí --> X["Contesta: saluda usando lo que recuerda"]
    X --> Y["Conversación<br/>(voz, cámara, búsqueda, guardas)"]
    Y --> H{"¿Te despides o pides colgar?"}
    H -- no --> Y
    H -- sí --> Z["Se despide en 1–2 frases<br/>y cuelga solo"]
    Z --> M["Consolidación de memoria en segundo plano ('sueño'):<br/>resumen, temas pendientes, datos, nivel, errores, plan"]
    M --> N["Próxima llamada: lo retoma"]
```

---

## 4. Tecnologías: qué es cada una y para qué se usa

### Inteligencia artificial (modelos)

| Tecnología | Qué es | Para qué se usa aquí | Dónde corre |
| --- | --- | --- | --- |
| **Qwen3 4B Instruct** (vía Ollama) | Modelo de lenguaje abierto de 4 mil millones de parámetros, cuantizado. | Piensa y redacta las respuestas del avatar; también resume y extrae la memoria al colgar. | GPU (~3–4 GB) |
| **Whisper large-v3-turbo** (faster-whisper, CTranslate2 int8) | Reconocimiento de voz multilingüe de OpenAI, versión rápida. | Convierte tu voz a texto en español o inglés. | GPU |
| **Silero VAD** | Detector de actividad de voz muy ligero. | Sabe cuándo estás hablando y cuándo hay silencio. | CPU |
| **Smart Turn v3** | Modelo que analiza la entonación para saber si terminaste tu idea. | Evita que el avatar te interrumpa en una pausa a media frase. | CPU |
| **Qwen3-TTS** 0.6B Base + 1.7B VoiceDesign (Alibaba) | Síntesis de voz neuronal multilingüe que imita una voz de referencia y puede crear voces desde una descripción. | Voz natural del avatar (una voz diseñada por avatar, en español e inglés). Acelerada con caché estática y CUDA graphs (`tts/fastqwen.py`): ~3× tiempo real. | GPU (~1.8 GB; el diseño ~4.5 GB solo al crear una voz) |
| **Kokoro 82M** | Síntesis de voz (TTS) neuronal ligera, voces en inglés y español. | Voz de respaldo (si la voz natural no está disponible). Corre en CPU. | CPU |
| **Piper** (`es_MX-claude-high`) | TTS rápido con voz de México. | Voz de respaldo alternativa en español mexicano. | CPU |
| **SoulX-FlashHead Lite 1.3B** | Modelo de difusión que anima una foto con audio (cabeza parlante) en tiempo real. | La cara del avatar: labios, ojos, cabeza, 25 fps a 512×512. | GPU (~5.6 GB) |
| **wav2vec2-base-960h** | Codificador de audio de Meta. | Lo usa FlashHead para entender el audio que debe animar. | GPU |
| **GFPGAN v1.4** | Restauración facial. | Afina ojos, dientes y piel del video (cada 2–3 cuadros, interpolando el detalle). | GPU (bf16) |
| **RetinaFace** (facexlib) | Detector de rostros con puntos faciales. | Alinea la cara para la restauración. | GPU |
| **MediaPipe Face Landmarker** | Malla facial y expresiones en el navegador (WebAssembly). | Percepción de cámara: sonrisa, ceño, mirada, asentir. | Tu navegador |
| **FLUX.1-schnell** | Generador de imágenes por difusión. | El Estudio crea retratos ficticios para nuevos avatares. | GPU (solo al generar) |

### Infraestructura y software

| Tecnología | Qué es | Para qué se usa aquí |
| --- | --- | --- |
| **Docker / Docker Compose** | Contenedores y orquestación. | Cada pieza aislada y reproducible; un solo comando arranca todo. |
| **NVIDIA Container Toolkit** | Acceso a la GPU desde contenedores. | Que el LLM, Whisper y el avatar usen la tarjeta. |
| **Pipecat 1.17** | Framework de Python para agentes de voz en tiempo real. | Tubería de la llamada: transporte, VAD, STT, LLM, TTS, interrupciones, métricas. |
| **WebRTC** (aiortc / SmallWebRTC) | Estándar de audio y video en tiempo real del navegador. | Transporte de la videollamada con baja latencia. |
| **coturn** | Servidor TURN. | Relevo local para que WebRTC funcione con la red de Docker Desktop. |
| **Ollama** | Servidor de LLMs locales con API compatible con OpenAI. | Sirve Qwen3; lo carga en la llamada y lo libera 10 min después. |
| **SearXNG** | Metabuscador libre que consulta buscadores públicos sin rastreo. | Búsquedas web del avatar. |
| **FastAPI / Uvicorn** | Framework web de Python. | API del runtime, del avatar, de la voz y del forge. |
| **SQLite** | Base de datos en un archivo. | Memoria de los avatares (`data/memory.db`). |
| **PyTorch 2.7 + CUDA 12.8, FlashAttention 2, torch.compile** | Cómputo en GPU y optimización. | Ejecutar FlashHead con la mayor velocidad posible. |
| **Vite + JavaScript (sin framework)** | Empaquetador y cliente web. | Interfaz de llamada y Estudio. |
| **nginx** | Servidor web. | Sirve la interfaz y hace de proxy de `/api`. |

---

## 5. Requisitos: mínimo, recomendado y óptimo

> "Probado" = medido en este proyecto. "Estimado" = deducido del uso de memoria medido, sin probar en ese hardware.

| | **Mínimo — solo voz** (estimado) | **Recomendado — videollamada** (probado) | **Óptimo** (estimado) |
| --- | --- | --- | --- |
| GPU | NVIDIA 8 GB VRAM (RTX 3060 Ti / 4060) | **NVIDIA 12 GB** (RTX 4070 / 3060 12 GB / 4070 Super) | NVIDIA 16–24 GB (RTX 4080 / 4090 / 5080 / 5090) |
| Qué obtienes | Conversación por voz con memoria y búsqueda; avatar mostrado como foto fija. | Todo: cara animada 25 fps con restauración facial. | Todo, con un LLM más grande (8B–14B: mejor razonamiento, menos errores), restauración en cada cuadro y avatar siempre cargado. |
| CPU | 6 núcleos | 8 núcleos modernos (Ryzen 7 / Core i7) | 8–16 núcleos |
| RAM | 16 GB | **32 GB** | 64 GB |
| Disco | ~15 GB | ~40 GB sin el forge; ~65 GB con forge y pruebas | SSD NVMe, 100 GB libres |
| Sistema | Windows 11 + Docker Desktop (WSL2) o Linux + Docker + NVIDIA Container Toolkit | Windows 11 + Docker Desktop (WSL2) | Linux nativo (menos sobrecarga) o Windows 11 |
| Navegador | Chrome o Edge recientes | Chrome o Edge | Chrome o Edge |

Notas:
- **Sin GPU NVIDIA no funciona**: Whisper, el LLM y el avatar necesitan CUDA. (AMD/Intel/Apple no están soportados en esta configuración.)
- **Modo solo voz**: crea el perfil sin `look.image`, o no arranques el servicio `avatar` (ver [§7.4](#74-modo-solo-voz)).
- En 12 GB, con video y voz natural, la llamada usa **~11.5 GB** (para que quepa, el contexto del LLM es de 8192 tokens y la tabla de texto de la voz vive en RAM); no conviene tener otras aplicaciones que usen la GPU (juegos, editores de video, otros modelos) durante la llamada.
- **Óptimo con 16 GB+**: cambia `LLM_MODEL` a `qwen3:8b` (o `qwen3:14b` con 24 GB) y `AVATAR_RESTORE_STRIDE=1`.
- En Windows, asigna suficiente memoria a WSL2 (`%UserProfile%\.wslconfig`, p. ej. `memory=20GB` o más con 32 GB de RAM).

---

## 6. Instalación paso a paso

### 6.1 Preparar el sistema (una vez)

1. **Controlador NVIDIA** reciente (Windows: el de GeForce/Studio; Linux: 550+).
2. **Docker**:
   - Windows: [Docker Desktop](https://www.docker.com/products/docker-desktop/) con backend **WSL2**. Recomendado: *Settings → Resources → Advanced → Disk image location* en un disco con espacio.
   - Linux: Docker Engine + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
3. **Comprueba la GPU dentro de Docker**:
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
   ```
   Debe mostrar tu tarjeta.

### 6.2 Configurar

```bash
git clone git@github.com:corona-torre/interlokution.git
cd interlokution
cp .env.example .env          # Windows: copy .env.example .env
```

Edita `.env`:
- `TURN_PASS` y `SEARXNG_SECRET`: pon valores aleatorios (`python -c "import secrets; print(secrets.token_hex(32))"`).
- `HF_TOKEN`: solo si usarás el generador de rostros (token de lectura de Hugging Face; acepta la licencia de FLUX.1-schnell en su página).

Crea el volumen donde vivirán los modelos (persistente; ni `docker compose down -v` lo borra):

```bash
docker volume create avatar-models
```

### 6.3 Descargar los pesos del avatar (FlashHead)

Los demás modelos se descargan solos; FlashHead se descarga una vez a mano (~15 GB):

```bash
docker compose build avatar
docker compose run --rm --entrypoint sh avatar -c "\
  huggingface-cli download Soul-AILab/SoulX-FlashHead-1_3B --local-dir /models/flashhead/SoulX-FlashHead-1_3B && \
  huggingface-cli download facebook/wav2vec2-base-960h --local-dir /models/flashhead/wav2vec2-base-960h"
```

GFPGAN y RetinaFace (~0.5 GB) se descargan solos la primera vez que arranca el avatar.

### 6.4 Arrancar

```bash
docker compose up -d --build
docker compose logs -f runtime     # primera vez: descarga Whisper, Kokoro y Piper
docker compose logs -f tts         # primera vez: descarga Qwen3-TTS 0.6B y compila la aceleración
```

| Qué se descarga solo | Tamaño aprox. |
| --- | --- |
| Qwen3 4B (Ollama, `llm-pull`) | 2.5 GB |
| Whisper large-v3-turbo | 1.6 GB |
| Kokoro + voces, Piper es_MX | 0.4 GB |
| Qwen3-TTS 0.6B Base (voz natural) | 2.5 GB |
| Qwen3-TTS 1.7B VoiceDesign (solo al crear una voz en el Estudio) | 4.5 GB |
| GFPGAN + RetinaFace | 0.5 GB |
| FLUX.1-schnell (solo si usas el forge) | ~12 GB |

La **primera** compilación del avatar (`torch.compile`) tarda 2–3 minutos y se guarda en caché; las siguientes cargas tardan ~50–100 s desde frío. La voz natural se carga después del avatar (~25–50 s).

Las voces diseñadas viven en `data/voices/<id>.wav` + `.json` (no se versionan). Para los perfiles incluidos, créalas en el **Estudio** (paso 6 · Voz → *Crear voz*; la descripción ya viene en cada perfil). Mientras no existan, el avatar habla con su voz Kokoro/Piper.

### 6.5 Imágenes de los avatares de ejemplo

Los perfiles incluidos esperan sus fotos en `data/faces/<id>/` (no se versionan). Opciones:
- En el **Estudio** (http://localhost:8080/studio.html) abre el perfil y genera un rostro ficticio con el forge.
- O copia una imagen ficticia propia (retrato de frente, cabeza y hombros) a la ruta de `look.image` del perfil, relativa a `data/faces/`.

Sin imagen, el avatar funciona en modo solo voz.

### 6.6 Actualizar

```bash
git pull
docker compose up -d --build
```

Tu memoria (`data/`) y tus perfiles se conservan.

---

## 7. Uso

### 7.1 Llamar

1. Abre **http://localhost:8080** en Chrome o Edge y permite el micrófono.
2. La lista de **Contactos** muestra los avatares. Abajo, un indicador: ámbar *Preparando el video…*, verde *Video listo*. El avatar empieza a cargarse en cuanto abres la página.
3. Haz clic en un contacto: aparece su ficha con **Retomar llamada / Empezar de cero** y lo que recuerda de ti.
4. Configura micrófono, cámara y altavoz con los botones sobre tu vista previa (⚙ abre los dispositivos).
5. **Llamar** (o doble clic en el contacto). Suena con tono de llamada y un cronómetro; contesta cuando su video y su saludo están listos.
6. Atajo: `http://localhost:8080/#<id-del-perfil>` abre ese contacto ya seleccionado.

### 7.2 Durante la llamada

| Control | Qué hace |
| --- | --- |
| 🎤 Micrófono | Silencia / activa (rojo = silenciado). |
| 📷 Cámara | Enciende / apaga tu cámara (rojo = apagada). Solo se analiza en tu equipo. |
| CC | Subtítulos de lo que dicen ambos. |
| 💬 Conversación | Panel con la transcripción y las latencias (STT, LLM, TTS, respuesta percibida). |
| ⚙ Dispositivos | Cambiar micrófono, cámara o altavoz sin colgar. |
| Colgar | Termina la llamada. |

Abajo a la izquierda ves el **tiempo de llamada** (cuenta desde que empieza a sonar).

**Por voz** puedes decir:
- "Más despacio" / "habla más rápido" → ajusta la velocidad de la voz.
- "Ya puedes colgar", "adiós", "hasta luego", "seguimos mañana", "me tengo que ir" → se despide y cuelga.
- "Olvida eso" / "no recuerdes lo de…" → borra ese dato de su memoria.
- "¿Eres una IA?" (en serio) → lo admite.

### 7.3 Estudio

**http://localhost:8080/studio.html**
- **Perfil**: crea o edita avatares con plantillas (profesor de idiomas, coach, bienestar, entrevistador, formador de gerentes, experto técnico, servicio público, conversación libre, personalizado), sliders de personalidad, voces con vista previa y generador de rostro.
- **Memoria**: ve y edita todo lo que el avatar sabe de ti (datos con su fuerza, procedimientos, temas pendientes, episodios, archivo), olvida elementos, exporta en JSON o borra todo.
- Cada guardado deja una copia en `profiles/.history/`.

### 7.4 Modo solo voz

Si tu GPU tiene menos de 12 GB o no quieres video:
```bash
docker compose up -d web runtime llm llm-pull turn search
```
y usa perfiles sin `look.image` (o se mostrará la foto fija mientras habla).

---

## 8. Crear tu propio avatar

La forma fácil es el **Estudio**. Si prefieres el archivo, cada avatar es un YAML en `profiles/` (se recarga al refrescar la página). Ejemplo mínimo:

```yaml
id: coach-ventas
display_name: Laura · Coach de Ventas
template: coach
identity: {name: Laura, age: 35, gender: female, origin: Monterrey, Nuevo León}
role: >
  Eres coach de ventas consultivas B2B con 12 años de experiencia...
tactics:
  - Diagnostica antes de aconsejar...
never:
  - Prometer resultados garantizados.
languages: {default: es-MX, allowed: [es-MX]}
stt_language: es
voice:
  es: {engine: kokoro, id: ef_dora, speed: 1}
session:
  greeting_hint: Saluda y pregúntale qué quiere mejorar.
  objective: Sesión de práctica de 30 minutos con role-play de una llamada de ventas.
  turn_pace: normal
camera: {perception: true}
look:
  image: coach-ventas/laura.png
```

Referencia completa de campos, plantillas, voces y buenas prácticas: **[docs/perfiles.md](docs/perfiles.md)**.

Consejos que funcionan con un modelo pequeño (4B):
- Pon datos concretos y verificados en `context` (el modelo inventa menos si tiene la referencia a la mano).
- Escribe en `never` los errores que observes (p. ej. "inventar artículos de ley").
- Un objetivo de sesión con estructura (diagnóstico → práctica → retroalimentación → tarea).

---

## 9. Memoria de los avatares

Inspirada en cómo funciona la memoria humana. Diseño completo en [docs/memoria.md](docs/memoria.md).

```mermaid
flowchart LR
    subgraph Llamada
        A["Conversación"] --> B["Comandos en vivo<br/>('olvida eso')"]
    end
    A -- "al colgar" --> C["Episodio guardado<br/>(transcripción + presencia)"]
    C --> D["Consolidación con el LLM ('sueño')"]
    D --> E["Resumen y dónde se quedaron"]
    D --> F["Temas pendientes"]
    D --> G["Datos sobre ti<br/>(semánticos, sensibles marcados)"]
    D --> H["Procedimientos:<br/>nivel, preferencias,<br/>errores recurrentes, plan"]
    G & H --> I["Fuerza R = e^(-días/S)<br/>S se duplica al reforzarse"]
    I --> J{"R < 0.05 y poca importancia"}
    J -- sí --> K["Archivo (se puede recuperar)"]
    E & F & G & H --> L["Próxima llamada:<br/>se elige lo relevante a lo que dices"]
```

- Se guarda en `data/memory.db` (SQLite) en tu disco. Nada se envía fuera.
- **Retomar** usa todo lo relevante; **Empezar de cero** hace la llamada sin cargar nada de la memoria (no la borra: la siguiente llamada con *Retomar* la vuelve a usar).
- Llamadas muy cortas no se guardan.
- Todo es editable y exportable desde el Estudio o la API.

---

## 10. Cámara y percepción

```mermaid
flowchart LR
    CAM["Tu cámara"] --> MP["MediaPipe en el navegador<br/>(malla facial, 52 expresiones)"]
    MP --> SIG["Señales cada 2 s:<br/>presente, sonrisa, ceño, ojos,<br/>mirada fuera, asentir, negar, bostezo"]
    SIG -- "solo números" --> RT["runtime"]
    RT --> P1["Nota en el prompt del turno<br/>('frunce el ceño': pregunta si quedó claro)"]
    RT --> P2["Totales de la llamada →<br/>retroalimentación de presencia al cerrar"]
    RT --> P3["Resumen de presencia →<br/>memoria (patrones como 'desvía la mirada al responder')"]
```

- **El video no sale de tu navegador**; solo viajan unas cifras.
- Las señales son indicios, no diagnósticos: el avatar pregunta en vez de afirmar emociones.
- Se activa por perfil (`camera.perception: true`) y solo si enciendes tu cámara.

---

## 11. Búsqueda web

Cuando el avatar dice que no sabe algo (o el dato es posterior a su entrenamiento), el runtime:
1. Retiene esa frase, dice una muletilla natural ("Déjame revisarlo…").
2. Redacta una consulta, la manda a SearXNG (local), que consulta buscadores públicos.
3. Le entrega los resultados al LLM, que responde con ellos (~2–3 s en total).

Solo las palabras de la búsqueda salen a internet; nunca tu voz, tu nombre ni la conversación.

---

## 12. Comportamiento conversacional (guardas)

Un modelo de 4B se equivoca de formas predecibles; estas piezas lo corrigen en tiempo real:

| Guarda | Problema que evita |
| --- | --- |
| **Detector de repetición** | Si el avatar va a decir una frase casi idéntica a una que ya dijo, no se pronuncia y se le pide una pregunta nueva. |
| **Nota de dirección al final del contexto** | El modelo pequeño ignora instrucciones al inicio de un prompt largo; las notas del turno van al final. |
| **Aclaraciones y bucles** | Si el usuario dice "ya te respondí", el avatar recibe la lista de preguntas ya hechas. |
| **Colgar por voz** | Detecta despedidas y peticiones de terminar; la página cuelga cuando el avatar termina de hablar. |
| **Rescate de silencio** | Si te quedas callado, retoma con suavidad (nunca después de una despedida). |
| **Filtro de nombre propio** | Evita que el avatar te llame con su propio nombre ("Hasta mañana, Miguel" dicho por Miguel). |
| **Velocidad de voz** | "Más despacio" ajusta el TTS al instante. |
| **Política de identidad** | Rechaza perfiles que suplanten a personas reales; el avatar admite ser IA si se le pregunta en serio. |

---

## 13. Rendimiento y uso de la tarjeta de video

Medido con RTX 4070 12 GB, 32 GB RAM, Windows 11 + WSL2:

| Métrica | Valor |
| --- | --- |
| VRAM en llamada con video y voz natural | ~11.5 GB de 12.3 GB |
| Voz natural (Qwen3-TTS acelerado) | ~0.34× tiempo real con la GPU libre; ~0.75× durante la llamada (avatar + LLM a la vez) |
| Crear una voz nueva (Estudio) | ~30–50 s |
| Avatar: generación de un bloque (24 cuadros = 0.96 s de video) | ~0.79 s con restauración cada 3 cuadros |
| Restauración facial por rostro (GFPGAN bf16) | ~18 ms |
| Contestar con el avatar ya cargado | ~5–7 s (incluye 4.5 s de tono mínimo) |
| Contestar con todo cargado (página abierta antes de llamar) | ~5–10 s |
| Contestar en frío (avatar y voz descargados) | Suena hasta que todo está listo: ~90–110 s el video + ~25–50 s la voz natural. Contesta ya con video y su voz. |
| Respuesta con búsqueda web | ~2–3 s extra |
| Respuesta normal (fin de tu frase → inicio de su voz) | Se ve en el panel *Latencia*; objetivo < 1 s de procesamiento |

Cómo se comparte la GPU:

```mermaid
flowchart LR
    subgraph GPU["GPU 12 GB durante una llamada"]
        L["LLM Qwen3 4B<br/>~3–4 GB"]
        W["Whisper turbo int8<br/>~1.5 GB"]
        A["FlashHead Lite + GFPGAN<br/>~4.5 GB"]
        V["Voz natural Qwen3-TTS<br/>~1.8 GB"]
    end
    K["Kokoro/Piper (respaldo) → CPU"]
    F["FLUX (forge) → solo cuando generas;<br/>descarga el LLM mientras tanto"]
```

Ahorro de recursos fuera de la llamada:
- El LLM se libera 10 min después de su último uso (`OLLAMA_KEEP_ALIVE`).
- El avatar se descarga tras 10 min sin llamadas (`AVATAR_IDLE_UNLOAD_SECS`) y se vuelve a cargar al abrir la página.
- La voz natural igual (`TTS_IDLE_UNLOAD_SECS`); se carga **después** del avatar, que necesita ~5.6 GB libres para arrancar.
- La restauración ajusta sola cada cuántos cuadros se aplica para no pasarse del tiempo real.

---

## 14. Configuración (`.env` y variables)

### `.env`

| Variable | Por defecto | Descripción |
| --- | --- | --- |
| `LLM_MODEL` | `qwen3:4b-instruct` | Modelo de Ollama. Con más VRAM: `qwen3:8b`, `qwen3:14b`. |
| `ICE_MODE` | `turn` | `turn` (recomendado en Docker Desktop) o `direct`. |
| `TURN_USER` / `TURN_PASS` | `avatar` / — | Credenciales del relevo TURN local. |
| `SEARXNG_SECRET` | — | Clave interna de SearXNG (cualquier texto aleatorio largo). |
| `HF_TOKEN` | vacío | Token de lectura de Hugging Face (solo para el forge). |
| `MODELS_DIR` | — | Carpeta de respaldo de modelos en el host (opcional). |

### Variables avanzadas (en `docker-compose.yml`)

| Servicio | Variable | Por defecto | Descripción |
| --- | --- | --- | --- |
| llm | `OLLAMA_KEEP_ALIVE` | `10m` | Tiempo que el LLM queda cargado tras su último uso. |
| llm | `OLLAMA_CONTEXT_LENGTH` | `8192` | Ventana de contexto (el prompt del perfil ocupa ~3–5 k tokens; en llamadas muy largas Ollama descarta los turnos más viejos, nunca el prompt del sistema). Con 16 GB+ puedes subirla a 16384. |
| llm | `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Caché cuantizada: la mitad de VRAM. |
| runtime | `ONNX_PROVIDER` | `CPUExecutionProvider` | Kokoro en CPU para liberar la GPU. |
| runtime | `TTS_URL` | `http://tts:7890` | Servicio de voz natural; vacío = solo Kokoro/Piper. |
| tts | `TTS_IDLE_UNLOAD_SECS` | `600` | Descargar la voz natural tras N segundos sin uso. |
| tts | `TTS_MAX_GB` | `2.6` | Tope de memoria de video de la voz: si una frase lo pasaría, esa frase se dice con Kokoro en vez de desbordar la tarjeta (con desborde el LLM tardaba más de un minuto). |
| tts | `TTS_MODEL` / `TTS_DESIGN_MODEL` | 0.6B Base / 1.7B VoiceDesign | Modelos de Qwen3-TTS. |
| runtime | `WHISPER_MODEL` / `WHISPER_COMPUTE` | turbo / `int8_float16` | Modelo y precisión de Whisper. |
| runtime | `USER_TZ` | `America/Monterrey` | Zona horaria para que el avatar sepa la fecha y hora. |
| avatar | `AVATAR_RESTORE` | `0.5` | Fuerza de la restauración facial (0 = apagada). |
| avatar | `AVATAR_RESTORE_STRIDE` | `2` | Restaurar 1 de cada N cuadros (se adapta solo). 1 = máxima calidad. |
| avatar | `AVATAR_IDLE_UNLOAD_SECS` | `600` | Descargar el avatar tras N segundos sin uso. |
| avatar | `AVATAR_NEED_VRAM_GB` | `5.6` | VRAM libre mínima para cargar el avatar. |
| avatar | `AVATAR_JPEG_QUALITY` | `92` | Calidad de los cuadros. |
| avatar | `AVATAR_ANCHOR` | `0.15` | Cuánto se ancla cada bloque a la foto original (evita deriva de la cara). |
| avatar | `AVATAR_WARMUP_IMAGE` | — | Rostro con el que calienta el modelo. |

---

## 15. Estructura del repositorio

```
.
├── docker-compose.yml        # todos los servicios
├── .env.example              # plantilla de configuración (copiar a .env)
├── runtime/                  # cerebro de la llamada (Python, Pipecat, FastAPI)
│   └── app/
│       ├── main.py           # API HTTP y señalización WebRTC
│       ├── bot.py            # tubería de la llamada (VAD → STT → LLM → TTS → avatar)
│       ├── profiles.py       # carga/validación de perfiles y armado del prompt
│       ├── templates.py      # plantillas del Estudio
│       ├── studio.py         # API del Estudio
│       ├── memory.py         # memoria (episodios, datos, procedimientos, olvido)
│       ├── guard.py          # guardas: repetición, colgar, nombre propio, velocidad
│       ├── websearch.py      # búsqueda web con muletillas
│       ├── perception.py     # señales de cámara y retroalimentación de presencia
│       ├── avatar.py         # cliente del servicio de avatar
│       ├── tts_bilingual.py  # voz: Qwen3-TTS (natural) o Kokoro/Piper, con cambio de idioma
│       ├── natural_voice.py  # orden de carga: la voz después del avatar
│       ├── clock.py          # fecha/hora y saludo según el momento
│       └── video_quality.py  # bitrate de video WebRTC
├── avatar/                   # servicio FlashHead + restauración GFPGAN
├── tts/                      # voz natural: Qwen3-TTS + aceleración propia (fastqwen.py)
├── forge/                    # generador de rostros ficticios (FLUX.1-schnell)
├── web/                      # interfaz: llamada (index.html) y Estudio (studio.html)
├── searxng/settings.yml      # configuración del buscador
├── profiles/                 # avatares (YAML)
├── docs/                     # documentación detallada
├── avatar-bench/             # pruebas y benchmarks de modelos de avatar (opcional)
│   ├── qwen3tts/             # laboratorio de voz (mediciones de Qwen3-TTS)
│   └── natural_voice_call.py # prueba de llamada completa con la voz natural
└── data/                     # NO versionado: memoria, rostros, configuración local
```

---

## 16. Privacidad, ética e identidad

- **Local por diseño**: audio, video, transcripciones y memoria se procesan y guardan en tu equipo. Lo único que sale a internet son las consultas de búsqueda (sin datos tuyos) y las descargas iniciales de modelos.
- **Solo personajes ficticios**: los perfiles describen un rol, no a una persona real. El runtime rechaza perfiles que suplanten a alguien ("soy Nombre Apellido", "actúa como…"). Usa rostros generados o ficticios; nunca fotos de personas reales sin su consentimiento, ni de famosos.
- **Sin clonación de voz de personas**: las voces naturales se *diseñan* a partir de una descripción en texto (no de grabaciones de nadie); las de respaldo son de catálogo.
- **Honestidad**: el avatar admite ser una IA si se le pregunta en serio.
- **No es asesoría profesional**: los avatares son para practicar. En temas legales, fiscales, médicos o de seguridad aérea, valida con un profesional y con fuentes oficiales; el modelo pequeño puede equivocarse.
- **Qué NO se versiona** (`.gitignore`): `.env`, `data/` (memoria y rostros), historial de perfiles, entradas y salidas de benchmarks, logs.

---

## 17. Solución de problemas

| Síntoma | Causa probable | Solución |
| --- | --- | --- |
| La llamada no conecta o no hay audio | WebRTC no atraviesa la red de Docker | `docker compose logs turn runtime`; prueba `ICE_MODE=direct` en `.env`. |
| Suena mucho antes de contestar | El avatar o la voz natural estaban descargados (frío) | Normal: contesta cuando video y voz están listos. Abre la página antes de llamar: la precarga lo adelanta (el panel de contactos muestra el estado). |
| "Video del avatar sin memoria" | Otra app ocupa la GPU | Cierra juegos/editores/otros modelos; revisa con `nvidia-smi`. |
| Contesta solo con voz | El avatar no cargó a tiempo o el perfil no tiene imagen | Revisa `docker compose logs avatar` y `look.image`. |
| Todo va lento, Windows se traba | La VRAM se desbordó a memoria compartida | No uses un LLM más grande en 12 GB; deja Kokoro en CPU; cierra apps con GPU. |
| El avatar habla con la voz de siempre (Kokoro) | La voz natural aún carga, no se ha creado o el servicio no responde | El panel de contactos dice «voz natural lista/preparando/en reposo». Revisa `docker compose logs tts` y que exista `data/voices/<id>.wav` (créala en el Estudio). Cambia a la voz natural al inicio de la siguiente respuesta. |
| No encuentra mi micrófono o cámara | Permisos del navegador | Usa `http://localhost` (no la IP) y permite micrófono/cámara. |
| El avatar inventa datos | Límite del modelo de 4B | Añade referencias verificadas al `context` del perfil, reglas en `never`; o usa un LLM más grande. |
| El buscador no responde | SearXNG sin clave | Revisa `SEARXNG_SECRET` en `.env` y `docker compose logs search`. |
| Ver qué pasa en una llamada | — | `docker compose logs -f runtime` (transcripciones, búsquedas, repeticiones filtradas, despedidas). |

---

## 18. Limitaciones conocidas y hoja de ruta

**Limitaciones**
- El LLM de 4B razona y recuerda menos que los modelos comerciales: puede inventar datos o repetirse (las guardas lo mitigan, no lo eliminan).
- Video a 512×512; mirada y emociones del avatar no se controlan todavía.
- Una llamada a la vez.
- Probado en Windows + WSL2; Linux debería funcionar igual, pero no se ha probado.

**Ideas siguientes**
- Voz natural en *streaming* (empezar a sonar antes de terminar la frase) y caché del prefijo de la voz: menos latencia por respuesta.
- Pedir "más despacio" con la voz natural (hoy solo ajusta la velocidad de Kokoro/Piper).
- Control de mirada y emociones del avatar (que sonría cuando sonríes, que asienta mientras hablas).
- Embeddings para elegir la memoria relevante por significado.
- Turnos más finos con la cámara (esperar si estás pensando, pausar si te vas).
- Postura y fatiga para ensayos de entrevista.
- "Mira esto": leer un documento mostrado a la cámara (requiere un modelo de visión y más VRAM).

---

## 19. Licencias

El código de este repositorio se publica bajo la licencia **MIT** (ver [LICENSE](LICENSE)).

Los modelos y componentes de terceros **no se incluyen**: se descargan desde sus fuentes oficiales y cada uno conserva su propia licencia. Revisa cada una antes de un uso comercial.

| Componente | Licencia |
| --- | --- |
| SoulX-FlashHead (Soul-AILab) | Apache-2.0 |
| Qwen3 (Alibaba) | Apache-2.0 |
| Whisper (OpenAI) / faster-whisper | MIT |
| Qwen3-TTS (Alibaba) | Apache-2.0 |
| Kokoro-82M | Apache-2.0 |
| Piper / voces | MIT (el motor); cada voz tiene su propia licencia en su ficha |
| GFPGAN (Tencent ARC) | Apache-2.0 (incluye componentes con otras licencias; ver su repositorio) |
| facexlib / basicsr | Apache-2.0 / Apache-2.0 |
| wav2vec2-base-960h (Meta) | Apache-2.0 |
| FLUX.1-schnell (Black Forest Labs) | Apache-2.0 (descarga con aceptación en Hugging Face) |
| Silero VAD | MIT |
| Smart Turn (Pipecat) | BSD-2-Clause |
| Pipecat | BSD-2-Clause |
| MediaPipe | Apache-2.0 |
| Ollama | MIT |
| SearXNG | AGPL-3.0 (se usa como servicio sin modificar) |
| coturn | BSD-3-Clause |
