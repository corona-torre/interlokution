# Voces naturales y únicas con Qwen3-TTS (experimento)

> Estado: **prueba de laboratorio terminada, aún no integrada en las llamadas.** Las llamadas siguen usando Kokoro/Piper. Este documento recoge los resultados, cómo reproducirlos y el plan de integración.

## El problema

Kokoro (82M parámetros) es rápido y corre en CPU, pero:

- Su entonación es correcta pero plana; se percibe ligeramente robótica.
- En español solo tiene tres voces (`ef_dora`, `em_alex`, `em_santa`): todos los avatares hombres suenan igual y todas las mujeres también, aunque tengan edades, orígenes y personalidades distintas.

## La propuesta: diseñar una voz por avatar

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Alibaba, 2026, **Apache-2.0**) ofrece:

| Modelo | Uso en Interlokution |
| --- | --- |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | **Una sola vez por avatar**: crea una voz a partir de una descripción en texto (edad, origen, rol, personalidad) y graba un clip de referencia de ~10 s. |
| `Qwen3-TTS-12Hz-0.6B-Base` | **En la llamada**: habla con la voz de ese clip, en español o en inglés (la misma voz en ambos idiomas: Claire conserva su identidad bilingüe). |

Las voces se **diseñan desde una descripción**: no se clona a ninguna persona real, de acuerdo con la política de identidad del proyecto.

```mermaid
flowchart LR
    D["Descripción de la voz<br/>(perfil del avatar)"] --> VD["VoiceDesign 1.7B<br/>(una vez, ~22 s)"]
    VD --> R["data/voices/&lt;avatar&gt;-ref.wav"]
    R --> B["Base 0.6B + aceleración<br/>(en cada llamada)"]
    T["Texto del LLM<br/>(es / en)"] --> B
    B --> A["Audio → avatar (labios) → llamada"]
```

## Resultados (RTX 4070 12 GB, Windows 11 + WSL2)

Factor de tiempo real (RTF) = tiempo de generación ÷ duración del audio. Para una llamada fluida hace falta **RTF < 1** con margen.

| Escenario | RTF | VRAM |
| --- | --- | --- |
| Paquete oficial `qwen-tts` 0.1.1, sin optimizar | **~2.0** (más lento que hablar) | 2.7 GB |
| + predictor de códigos acelerado | 0.71 | 2.7 GB |
| + bucle del modelo principal acelerado (GPU libre) | **0.32** | 2.8 GB |
| Igual, **durante una llamada real** (avatar generando video + LLM + Whisper) | **0.77** | 2.8 GB (parte desbordada a RAM compartida) |

- Frase corta ("Hola, ¿cómo estás?"): 0.6 s con la GPU libre, 1.2 s en llamada.
- Diseñar una voz: ~22 s por avatar (una sola vez).
- El video del avatar mantuvo 25 fps durante la prueba concurrente.
- **Calidad verificada**: el audio acelerado, transcrito con Whisper, es idéntico al del paquete oficial.
- Evaluación de oído (comparación A/B lado a lado): Qwen3-TTS suena **mucho más natural** que Kokoro.

### Por qué el paquete oficial es lento y qué hace la aceleración

Por cada cuadro de audio (12.5 por segundo) el modelo principal (28 capas) predice el primer código y un **predictor de códigos** (5 capas) completa los otros 15 libros de códigos. El paquete oficial ejecuta ambos bucles con `generate()` de `transformers` y una `DynamicCache`: casi todo el tiempo es sobrecarga de Python y lanzamientos de kernels (medido: el predictor gastaba 103 ms por cuadro, el 72 % del total).

`avatar-bench/qwen3tts/fastqwen.py` (código propio, sin dependencias de terceros adicionales):

1. **Predictor de códigos**: caché estática de 16 posiciones y el paso de decodificación compilado con `torch.compile(mode="reduce-overhead")` (CUDA graphs).
2. **Modelo principal**: reimplementa el bucle de generación con la misma lógica que el `forward()` original (posiciones mRoPE, texto restante, `tts_pad`, penalización de repetición 1.05, tokens suprimidos, mínimo 2 cuadros, muestreo top-k/top-p/temperatura) sobre una `StaticCache` de 1536 posiciones, con el paso de 28 capas compilado igual.

Mismos pesos y mismo muestreo; solo cambia cómo se ejecuta. Limitación: lote de 1 (suficiente para una llamada a la vez).

## Cómo reproducirlo

```bash
# Imagen de laboratorio (Python 3.12, PyTorch cu124, qwen-tts, compilador para torch.compile)
docker build -t interlokution-qwen3tts avatar-bench/qwen3tts

# Libera la GPU si no hay llamada (se recargan solos al llamar)
docker compose exec llm ollama stop qwen3:4b-instruct
docker compose restart avatar

# 1) Diseñar las voces y medir el paquete oficial (descarga ~6 GB al volumen avatar-models)
docker run --rm --gpus all -v avatar-models:/models \
  -v "$PWD/avatar-bench/output/voices:/out" -v "$PWD/avatar-bench/qwen3tts:/work" \
  interlokution-qwen3tts python /work/bench.py all

# 2) Medir la versión acelerada (usa /out/ernesto-ref.wav del paso 1)
docker run --rm --gpus all -v avatar-models:/models \
  -v "$PWD/avatar-bench/output/voices:/out" -v "$PWD/avatar-bench/qwen3tts:/work" \
  interlokution-qwen3tts python /work/speed.py all
```

| Archivo | Qué hace |
| --- | --- |
| `avatar-bench/qwen3tts/Dockerfile` | Imagen de laboratorio. |
| `avatar-bench/qwen3tts/bench.py` | Diseña una voz por avatar y mide el clonado con el paquete oficial (latencia por frase, VRAM). |
| `avatar-bench/qwen3tts/fastqwen.py` | La aceleración (`accelerate()` solo el predictor; `accelerate_all()` ambos bucles). |
| `avatar-bench/qwen3tts/speed.py` | Mide la versión acelerada y guarda audios de prueba. |
| `avatar-bench/qwen3tts/prof_qwen.py` | Perfil: cuánto tiempo consume el predictor de códigos. |

Los audios generados quedan en `avatar-bench/output/voices/` (ignorado por git).

## Pendiente para integrarlo

1. **VRAM**: en llamada ya se usan ~11.5 de 12 GB; la voz se desborda en parte a RAM compartida (por eso pasa de 0.32 a 0.77). Opción principal: bajar `OLLAMA_CONTEXT_LENGTH` de 16384 a 8192 (~1 GB menos; el prompt de los perfiles más largos ronda 3k tokens). Verificarlo con una llamada larga.
2. **Latencia de la primera frase**: Kokoro empieza en ~0.3 s; Qwen tardaría ~1–2 s. Plan: sintetizar primero un fragmento corto (hasta la primera coma) y el resto mientras ya habla.
3. **Servicio `tts`** en `docker-compose.yml` (GPU) con la voz acelerada; el runtime le envía frases y recibe audio.
4. **Perfiles**: `voice.engine: qwen` con `voice.ref` (clip en `data/voices/`) y `voice.design` (descripción). Kokoro queda como respaldo si el servicio no está disponible.
5. **Estudio**: campo "Describe la voz" → genera y escucha la referencia antes de guardar.

## Alternativas evaluadas

- **Mezcla de voces de Kokoro** (p. ej. 70 % `em_alex` + 30 % una voz inglesa): inmediata y sin VRAM, voces algo más distintas, pero igual de planas.
- **PocketTTS** (100M, CPU, español, clonado): respaldo si no hubiera VRAM; menos natural.
- **`faster-qwen3-tts`** (comunidad): reporta ~5× tiempo real en RTX 4090; no se usó para no depender de código de terceros sin revisar. `fastqwen.py` aplica la misma técnica (CUDA graphs) sobre el paquete oficial.
