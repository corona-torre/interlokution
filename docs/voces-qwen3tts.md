# Voz natural: una voz única por avatar con Qwen3-TTS

Cada avatar habla con **su propia voz**, diseñada a partir de una descripción (edad, origen, timbre, ritmo, personalidad), y esa misma voz habla **español e inglés** (Claire conserva su identidad bilingüe). Es mucho más natural que las voces de catálogo de Kokoro, que siguen como respaldo.

- Modelos: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) de Alibaba, licencia **Apache-2.0**.
- Servicio: `tts` en `docker-compose.yml` (código en `tts/`).
- Las voces se **diseñan desde texto**: no se clona la voz de ninguna persona (política de identidad del proyecto).

## Cómo funciona

| Modelo | Cuándo | Qué hace |
| --- | --- | --- |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | **Una vez por avatar**, desde el Estudio (~30–50 s) | Crea la voz a partir de la descripción y graba un clip de referencia de ~10 s: `data/voices/<id>.wav` + `<id>.json` (descripción, idioma y texto del clip). Se carga solo para esto y se libera al terminar. |
| `Qwen3-TTS-12Hz-0.6B-Base` | **En cada llamada** | Dice cada frase, en español o en inglés, con la voz de ese clip. |

```mermaid
flowchart LR
    D["Descripción de la voz<br/>(perfil: voice.designed)"] --> VD["VoiceDesign 1.7B<br/>(Estudio, una vez)"]
    VD --> R["data/voices/&lt;id&gt;.wav + .json"]
    R --> B["Base 0.6B acelerado<br/>(servicio tts)"]
    T["Frases del LLM<br/>(es / en)"] --> RT["runtime<br/>tts_bilingual.py"]
    RT -- "POST /speak" --> B
    B -- "PCM 24 kHz" --> RT
    RT --> AV["avatar (labios)"] --> U["llamada"]
    RT -. "si no está lista o falla" .-> K["Kokoro / Piper<br/>(voz de respaldo del perfil)"]
```

### En la llamada

- **La llamada suena hasta que todo está listo**: el saludo espera a la voz natural (hasta 180 s; mientras tanto el avatar termina de cargar) y contesta ya con video y su voz.
- Después, el runtime decide **al inicio de cada respuesta** si usa la voz natural o la de respaldo, así la voz nunca cambia a media frase (por ejemplo, si el servicio falla y vuelve).
- **La respuesta completa se genera antes de animarla**: la voz y el avatar comparten la GPU; si la voz genera la frase siguiente mientras el avatar anima la actual, ambos van más lento que el tiempo real (bloques de 1.0–1.8 s para 0.96 s de video: cortes de audio y parpadeo a saltos). Por eso el avatar recibe el audio de toda la respuesta cuando la voz termina (o al juntar 25 s / esperar 20 s), y lo anima con la GPU para él solo (~0.8 s por bloque, fluido).
- Si una frase falla, esa frase y el resto de la respuesta se dicen con Kokoro/Piper.
- Las frases en otro idioma dentro de una respuesta (por ejemplo, ejemplos en inglés de Claire) se pronuncian en ese idioma con la misma voz.

### Voz natural o voz rápida (botón en la llamada)

**La voz rápida (Kokoro/Piper del perfil) es la predeterminada.** Con avatar, LLM, Whisper, voz natural y el escritorio de Windows en la misma tarjeta de 12 GB quedaba < 0.5 GB libre, y cualquier pico (otra pestaña de Chrome, una frase larga) desbordaba la memoria y trababa todo. En modo rápido el modelo de voz natural no se carga (y se descarga si estaba cargado): la llamada usa ~10.7 GB y responde ~2–3 s después de que terminas de hablar.

En la barra de la llamada, el botón de onda de sonido (solo en avatares con voz natural) cambia a la **voz natural**: aplica desde su siguiente respuesta (mientras carga, ~30 s, sigue la rápida) y el navegador lo recuerda. Al volver a la rápida, la voz natural se descarga y libera la GPU.

### Orden de carga y memoria de video (12 GB)

El avatar necesita ~5.6 GB libres para arrancar, así que la voz se carga **después** del avatar (`runtime/app/natural_voice.py`): al abrir la página se precarga el avatar y, cuando está listo, la voz (~25–50 s). Ambos se descargan tras 10 min sin uso.

Para que todo quepa en 12 GB durante una llamada:

| Ajuste | Ahorro |
| --- | --- |
| La tabla de palabras del texto (151 936 × 2048, ~600 MB) vive en RAM: solo se leen unas filas por frase. | ~0.6 GB |
| Tras el calentamiento **y tras cada frase** se devuelve la memoria reservada sin usar (`torch.cuda.empty_cache`): las frases largas la hacían crecer a 2.5 GB, la tarjeta se llenaba y el LLM se desbordaba a memoria compartida (una respuesta tardó más de 1 min). | ~0.5–0.8 GB |
| Las frases de más de 14 palabras se dicen por partes (en comas o conjunciones): la memoria de la voz crece con la duración del audio. | picos menores |
| Tope duro `TTS_MAX_GB` (2.6 GB): si una frase lo pasara, falla esa frase y se dice con Kokoro, en vez de frenar todo. | seguridad |
| Contexto del LLM de 16384 → **8192** tokens (`OLLAMA_CONTEXT_LENGTH`), también en la consolidación de memoria al colgar (con otro `num_ctx` Ollama recargaba el modelo a 4 GB y todo se trababa). En llamadas muy largas Ollama descarta los turnos más viejos, nunca el prompt del sistema; la memoria de largo plazo guarda la llamada completa. | ~0.7 GB |

Uso medido en llamada (RTX 4070 12 GB): avatar + GFPGAN ~4.5 GB, Whisper ~1.5 GB, LLM 3.3 GB, voz natural **~1.8 GB**, sistema ~1.3 GB → **~11.5 GB**.

## La aceleración (`tts/fastqwen.py`)

Por cada cuadro de audio (12.5 por segundo) el modelo principal (28 capas) predice el primer código y un **predictor de códigos** (5 capas) completa los otros 15. El paquete oficial `qwen-tts` ejecuta ambos bucles con `generate()` de `transformers` y una `DynamicCache`: casi todo el tiempo era sobrecarga de Python y de lanzamiento de kernels (el predictor gastaba 103 ms por cuadro, el 72 % del total).

`fastqwen.py` (código propio, sin dependencias extra):

1. **Predictor de códigos**: caché estática de 16 posiciones y el paso de decodificación compilado con `torch.compile(mode="reduce-overhead")` (CUDA graphs).
2. **Modelo principal**: reimplementa el bucle con la misma lógica que el `forward()` original (posiciones mRoPE, texto restante, `tts_pad`, penalización de repetición 1.05, tokens suprimidos, mínimo 2 cuadros, muestreo top-k/top-p/temperatura) sobre una `StaticCache` de 1536 posiciones, con el paso de 28 capas compilado igual.
3. **`offload_text_embedding`**: la tabla de texto en RAM (ver arriba).

Mismos pesos y mismo muestreo: el audio acelerado, transcrito con Whisper, es idéntico al del paquete oficial. Lote de 1 (una llamada a la vez). La caché de compilación vive en el volumen (`/models/cache/inductor-tts`), así que las cargas siguientes tardan ~25–35 s.

## Rendimiento medido

Factor de tiempo real (RTF) = tiempo de generación ÷ duración del audio (< 1 = más rápido que hablar).

| Escenario | RTF |
| --- | --- |
| Paquete oficial, sin optimizar | ~2.0 |
| Acelerado, GPU libre | **0.34** |
| Acelerado, durante una llamada (avatar generando video + LLM) | **~0.75** (frases muy cortas: ~1 s mínimo) |

- El video del avatar se mantiene a 25 fps.
- Del fin de tu frase al inicio de su voz: ~5–9 s (LLM ~1–2 s + voz de toda la respuesta a ~0.5× tiempo real + primer bloque del avatar ~1–2.5 s). Más lento que Kokoro, pero sin cortes. Mejora pendiente: empezar a animar en cuanto el audio acumulado alcance para cubrir lo que falta generar, y caché del prefijo de la voz.
- "Más despacio / más rápido" por voz solo ajusta Kokoro/Piper por ahora.

## Crear o cambiar una voz

**Estudio** (`/studio.html`) → paso **6 · Voz** → *Voz natural diseñada*:

1. Describe la voz. En inglés suele salir mejor, por ejemplo: *"A 45-year-old Mexican woman from Mérida, warm low voice, calm and patient pace, friendly smile in her voice, Mexican Spanish accent."*
2. Elige el idioma del clip de referencia (el del avatar; la voz hablará ambos idiomas).
3. **Crear voz** (~30–50 s) → se reproduce. Repite hasta que te guste.
4. **Guardar** el perfil. Las voces de Kokoro/Piper del mismo paso quedan como respaldo.

En el YAML:

```yaml
voice:
  designed:
    id: coach-social            # data/voices/coach-social.wav (por defecto, el id del perfil)
    description: "A 42-year-old Mexican man from Monterrey, social skills coach. Warm, energetic, friendly baritone..."
  es: {engine: kokoro, id: em_alex, speed: 1.05}   # respaldo
```

Los clips de voz **no se versionan** (`data/` está en `.gitignore`). Tras clonar el repositorio, abre cada perfil en el Estudio y pulsa *Crear voz*: la descripción ya viene en el perfil.

## Pruebas

```bash
# Llamada completa: una voz de "usuario" pregunta a los 22 s; mide cuándo habla el avatar.
cp avatar-bench/natural_voice_call.py data/
docker compose exec runtime python /data/natural_voice_call.py coach-social
docker compose logs runtime tts    # transcripciones y tiempo de cada frase ("speak ...")
```

Laboratorio de mediciones (contenedor aparte, sin tocar las llamadas): `avatar-bench/qwen3tts/` (`bench.py` diseña voces y mide el paquete oficial; `speed.py` mide la versión acelerada de `tts/fastqwen.py`; `prof_qwen.py` perfila el predictor).

```bash
docker build -t interlokution-qwen3tts avatar-bench/qwen3tts
docker run --rm --gpus all -v avatar-models:/models -v "$PWD/avatar-bench/output/voices:/out" \
  -v "$PWD/avatar-bench/qwen3tts:/work" -v "$PWD/tts:/tts" interlokution-qwen3tts python /work/speed.py all
```

## Alternativas evaluadas

- **Mezcla de voces de Kokoro**: inmediata y sin VRAM; voces algo más distintas pero igual de planas.
- **PocketTTS** (100M, CPU, español, clonado): respaldo si no hubiera VRAM; menos natural.
- **`faster-qwen3-tts`** (comunidad, ~5× tiempo real en RTX 4090): no se usó para no depender de código de terceros sin revisar; `fastqwen.py` aplica la misma técnica (CUDA graphs) sobre el paquete oficial.
