# API HTTP

Todo pasa por el runtime. Desde el navegador se usa a través de nginx en `http://localhost:8080/api/...`; para depurar también está expuesto en `http://localhost:7860/api/...`. No tiene autenticación: está pensada para uso local (no la expongas a internet).

## Llamada

| Método | Ruta | Descripción |
| --- | --- | --- |
| GET | `/api/health` | Estado del runtime. |
| GET | `/api/profiles` | Lista de avatares válidos: `id`, `display_name`, `name`, `template`, `default_lang`, `allowed_langs`, `perception`, `face`. |
| GET | `/api/avatar/status` | Estado del avatar de video: `state` = `unloaded` · `loading` · `ready` · `no_vram` · `error` · `starting`. |
| POST | `/api/avatar/preload` | `{"profile": "<id>"}`. Empieza a cargar el avatar (o prepara ese rostro si ya está cargado). La interfaz lo llama al abrir la página y al elegir un contacto. |
| GET | `/api/voice/status` | Estado de la voz natural: `ready`, `state` (`unloaded` · `loading` · `ready` · `error`), `voices` (ids con clip creado). |
| GET | `/api/ice` | Servidores ICE/TURN para WebRTC. |
| POST / PATCH | `/api/offer` | Señalización WebRTC (oferta SDP y candidatos ICE) del cliente Pipecat. Datos de la llamada: `profile` (id) y `memory` (`continue` / `fresh`). |

Mensajes del servidor al navegador durante la llamada (canal RTVI): `speech_ready` (el saludo está listo: contestar), `notice` (aviso visible), `hangup` (el avatar se despidió: colgar).

Mensajes del navegador al servidor: `call_answered`, `perception` (señales de la cámara).

## Memoria

| Método | Ruta | Descripción |
| --- | --- | --- |
| GET | `/api/memory/{avatar}` | Resumen: llamadas, episodios, temas pendientes, datos (con fuerza), procedimientos, archivo. |
| DELETE | `/api/memory/{avatar}` | Borra toda la memoria de ese avatar. |
| DELETE | `/api/memory/{avatar}/episodes/{id}` | Borra una llamada recordada. |
| PATCH / DELETE | `/api/memory/{avatar}/facts/{id}` | Edita (`value`, `sensitive`) u olvida un dato. |
| PATCH / DELETE | `/api/memory/{avatar}/procedures/{id}` | Edita el avance u olvida un procedimiento (nivel, preferencia, error recurrente, plan). |
| POST | `/api/memory/{avatar}/threads/{id}/resolve` | Marca un tema pendiente como resuelto. |
| GET | `/api/memory/{avatar}/export` | Descarga toda la memoria en JSON. |

## Estudio

| Método | Ruta | Descripción |
| --- | --- | --- |
| GET | `/api/studio/templates` | Plantillas de rol. |
| GET | `/api/studio/voices` | Voces por idioma. |
| POST | `/api/studio/tts-preview` | Audio de prueba de una voz. |
| GET / PUT / DELETE | `/api/studio/profiles/{id}` | Leer, guardar (valida y versiona) o borrar un perfil. |
| POST | `/api/studio/voice-design` | `{profile, description, lang}`: crea (o reemplaza) la voz natural del perfil y devuelve el clip WAV (~30–50 s). |
| GET | `/api/studio/voices/{id}.wav` | Clip de referencia de una voz natural. |
| POST | `/api/studio/forge` | Encola la generación de un rostro ficticio (FLUX.1-schnell). |
| GET | `/api/studio/forge/{job}` | Estado y resultado del trabajo. |
| GET | `/api/studio/faces/{id}/{archivo}` | Sirve una imagen de rostro. |

## Servicio de avatar (interno, `avatar:7880`)

| Método | Ruta | Descripción |
| --- | --- | --- |
| GET | `/health` | `ready`, `state`, `busy`, `image`. |
| POST | `/preload` | `{"image": "/data/faces/..."}`: carga o prepara el rostro. |
| WS | `/ws` | Stream de la llamada: el runtime envía audio PCM 16 kHz y recibe bloques de 24 cuadros JPEG (+ audio alineado). Mensajes de control: `start`, `hold`, `flush`. |

## Servicio de voz natural (interno, `tts:7890`)

| Método | Ruta | Descripción |
| --- | --- | --- |
| GET | `/health` | `state`, `ready`, `busy`, `voices`, uso de GPU (`gpu.allocated_mb`, `reserved_mb`). |
| POST | `/preload` | Empieza a cargar el modelo (el runtime lo llama cuando el avatar ya está cargado). |
| POST | `/speak` | `{"voice", "text", "lang": "es"\|"en"}` → PCM 16 bits mono; frecuencia en la cabecera `X-Sample-Rate` (24000). `503` mientras carga. |
| POST | `/design` | `{"voice", "description", "lang"}` → crea `data/voices/<voice>.wav` + `.json` con VoiceDesign 1.7B y lo devuelve. `409` si está hablando en una llamada. |
| GET | `/voices/{id}.wav` | Clip de referencia. |
