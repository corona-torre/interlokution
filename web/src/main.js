import { PipecatClient } from "@pipecat-ai/client-js";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";
import { Perception } from "./perception.js";
import "./style.css";

const $ = (id) => document.getElementById(id);
const ui = {
  mic: $("mic"), cam: $("cam"), speaker: $("speaker"),
  micLevel: $("micLevel"), camPreview: $("camPreview"), camBadge: $("camBadge"),
  perception: $("perception"), lobbyMic: $("lobbyMic"), lobbyCam: $("lobbyCam"),
  lobby: $("lobby"), call: $("call"), lobbyFace: $("lobbyFace"), camOff: $("camOff"),
  avatarVideo: $("avatarVideo"), avatarPoster: $("avatarPoster"), avatarWait: $("avatarWait"),
  callName: $("callName"), callTime: $("callTime"), captions: $("captions"),
  camPip: $("camPip"), pipOff: $("pipOff"), sidebar: $("sidebar"),
  btnMic: $("btnMic"), btnDev: $("btnDev"), btnCam: $("btnCam"), btnCc: $("btnCc"), btnVoice: $("btnVoice"), btnChat: $("btnChat"),
  connect: $("connect"), hangup: $("hangup"), status: $("status"), error: $("error"),
  transcript: $("transcript"), botAudio: $("botAudio"),
  mResponse: $("mResponse"), mResponseAvg: $("mResponseAvg"), mStt: $("mStt"), mLlm: $("mLlm"), mTts: $("mTts"),
};

let client = null;
let micStream = null;
let camStream = null;
let meterStop = null;
let userStoppedAt = 0;
let profiles = [];
let timer = null;
let captionTimer = null;
let videoWait = null;
let callStart = Date.now();
let selectedId = "";
let micOn = true;

// ---------- audio output (speakers / headphones) ----------
// Chrome goes silent when an <audio> playing a WebRTC stream is moved to another output with
// setSinkId. So the avatar's voice plays through an AudioContext (whose setSinkId works); the
// <audio> element stays attached but muted, only to keep the WebRTC audio flowing.
let voiceCtx = null;

function playVoice(track) {
  const stream = new MediaStream([track]);
  ui.botAudio.srcObject = stream;
  if (!window.AudioContext || !AudioContext.prototype.setSinkId) {
    ui.botAudio.muted = false; // old browser: plain element playback
    return;
  }
  ui.botAudio.muted = true;
  voiceCtx?.close();
  voiceCtx = new AudioContext();
  voiceCtx.createMediaStreamSource(stream).connect(voiceCtx.destination);
  voiceCtx.resume();
}

async function applySpeaker() {
  const id = ui.speaker.value;
  if (!id) return;
  const sink = id === "default" ? "" : id;
  try {
    if (voiceCtx) await voiceCtx.setSinkId(sink);
    else if (ui.botAudio.setSinkId) await ui.botAudio.setSinkId(sink);
  } catch (e) {
    showError(`No se pudo usar esa salida de audio: ${e.message}`);
  }
  try {
    if (client) await client.updateSpeaker(id);
  } catch {}
  try {
    if (ring.ctx?.setSinkId) await ring.ctx.setSinkId(id === "default" ? "" : id);
  } catch {}
}

// ---------- ringing ("Llamando…") while the avatar video warms up ----------
// Mexican-style ring: 425 Hz, 1 s on / 3 s off. Generated live, no audio files.
const RING_MIN_MS = 4500; // at least one full ring, so the call feels natural
// Rings as long as needed: right after turning on the PC the avatar takes ~1 min to load, and
// she only answers once video and greeting are ready. Safety net: 4.5 min (server: 260 s).
const RING_MAX_MS = 270000;
// She answers when her greeting is already generated ("speech_ready" from the server), so she
// starts talking the moment she picks up. Until then: mic muted and her text held back.
const ring = { ctx: null, timer: null, started: 0, answered: false, botReady: false, speechReady: false, pending: [] };

function startRinging() {
  const p = current();
  ring.started = performance.now();
  ring.answered = false;
  ring.botReady = false;
  ring.speechReady = false;
  ring.pending = [];
  $("ringName").textContent = p?.name || p?.display_name || "Avatar";
  $("ringFace").src = faceUrl(p) || "";
  $("ringFace").hidden = !faceUrl(p);
  $("ringSub").textContent = "Conectando…";
  $("ringing").hidden = false;
  ui.avatarWait.hidden = true;
  ui.call.classList.add("is-ringing");
  try {
    ring.ctx = new AudioContext();
    applySpeaker();
    const beep = () => {
      const t = ring.ctx.currentTime;
      const o = ring.ctx.createOscillator();
      const g = ring.ctx.createGain();
      o.frequency.value = 425;
      g.gain.setValueAtTime(0, t);
      g.gain.linearRampToValueAtTime(0.08, t + 0.03);
      g.gain.setValueAtTime(0.08, t + 0.97);
      g.gain.linearRampToValueAtTime(0, t + 1.0);
      o.connect(g).connect(ring.ctx.destination);
      o.start(t);
      o.stop(t + 1.05);
    };
    beep();
    ring.timer = setInterval(beep, 4000);
  } catch {}
  setTimeout(maybeAnswer, RING_MIN_MS);
  setTimeout(() => maybeAnswer(true), RING_MAX_MS);
}

function stopRinging() {
  clearInterval(ring.timer);
  ring.timer = null;
  ring.ctx?.close();
  ring.ctx = null;
  $("ringing").hidden = true;
  ui.call.classList.remove("is-ringing");
}

// Answer once the bot is ready AND the avatar video flows (or there is no face to show).
function maybeAnswer(force = false) {
  if (ring.answered || !client) return;
  const waited = performance.now() - ring.started;
  const videoOk = ui.call.classList.contains("has-video") || !faceUrl(current());
  if (!force && (waited < RING_MIN_MS || !ring.botReady || !videoOk || !ring.speechReady)) return;
  ring.answered = true; // the timer keeps counting from the first ring
  stopRinging();
  if (!ui.call.classList.contains("has-video") && faceUrl(current())) {
    ui.avatarWait.hidden = false;
    ui.avatarWait.textContent = "Solo voz (el video del avatar no está disponible)";
  }
  try {
    client.sendClientMessage("call_answered", {});
  } catch (e) {
    console.warn("call_answered", e);
  }
  // Mic back on (unless the user muted it) and show what she says from now on.
  if (micOn) client.enableMic(true);
  for (const t of ring.pending) showBotText(t);
  ring.pending = [];
}

function showBotText(text) {
  addLine("bot", text);
  caption(text, "bot");
}
const responseTimes = [];

const perception = new Perception((report) => {
  ui.perception.textContent = describe(report);
  if (client?.connected) client.sendClientMessage("perception", report);
});

// ---------- helpers ----------
function setStatus(text, cls) {
  ui.status.textContent = text;
  ui.status.className = `status ${cls}`;
}
function showError(msg) {
  ui.error.textContent = msg || "";
}
function describe(r) {
  if (!r.present) return "Sin rostro detectado";
  const cues = [];
  if (r.smile > 0.5) cues.push("sonrisa");
  if (r.browDown > 0.5) cues.push("ceño fruncido");
  if (r.nods) cues.push(`asintió ×${r.nods}`);
  if (r.shakes) cues.push(`negó ×${r.shakes}`);
  if (r.yawn) cues.push("bostezo");
  if (r.gazeAwaySec > 3) cues.push(`mirada fuera ${Math.round(r.gazeAwaySec)} s`);
  return `Rostro detectado${cues.length ? " · " + cues.join(", ") : ""}`;
}
function addLine(who, text, final = true) {
  const last = ui.transcript.lastElementChild;
  if (last && last.dataset.who === who && last.dataset.open === "1") {
    last.querySelector("span").textContent = text;
    last.dataset.open = final ? "0" : "1";
  } else {
    const div = document.createElement("div");
    div.className = `line ${who}`;
    div.dataset.who = who;
    div.dataset.open = final ? "0" : "1";
    div.innerHTML = `<b>${who === "user" ? "Tú" : "Avatar"}</b> <span></span>`;
    div.querySelector("span").textContent = text;
    ui.transcript.appendChild(div);
  }
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}
const ms = (s) => `${Math.round(s * 1000)} ms`;

// ---------- devices (before and during the call) ----------
async function listDevices() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  const fill = (sel, kind) => {
    const prev = sel.value;
    sel.innerHTML = "";
    for (const d of devices.filter((x) => x.kind === kind)) {
      const o = document.createElement("option");
      o.value = d.deviceId;
      o.textContent = d.label || `${kind} ${sel.length + 1}`;
      sel.appendChild(o);
    }
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  };
  fill(ui.mic, "audioinput");
  fill(ui.cam, "videoinput");
  fill(ui.speaker, "audiooutput");
  if (!ui.speaker.length) ui.speaker.innerHTML = "<option value=''>Predeterminado</option>";
}

async function startMicMeter() {
  meterStop?.();
  micStream?.getTracks().forEach((t) => t.stop());
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { deviceId: ui.mic.value ? { exact: ui.mic.value } : undefined },
  });
  const ctx = new AudioContext();
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 512;
  ctx.createMediaStreamSource(micStream).connect(analyser);
  const buf = new Uint8Array(analyser.fftSize);
  let raf;
  const draw = () => {
    analyser.getByteTimeDomainData(buf);
    let peak = 0;
    for (const v of buf) peak = Math.max(peak, Math.abs(v - 128));
    const lvl = `${Math.min(100, (peak / 128) * 160)}%`;
    ui.micLevel.style.height = micOn ? lvl : "0%";
    $("micLevel2").style.width = lvl;
    raf = requestAnimationFrame(draw);
  };
  draw();
  meterStop = () => {
    cancelAnimationFrame(raf);
    ctx.close();
  };
}

async function startCamera() {
  stopCamera();
  camStream = await navigator.mediaDevices.getUserMedia({
    video: { deviceId: ui.cam.value ? { exact: ui.cam.value } : undefined, width: 640, height: 480 },
  });
  ui.camPreview.srcObject = camStream;
  ui.camPip.srcObject = camStream;
  ui.camOff.hidden = ui.pipOff.hidden = true;
  setCamButtons(true);
  ui.camBadge.hidden = false;
  // Perception reads the visible element: the lobby preview, or the PIP during a call.
  await perception.start(ui.call.hidden ? ui.camPreview : ui.camPip);
}

function stopCamera() {
  perception.stop();
  camStream?.getTracks().forEach((t) => t.stop());
  camStream = null;
  ui.camPreview.srcObject = null;
  ui.camPip.srcObject = null;
  ui.camOff.hidden = ui.pipOff.hidden = false;
  setCamButtons(false);
  ui.camBadge.hidden = true;
  ui.perception.textContent = "";
}

function setCamButtons(on) {
  for (const b of [ui.lobbyCam, ui.btnCam]) {
    b.classList.toggle("off", !on);
    b.dataset.tip = on ? "Apagar cámara" : "Encender cámara";
  }
}

function setMic(on) {
  micOn = on;
  for (const b of [ui.lobbyMic, ui.btnMic]) {
    b.classList.toggle("off", !on);
    b.dataset.tip = on ? "Silenciar micrófono" : "Activar micrófono";
  }
  $("pipMuted").hidden = on;
  if (client && ring.answered) client.enableMic(on);
}

async function toggleCam() {
  try {
    if (camStream) stopCamera();
    else {
      await startCamera();
      await listDevices();
    }
  } catch (e) {
    showError(`No se pudo abrir la cámara: ${e.message}`);
  }
}

// ---------- call ----------
async function connect() {
  showError("");
  ui.connect.disabled = true;
  setStatus("Conectando…", "busy");
  enterCallUi();
  try {
    const ice = await (await fetch("/api/ice")).json();
    const transport = new SmallWebRTCTransport({ iceServers: ice.iceServers });
    client = new PipecatClient({
      transport,
      enableMic: true,
      enableCam: false, // the camera stays local: only perception numbers are sent
      callbacks: {
        onConnected: () => setStatus("Conectado", "live"),
        onBotReady: () => {
          setStatus("En llamada", "live");
          ring.botReady = true;
          if (!ring.answered) client.enableMic(false); // no accidental interruption while ringing
          $("ringSub").textContent = "Sonando…";
          maybeAnswer();
        },
        onDisconnected: () => endCallUi(),
        onError: (m) => showError(m?.data?.message || "Error en la llamada"),
        onTrackStarted: (track, participant) => {
          if (participant?.local) return;
          if (track.kind === "audio") {
            playVoice(track);
            applySpeaker();
          }
          if (track.kind === "video") {
            console.info("avatar video track", track.readyState);
            ui.avatarVideo.srcObject = new MediaStream([track]);
            ui.avatarVideo.play().catch((e) => console.warn("avatar video play", e));
          }
        },
        onUserTranscript: (d) => {
          addLine("user", d.text, d.final);
          caption(d.text, "user");
        },
        onBotTranscript: (d) => {
          if (!ring.answered) ring.pending.push(d.text); // greeting prepared while ringing
          else showBotText(d.text);
        },
        onServerMessage: (data) => {
          if (data?.type === "hangup") {
            hangup();
            return;
          }
          if (data?.type === "notice") {
            showError(data.text);
            ui.avatarWait.hidden = false;
            ui.avatarWait.textContent = data.text;
          }
          if (data?.type === "speech_ready") {
            ring.speechReady = true;
            maybeAnswer();
          }
        },
        onUserStoppedSpeaking: () => (userStoppedAt = performance.now()),
        onBotStoppedSpeaking: () => ui.call.classList.remove("talking"),
        onBotStartedSpeaking: () => {
          ui.call.classList.add("talking");
          if (!userStoppedAt) return;
          const t = (performance.now() - userStoppedAt) / 1000;
          userStoppedAt = 0;
          responseTimes.push(t);
          ui.mResponse.textContent = ms(t);
          ui.mResponse.className = t < 1 ? "ok" : "slow";
          const mean = responseTimes.reduce((a, b) => a + b, 0) / responseTimes.length;
          ui.mResponseAvg.textContent = `${ms(mean)} (${responseTimes.length} turnos)`;
        },
        onMetrics: (data) => {
          for (const m of data.ttfb ?? []) {
            const p = m.processor.toLowerCase();
            if (p.includes("stt") || p.includes("whisper")) ui.mStt.textContent = ms(m.value);
            else if (p.includes("llm")) ui.mLlm.textContent = ms(m.value);
            else if (p.includes("tts")) ui.mTts.textContent = ms(m.value);
          }
        },
      },
    });

    showVoiceMode();
    await client.initDevices();
    if (ui.mic.value) client.updateMic(ui.mic.value);
    await applySpeaker();

    await client.connect({
      webrtcRequestParams: { endpoint: "/api/offer", requestData: { profile: selectedId, memory: memoryMode(), voice: voiceMode() } },
    });

  } catch (e) {
    console.error(e);
    showError(`No se pudo conectar: ${e?.message || e}`);
    endCallUi();
  }
}

async function hangup() {
  await client?.disconnect();
  endCallUi();
}

// ---------- video-call layout ----------
const current = () => profiles.find((p) => p.id === selectedId);

// Natural designed voice (Qwen3-TTS) or the fast one (Kokoro/Piper): switchable during the call,
// it applies from her next reply. Remembered in this browser.
const voiceMode = () => (localStorage.getItem("voiceMode") === "natural" ? "natural" : "fast"); // fast by default
function showVoiceMode() {
  const natural = voiceMode() === "natural";
  ui.btnVoice.hidden = !current()?.natural_voice;
  ui.btnVoice.classList.toggle("on", natural);
  ui.btnVoice.dataset.tip = natural
    ? "Voz natural (clic: voz rápida, responde antes)"
    : "Voz rápida (clic: voz natural)";
}
function toggleVoiceMode() {
  localStorage.setItem("voiceMode", voiceMode() === "natural" ? "fast" : "natural");
  showVoiceMode();
  if (client?.connected) client.sendClientMessage("voice_mode", { natural: voiceMode() === "natural" });
  showError(voiceMode() === "natural" ? "Voz natural desde su siguiente respuesta" : "Voz rápida desde su siguiente respuesta");
  setTimeout(() => showError(""), 3000);
}
const faceUrl = (p) => (p?.face ? `/api/studio/faces/${p.face}` : "");
const shortName = (p) => p?.name || (p?.display_name || "Avatar").split("·")[0].trim();
const roleOf = (p) => (p?.display_name || "").split("·").slice(1).join("·").trim();
const LANG = { "es-MX": "Español", es: "Español", en: "English" };

function fmtClock(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  const mm = `${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}`;
  return h ? `${h}:${mm}` : mm;
}

// ---------- contacts ----------
function renderContacts() {
  const ul = $("contactList");
  ul.innerHTML = "";
  for (const p of profiles) {
    const li = document.createElement("li");
    li.className = `contact${p.id === selectedId ? " active" : ""}`;
    li.innerHTML = `<div class="c-face"></div><div class="c-text"><b></b><small class="c-role"></small><small class="c-last"></small></div>`;
    const face = li.querySelector(".c-face");
    if (faceUrl(p)) face.style.backgroundImage = `url("${faceUrl(p)}")`;
    else face.textContent = shortName(p)[0];
    li.querySelector("b").textContent = shortName(p);
    li.querySelector(".c-role").textContent = roleOf(p);
    li.querySelector(".c-last").textContent = p._last || "";
    li.addEventListener("click", () => selectContact(p.id));
    li.addEventListener("dblclick", () => !client && connect());
    ul.appendChild(li);
  }
}

async function loadContactMeta() {
  await Promise.all(
    profiles.map(async (p) => {
      try {
        const mem = await (await fetch(`/api/memory/${p.id}`)).json();
        const last = mem.episodes?.[0];
        p._last = last ? `${mem.total_calls} llamada(s) · ${fmtDate(last.ended_at)}` : "Sin llamadas";
      } catch {}
    }),
  );
  renderContacts();
}

function selectContact(id) {
  selectedId = id;
  const p = current();
  renderContacts();
  $("detail").hidden = false;
  $("pickHint").hidden = true;
  $("detailName").textContent = shortName(p);
  $("detailRole").textContent = roleOf(p);
  $("detailLangs").textContent = (p.allowed_langs || []).map((l) => LANG[l] || l).join(" · ");
  const url = faceUrl(p);
  ui.lobbyFace.hidden = !url;
  if (url) ui.lobbyFace.src = url;
  showError("");
  preload(id);
  checkAvatar();
  loadMemory();
}

// Option 1: load the avatar while the user is choosing, not when they press "Llamar".
async function preload(id) {
  try {
    await fetch("/api/avatar/preload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile: id, voice: voiceMode() }),
    });
  } catch {}
  checkAvatar();
}

function enterCallUi() {
  const p = current();
  ui.callName.textContent = shortName(p);
  $("callWho").textContent = roleOf(p) || shortName(p);
  const url = faceUrl(p);
  ui.avatarPoster.hidden = !url;
  if (url) ui.avatarPoster.src = url;
  ui.avatarWait.hidden = false;
  ui.avatarWait.textContent = "Conectando…";
  ui.call.classList.remove("has-video", "talking");
  ui.lobby.hidden = true;
  ui.call.hidden = false;
  ui.transcript.innerHTML = "";
  ui.captions.textContent = "";
  if (camStream) perception.start(ui.camPip);
  callStart = Date.now();
  clearInterval(timer);
  const tick = () => {
    const t = fmtClock(Math.floor((Date.now() - callStart) / 1000));
    ui.callTime.textContent = t;
    $("ringTime").textContent = t;
  };
  tick();
  timer = setInterval(tick, 500);
  startRinging();
}

function caption(text, who) {
  if (!ui.btnCc.classList.contains("on") || !text) return;
  ui.captions.textContent = text;
  ui.captions.className = `captions ${who}`;
  clearTimeout(captionTimer);
  captionTimer = setTimeout(() => (ui.captions.textContent = ""), 5000);
}

function endCallUi() {
  clearInterval(timer);
  stopRinging();
  ui.call.hidden = true;
  $("devPanel").hidden = true;
  ui.lobby.hidden = false;
  ui.avatarVideo.srcObject = null;
  voiceCtx?.close();
  voiceCtx = null;
  if (camStream) perception.start(ui.camPreview);
  setStatus("Desconectado", "idle");
  // Consolidation runs after hang-up; refresh when it is likely done.
  setTimeout(loadMemory, 1500);
  setTimeout(() => (loadMemory(), loadContactMeta()), 20000);
  client = null;
  checkAvatar(); // re-enables "Llamar" only if the avatar is still ready
}

// ---------- memory ----------
const memoryMode = () => document.querySelector('input[name="memMode"]:checked')?.value || "continue";

function fmtDate(ts) {
  return new Date(ts * 1000).toLocaleString("es-MX", { dateStyle: "medium", timeStyle: "short" });
}

async function loadMemory() {
  const box = $("memSummary");
  const id = selectedId;
  if (!id) return;
  try {
    const mem = await (await fetch(`/api/memory/${id}`)).json();
    const pending = mem.episodes_all.filter((e) => e.status !== "done").length;
    renderFacts(id, mem.facts || []);
    if (!mem.episodes.length) {
      box.textContent = pending ? "Consolidando la última llamada…" : "Sin llamadas anteriores: empieza de cero.";
      $("memClear").hidden = !mem.total_calls && !(mem.facts || []).length;
      return;
    }
    const last = mem.episodes[0];
    const threads = mem.threads.map((t) => `<li>${t.topic}</li>`).join("");
    box.innerHTML = `<b>Recuerda ${mem.total_calls} llamada(s). Última: ${fmtDate(last.ended_at)}</b>
      <p>${last.summary || ""}</p>
      ${last.where_left_off ? `<p><i>Se quedaron en:</i> ${last.where_left_off}</p>` : ""}
      ${threads ? `<i>Temas pendientes:</i><ul>${threads}</ul>` : ""}
      ${pending ? "<p><i>Consolidando la llamada más reciente…</i></p>" : ""}`;
    $("memClear").hidden = false;
  } catch {
    box.textContent = "No se pudo leer la memoria.";
  }
}

// M2: what this avatar knows about you (each item can be forgotten)
function renderFacts(id, facts) {
  let box = $("memFacts");
  if (!box) {
    box = document.createElement("div");
    box.id = "memFacts";
    box.className = "mem-facts";
    $("memSummary").after(box);
  }
  if (!facts.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = `<i>Lo que sabe de ti (${facts.length}):</i><ul></ul>`;
  const ul = box.querySelector("ul");
  for (const f of facts) {
    const li = document.createElement("li");
    li.innerHTML = `<b></b> <span></span> <button class="link danger" title="Olvidar este dato">olvidar</button>`;
    li.querySelector("b").textContent = `${f.attribute}:`;
    li.querySelector("span").textContent = f.value;
    li.querySelector("button").addEventListener("click", async () => {
      await fetch(`/api/memory/${id}/facts/${f.id}`, { method: "DELETE" });
      loadMemory();
    });
    ul.appendChild(li);
  }
}

async function clearMemory() {
  const name = shortName(current());
  if (!confirm(`¿Borrar todo lo que recuerda ${name}? No se puede deshacer.`)) return;
  await fetch(`/api/memory/${selectedId}`, { method: "DELETE" });
  loadMemory();
  loadContactMeta();
}

// ---------- avatar readiness (lobby) ----------
// After turning on the PC, the avatar needs ~1 min to load before it can appear on video.
let avatarReady = false;
let avatarPoll = null;

async function checkAvatar() {
  const p = current() || profiles.find((x) => x.face);
  const box = $("avatarState");
  if (!p?.face) {
    // No face for this profile: voice-only call, nothing to wait for.
    box.hidden = true;
    ui.connect.disabled = !!client || !selectedId;
    return;
  }
  let st = { ready: false, state: "starting" };
  try {
    st = await (await fetch("/api/avatar/status")).json();
  } catch {}
  avatarReady = !!st.ready || st.enabled === false;
  // Calling is always allowed: if the avatar is still loading, the call just rings longer.
  if (!client) ui.connect.disabled = !selectedId;
  box.hidden = false;
  box.className = `engine-state ${avatarReady ? "ready" : st.state === "no_vram" || st.state === "error" ? "bad" : "loading"}`;
  box.textContent = avatarReady
    ? "Video listo: contestan en segundos"
    : st.state === "no_vram"
      ? `Sin memoria de video: ${st.detail}. Cierra apps que usen la tarjeta de video.`
      : st.state === "unloaded"
        ? "Video en reposo: se prepara al elegir un contacto"
        : "Preparando el video… (puedes llamar, sonará un poco más)";
  if (p.natural_voice && voiceMode() === "fast") box.textContent += " · voz rápida";
  else if (p.natural_voice) {
    let v = { enabled: false };
    try {
      v = await (await fetch("/api/voice/status")).json();
    } catch {}
    if (v.enabled)
      box.textContent += v.ready
        ? " · voz natural lista"
        : v.state === "loading"
          ? " · preparando voz natural"
          : " · voz natural en reposo";
  }
}

function watchAvatar() {
  clearInterval(avatarPoll);
  checkAvatar();
  avatarPoll = setInterval(() => !client && checkAvatar(), 3000);
}

// ---------- wiring ----------
async function init() {
  try {
    profiles = await (await fetch("/api/profiles")).json();
    renderContacts();
    loadContactMeta();
    // Start warming the avatar right away (face of the first contact with one).
    const withFace = profiles.find((p) => p.face);
    const linked = profiles.find((p) => p.id === decodeURIComponent(location.hash.slice(1)));
    if (linked) selectContact(linked.id); // /#sobrecargo-instructor opens that contact
    else if (withFace) preload(withFace.id);
    watchAvatar();
  } catch {
    showError("No se pudo cargar la lista de contactos: ¿está arrancado el runtime?");
  }
  ui.avatarVideo.addEventListener("playing", () => {
    ui.call.classList.add("has-video");
    ui.avatarWait.hidden = true;
    maybeAnswer();
  });
  ui.lobbyMic.addEventListener("click", () => setMic(!micOn));
  ui.btnMic.addEventListener("click", () => setMic(!micOn));
  ui.lobbyCam.addEventListener("click", toggleCam);
  ui.btnCam.addEventListener("click", toggleCam);
  ui.btnVoice.addEventListener("click", toggleVoiceMode);
  ui.btnCc.addEventListener("click", () => {
    ui.btnCc.classList.toggle("on");
    ui.captions.textContent = "";
  });
  const setSidebar = (open) => {
    ui.sidebar.hidden = !open;
    ui.btnChat.classList.toggle("on", open);
  };
  ui.btnChat.addEventListener("click", () => setSidebar(ui.sidebar.hidden));
  $("sideClose").addEventListener("click", () => setSidebar(false));
  const setDev = (open) => {
    $("devPanel").hidden = !open;
    ui.btnDev.classList.toggle("on", open);
  };
  $("lobbyDev").addEventListener("click", () => setDev(true));
  ui.btnDev.addEventListener("click", () => setDev($("devPanel").hidden));
  $("devClose").addEventListener("click", () => setDev(false));
  $("devPanel").addEventListener("click", (e) => e.target === $("devPanel") && setDev(false));
  document.addEventListener("keydown", (e) => e.key === "Escape" && setDev(false));
  $("memClear").addEventListener("click", clearMemory);
  // Coming back to the tab after a while: make sure the avatar is (still) warm.
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !client && selectedId) preload(selectedId);
  });

  try {
    // Labels only appear after permission is granted.
    await startMicMeter();
    await listDevices();
  } catch (e) {
    showError(`Permiso de micrófono denegado o sin dispositivo: ${e.message}`);
  }

  navigator.mediaDevices.addEventListener("devicechange", listDevices);
  ui.mic.addEventListener("change", async () => {
    await startMicMeter();
    if (client) client.updateMic(ui.mic.value);
  });
  ui.cam.addEventListener("change", () => camStream && startCamera());
  ui.speaker.addEventListener("change", applySpeaker);
  ui.connect.addEventListener("click", connect);
  ui.hangup.addEventListener("click", hangup);
}

init();
