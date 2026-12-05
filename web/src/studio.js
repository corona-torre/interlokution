import "./style.css";

const $ = (id) => document.getElementById(id);
const SLIDERS = [
  ["warmth", "Distante", "Cálido"],
  ["directness", "Diplomático", "Directo"],
  ["formality", "Informal", "Formal"],
  ["humor", "Serio", "Con humor"],
  ["patience", "Ágil", "Muy paciente"],
  ["verbosity", "Muy breve", "Más extenso"],
];

let templates = {};
let voices = { en: [], es: [] };
let current = null;
let chosenFace = null; // "profile/file.png" under data/faces // id of the profile being edited, null for a new one

const api = async (url, opts = {}) => {
  const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `${res.status}`);
  }
  return res;
};

function msg(text, ok = true) {
  $("msg").textContent = text;
  $("msg").className = `msg ${ok ? "ok" : "bad"}`;
}

// ---------- form <-> data ----------
function buildSliders() {
  $("sliders").innerHTML = SLIDERS.map(
    ([k, lo, hi]) => `<label class="slider"><span>${lo}</span>
      <input type="range" id="p_${k}" min="0" max="1" step="0.05" /><span>${hi}</span></label>`
  ).join("");
}

function fillVoiceSelects() {
  for (const box of document.querySelectorAll(".voice")) {
    const lang = box.dataset.lang;
    box.querySelector(".vsel").innerHTML = voices[lang]
      .map((v) => `<option value="${v.engine}|${v.id}">${v.label}</option>`)
      .join("");
  }
}

const lines = (s) => s.split("\n").map((x) => x.trim()).filter(Boolean);

function readForm() {
  const allowed = [];
  if ($("allowEs").checked) allowed.push("es-MX");
  if ($("allowEn").checked) allowed.push("en");
  const voice = {};
  const shared = $("voiceShared").checked;
  const primary = document.querySelector(`.voice[data-lang="${$("defaultLang").value === "en" ? "en" : "es"}"]`);
  for (const box of document.querySelectorAll(".voice")) {
    if (shared) {
      const lang = box.dataset.lang;
      if ((lang === "es" && !$("allowEs").checked) || (lang === "en" && !$("allowEn").checked)) continue;
      const [engine, id] = primary.querySelector(".vsel").value.split("|");
      voice[lang] = { engine, id, speed: Number(primary.querySelector(".vspeed").value) };
      continue;
    }
    const lang = box.dataset.lang;
    if ((lang === "es" && !$("allowEs").checked) || (lang === "en" && !$("allowEn").checked)) continue;
    const [engine, id] = box.querySelector(".vsel").value.split("|");
    voice[lang] = { engine, id, speed: Number(box.querySelector(".vspeed").value) };
  }
  if ($("designedOn").checked && $("voiceDesign").value.trim())
    voice.designed = { id: $("pid").value.trim(), description: $("voiceDesign").value.trim() };
  return {
    id: $("pid").value.trim(),
    display_name: $("displayName").value.trim(),
    template: $("template").value,
    identity: {
      name: $("name").value.trim(),
      age: Number($("age").value) || undefined,
      gender: $("gender").value,
      origin: $("origin").value.trim(),
    },
    role: $("role").value.trim(),
    context: $("context").value.trim(),
    tactics: lines($("tactics").value),
    scope: $("scope").value,
    personality: Object.fromEntries(SLIDERS.map(([k]) => [k, Number($(`p_${k}`).value)])),
    style_notes: lines($("styleNotes").value),
    never: lines($("never").value),
    languages: { default: $("defaultLang").value, allowed },
    stt_language: "auto",
    voice,
    session: { greeting_hint: $("greeting").value.trim(), objective: $("objective").value.trim(), turn_pace: $("turnPace").value, turn_close: $("turnClose").value.trim() },
    camera: { perception: $("perception").checked },
    look: { prompt: $("lookPrompt").value.trim(), image: chosenFace || undefined },
  };
}

function writeForm(p) {
  $("pid").value = p.id || "";
  $("pid").disabled = Boolean(current);
  $("displayName").value = p.display_name || "";
  $("template").value = p.template && templates[p.template] ? p.template : "custom";
  const idn = p.identity || {};
  $("name").value = idn.name || "";
  $("age").value = idn.age || "";
  $("gender").value = idn.gender || "female";
  $("origin").value = idn.origin || "";
  $("role").value = p.role || "";
  $("roleCount").textContent = $("role").value.length;
  $("context").value = p.context || "";
  $("tactics").value = (p.tactics || []).join("\n");
  $("scope").value = p.scope === "general" ? "general" : "role";
  $("turnClose").value = p.session?.turn_close || "";
  for (const [k] of SLIDERS) $(`p_${k}`).value = p.personality?.[k] ?? 0.5;
  $("styleNotes").value = (p.style_notes || []).join("\n");
  $("never").value = (p.never || []).join("\n");
  const langs = p.languages || { default: "es-MX", allowed: ["es-MX"] };
  $("defaultLang").value = langs.default;
  $("allowEs").checked = langs.allowed.includes("es-MX");
  $("allowEn").checked = langs.allowed.includes("en");
  $("voiceShared").checked = Boolean(p.voice?.es && p.voice?.en && p.voice.es.id === p.voice.en.id);
  fillVoiceSelects();
  updateVoiceVisibility(); // builds the option lists (shared mode lists every Kokoro voice)
  for (const box of document.querySelectorAll(".voice")) {
    const v = p.voice?.[box.dataset.lang];
    const sel = box.querySelector(".vsel");
    if (v && [...sel.options].some((o) => o.value === `${v.engine}|${v.id}`)) sel.value = `${v.engine}|${v.id}`;
    box.querySelector(".vspeed").value = v?.speed ?? 1;
  }
  $("designedOn").checked = Boolean(p.voice?.designed);
  $("voiceDesign").value = p.voice?.designed?.description || "";
  $("designMsg").textContent = "";
  $("greeting").value = p.session?.greeting_hint || "";
  $("objective").value = p.session?.objective || "";
  $("turnPace").value = p.session?.turn_pace || "normal";
  $("perception").checked = p.camera?.perception ?? true;
  $("lookPrompt").value = p.look?.prompt || "";
  chosenFace = p.look?.image || null;
  showFaces(chosenFace ? [chosenFace] : []);
  $("delete").disabled = !current;
  updateVoiceVisibility();
}

function applyTemplate(key) {
  const t = templates[key];
  if (!t) return;
  const p = readForm();
  writeForm({
    ...p,
    template: key,
    role: t.role,
    personality: t.personality,
    languages: t.languages,
    never: t.never,
    tactics: t.tactics || [],
    scope: t.scope || "role",
    session: { greeting_hint: t.greeting_hint, objective: t.objective || "", turn_pace: t.turn_pace || "normal", turn_close: t.turn_close || "" },
  });
}

function updateVoiceVisibility() {
  const primaryLang = $("defaultLang").value === "en" ? "en" : "es";
  for (const box of document.querySelectorAll(".voice")) {
    const lang = box.dataset.lang;
    const on = lang === "es" ? $("allowEs").checked : $("allowEn").checked;
    const sharedHidden = $("voiceShared").checked && lang !== primaryLang;
    box.classList.toggle("off", !on || sharedHidden);
  }
  // Shared voice: the primary box lists every voice so an English voice can also speak Spanish.
  const box = document.querySelector(`.voice[data-lang="${primaryLang}"] .vsel`);
  const keep = box.value;
  const list = $("voiceShared").checked
    ? [...voices[primaryLang], ...voices[primaryLang === "es" ? "en" : "es"].filter((v) => v.engine === "kokoro")]
    : voices[primaryLang];
  box.innerHTML = list.map((v) => `<option value="${v.engine}|${v.id}">${v.label}</option>`).join("");
  if ([...box.options].some((o) => o.value === keep)) box.value = keep;
}

// ---------- list ----------
async function refreshList() {
  const list = await (await api("/api/profiles")).json();
  $("profileList").innerHTML = list
    .map((p) => `<li data-id="${p.id}" class="${p.id === current ? "active" : ""}">${p.display_name}<small>${p.id}</small></li>`)
    .join("");
  for (const li of $("profileList").children) li.addEventListener("click", () => openProfile(li.dataset.id));
}

async function openProfile(id) {
  current = id;
  writeForm(await (await api(`/api/studio/profiles/${id}`)).json());
  msg("");
  refreshList();
  if (!$("memPane").hidden) loadMemoryPane();
}

function newProfile() {
  current = null;
  writeForm({ template: "custom" });
  applyTemplate("coach");
  $("template").value = "coach";
  msg("Nuevo perfil: elige plantilla, ajusta y guarda.");
  refreshList();
}

async function save() {
  const data = readForm();
  if (!data.id) return msg("Pon un identificador, por ejemplo «profe-ana».", false);
  if (data.template === "english_teacher" && data.languages.allowed.length < 2)
    return msg("Una profesora de inglés necesita inglés y español permitidos para pronunciar bien ambos.", false);
  if ($("voiceShared").checked && Object.values(data.voice).some((v) => v.engine !== "kokoro"))
    return msg("«Misma voz en ambos idiomas» solo funciona con voces Kokoro.", false);
  try {
    await api(`/api/studio/profiles/${data.id}`, { method: "PUT", body: JSON.stringify(data) });
    current = data.id;
    $("pid").disabled = true;
    msg("Guardado. Ya aparece en la página de llamada.");
    refreshList();
  } catch (e) {
    msg(e.message, false);
  }
}

async function remove() {
  if (!current || !confirm(`¿Eliminar el perfil ${current}? Queda una copia en el historial.`)) return;
  await api(`/api/studio/profiles/${current}`, { method: "DELETE" });
  newProfile();
}

async function preview(box) {
  const [engine, id] = box.querySelector(".vsel").value.split("|");
  const lang = box.dataset.lang;
  try {
    const res = await api("/api/studio/tts-preview", {
      method: "POST",
      body: JSON.stringify({ engine, id, lang, speed: Number(box.querySelector(".vspeed").value) }),
    });
    $("preview").src = URL.createObjectURL(await res.blob());
    $("preview").play();
  } catch (e) {
    msg(e.message, false);
  }
}

// ---------- natural voice ----------
async function designVoice() {
  const id = $("pid").value.trim();
  const description = $("voiceDesign").value.trim();
  if (!id) return msg("Pon primero el identificador del perfil.", false);
  if (description.length < 10) return msg("Describe la voz (edad, origen, timbre, ritmo, personalidad).", false);
  $("designVoice").disabled = true;
  $("designMsg").textContent = "Creando la voz… (~30 s)";
  try {
    const res = await api("/api/studio/voice-design", {
      method: "POST",
      body: JSON.stringify({ profile: id, description, lang: $("designLang").value }),
    });
    $("preview").src = URL.createObjectURL(await res.blob());
    $("preview").play();
    $("designedOn").checked = true;
    $("designMsg").textContent = "Voz creada. Guarda el perfil para usarla en las llamadas.";
  } catch (e) {
    $("designMsg").textContent = "";
    msg(e.message, false);
  } finally {
    $("designVoice").disabled = false;
  }
}

function playDesigned() {
  const id = $("pid").value.trim();
  if (!id) return;
  $("preview").src = `/api/studio/voices/${id}.wav?t=${Date.now()}`;
  $("preview").play().catch(() => msg("Esta voz todavía no se ha creado.", false));
}

// ---------- face forge ----------
const faceUrl = (f) => `/api/studio/faces/${f}`;

function showFaces(files) {
  $("faces").innerHTML = files
    .map((f) => `<img src="${faceUrl(f)}" data-file="${f}" class="${f === chosenFace ? "chosen" : ""}" />`)
    .join("");
  for (const img of $("faces").querySelectorAll("img")) {
    img.addEventListener("click", () => {
      chosenFace = img.dataset.file;
      showFaces(files);
      msg("Cara elegida. Pulsa Guardar para conservarla.");
    });
  }
  $("faceChosen").textContent = chosenFace ? chosenFace.split("/").pop() : "ninguna";
}

async function forge() {
  const data = readForm();
  if (!data.id) return msg("Primero pon un identificador al perfil.", false);
  const btn = $("forge");
  btn.disabled = true;
  $("forgeMsg").className = "msg";
  try {
    const res = await api("/api/studio/forge", {
      method: "POST",
      body: JSON.stringify({
        profile_id: data.id,
        look_prompt: data.look.prompt,
        age: data.identity.age,
        gender: data.identity.gender,
        origin: data.identity.origin,
      }),
    });
    let job = await res.json();
    while (job.status === "queued" || job.status === "running") {
      $("forgeMsg").textContent = `⏳ ${job.step}…`;
      await new Promise((r) => setTimeout(r, 3000));
      job = await (await api(`/api/studio/forge/${job.id}`)).json();
    }
    if (job.status !== "done") throw new Error(job.error || "falló la generación");
    $("forgeMsg").textContent = `Listo en ${job.seconds}s. Haz clic en la que prefieras.`;
    $("forgeMsg").className = "msg ok";
    showFaces(job.files);
  } catch (e) {
    $("forgeMsg").textContent = e.message;
    $("forgeMsg").className = "msg bad";
  } finally {
    btn.disabled = false;
  }
}

// ---------- Memoria tab ----------
const KIND_LABEL = { nivel: "Nivel", preferencia: "Preferencia", error_recurrente: "Error que se repite", plan: "Plan" };

function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) e.append(k);
  return e;
}

function memMsg(text, ok = true) {
  $("memMsg").textContent = text;
  $("memMsg").className = `msg ${ok ? "ok" : "bad"}`;
}

function strengthBar(v) {
  const bar = el("span", { className: "strength", title: `Fuerza del recuerdo: ${Math.round(v * 100)}%` });
  bar.append(el("i", { style: `width:${Math.round(v * 100)}%` }));
  return bar;
}

function showTab(which) {
  $("form").hidden = which !== "profile";
  $("memPane").hidden = which !== "memory";
  $("tabProfile").classList.toggle("active", which === "profile");
  $("tabMemory").classList.toggle("active", which === "memory");
  if (which === "memory") loadMemoryPane();
}

async function loadMemoryPane() {
  const id = current;
  $("memWho").textContent = id || "(perfil nuevo)";
  for (const box of ["memFactsTbl", "memProcs", "memThreads", "memEpisodes", "memArchive"]) $(box).innerHTML = "";
  if (!id) return;
  $("memExport").href = `/api/memory/${id}/export`;
  const mem = await (await api(`/api/memory/${id}`)).json();
  const call = (url, method, body) => api(url, { method, body: body && JSON.stringify(body) }).then(loadMemoryPane)
    .catch((e) => memMsg(e.message, false));

  // facts (editable)
  if (!mem.facts.length) $("memFactsTbl").append(el("p", { className: "hint", textContent: "Todavía no sabe nada de ti." }));
  for (const f of mem.facts) {
    const attr = el("input", { value: f.attribute });
    const val = el("input", { value: f.value });
    const sens = el("input", { type: "checkbox", checked: !!f.sensitive, title: "Tema sensible: no lo menciona si tú no lo traes" });
    const save = el("button", { textContent: "Guardar" });
    const del = el("button", { textContent: "Olvidar", className: "danger" });
    save.onclick = () => call(`/api/memory/${id}/facts/${f.id}`, "PATCH", { attribute: attr.value, value: val.value, sensitive: sens.checked });
    del.onclick = () => call(`/api/memory/${id}/facts/${f.id}`, "DELETE");
    const meta = el("span", { className: "meta" }, strengthBar(f.strength), el("label", {}, sens, " sensible"),
      f.source === "explicit" ? "★ tú lo pediste" : "", save, del);
    $("memFactsTbl").append(el("div", { className: "mem-row" }, attr, val, meta));
  }

  // procedures
  if (!mem.procedures.length) $("memProcs").append(el("p", { className: "hint", textContent: "Nada aún." }));
  for (const p of mem.procedures) {
    const content = el("input", { value: p.content });
    const progress = el("input", { value: p.progress, placeholder: "avance" });
    const save = el("button", { textContent: "Guardar" });
    const del = el("button", { textContent: "Olvidar", className: "danger" });
    save.onclick = () => call(`/api/memory/${id}/procedures/${p.id}`, "PATCH", { content: content.value, progress: progress.value });
    del.onclick = () => call(`/api/memory/${id}/procedures/${p.id}`, "DELETE");
    const left = el("div", {}, el("div", { className: "kind", textContent: KIND_LABEL[p.kind] || p.kind }),
      el("small", { className: "kind", textContent: p.reinforced ? `visto ${p.reinforced + 1} veces` : "" }));
    $("memProcs").append(el("div", { className: "mem-row" }, left, el("div", {}, content, progress),
      el("span", { className: "meta" }, strengthBar(p.strength), save, del)));
  }

  // open threads
  if (!mem.threads.length) $("memThreads").append(el("p", { className: "hint", textContent: "Ninguno." }));
  for (const t of mem.threads) {
    const done = el("button", { textContent: "Resuelto" });
    done.onclick = () => call(`/api/memory/${id}/threads/${t.id}/resolve`, "POST");
    $("memThreads").append(el("div", { className: "mem-row" }, el("b", { textContent: t.topic }),
      el("span", { textContent: t.next_step || "" }), done));
  }

  // calls
  if (!mem.episodes_all.length) $("memEpisodes").append(el("p", { className: "hint", textContent: "Sin llamadas." }));
  for (const e of mem.episodes_all) {
    const del = el("button", { textContent: "Borrar", className: "danger" });
    del.onclick = () => call(`/api/memory/${id}/episodes/${e.id}`, "DELETE");
    const when = new Date(e.ended_at * 1000).toLocaleString("es-MX", { dateStyle: "medium", timeStyle: "short" });
    $("memEpisodes").append(el("div", { className: "mem-ep" },
      el("small", { textContent: `${when}${e.status !== "done" ? " · consolidando…" : ""} ` }), del,
      el("div", { textContent: e.summary || "" })));
  }

  // archive
  $("memArchCount").textContent = mem.facts_archived.length;
  for (const f of mem.facts_archived) {
    $("memArchive").append(el("div", { className: "mem-ep", textContent: `${f.attribute}: ${f.value}` }));
  }
}

async function wipeMemory() {
  if (!current || !confirm(`¿Borrar todo lo que ${current} recuerda de ti? No se puede deshacer.`)) return;
  await api(`/api/memory/${current}`, { method: "DELETE" });
  memMsg("Memoria borrada.");
  loadMemoryPane();
}

// ---------- init ----------
async function init() {
  buildSliders();
  [templates, voices] = await Promise.all([
    (await api("/api/studio/templates")).json(),
    (await api("/api/studio/voices")).json(),
  ]);
  $("template").innerHTML = Object.entries(templates)
    .map(([k, t]) => `<option value="${k}">${t.label}</option>`)
    .join("");
  fillVoiceSelects();

  $("template").addEventListener("change", (e) => applyTemplate(e.target.value));
  $("role").addEventListener("input", () => ($("roleCount").textContent = $("role").value.length));
  $("allowEs").addEventListener("change", updateVoiceVisibility);
  $("allowEn").addEventListener("change", updateVoiceVisibility);
  $("voiceShared").addEventListener("change", updateVoiceVisibility);
  $("defaultLang").addEventListener("change", updateVoiceVisibility);
  for (const box of document.querySelectorAll(".voice")) {
    box.querySelector(".vplay").addEventListener("click", () => preview(box));
  }
  $("designVoice").addEventListener("click", designVoice);
  $("designPlay").addEventListener("click", playDesigned);
  $("newProfile").addEventListener("click", newProfile);
  $("save").addEventListener("click", save);
  $("forge").addEventListener("click", forge);
  $("delete").addEventListener("click", remove);
  $("tabProfile").addEventListener("click", () => showTab("profile"));
  $("tabMemory").addEventListener("click", () => showTab("memory"));
  $("memWipe").addEventListener("click", wipeMemory);

  await refreshList();
  const first = $("profileList").firstElementChild;
  if (first) openProfile(first.dataset.id);
  else newProfile();
}

init().catch((e) => msg(`No se pudo cargar el Estudio: ${e.message}`, false));
