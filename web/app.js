/* ============================================================
   Archozy — frontend transkrip & terjemah kajian kitab
   Tanpa framework, tanpa build step. Semua data lokal.
   ============================================================ */

import {
  apiFetch,
  downloadExport,
  isRemote,
  pingBackend,
  resolveBackend,
  saveBackend,
  wsEndpoint,
} from "/backend.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const LS_KEY = "archozy.settings.v1";

const DEFAULTS = {
  preset: "turbo",
  translator: "auto",
  target: "id",
  translatePartials: true,
  arabicSize: 30,
  autoScroll: true,
};

const state = {
  view: "live",
  ws: null,
  recording: false,
  demo: false,
  sessionId: null,
  segments: [],
  partial: { seg: null, ar: "", id: "" },
  bookmarks: [],
  caps: null,
  settings: { ...DEFAULTS },
  timer: { t0: 0, id: null },
  audio: { ctx: null, stream: null, source: null, node: null, gain: null, worklet: false },
  pendingChunks: [],
  ready: false,
  offline: false,      // backend tidak terjangkau (mis. UI Vercel belum disambungkan)
  localDemo: false,    // demo berjalan di browser (tanpa server)
  localTimers: [],
  backend: "",
};

/* ------------------------------ util ------------------------------ */
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function clock(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
function toast(msg, kind = "") {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast " + kind;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (el.hidden = true), 3800);
}
function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(LS_KEY) || "{}");
    state.settings = { ...DEFAULTS, ...saved };
  } catch { state.settings = { ...DEFAULTS }; }
}
function saveSettings() {
  localStorage.setItem(LS_KEY, JSON.stringify(state.settings));
}

/* ------------------------------ status ------------------------------ */
function setStatus(text, kind = "") {
  $("#statusText").textContent = text;
  const pill = $("#statusPill");
  pill.className = "pill " + kind;
}

async function loadCapabilities() {
  state.backend = resolveBackend();
  try {
    const r = await apiFetch("/api/capabilities");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    state.caps = await r.json();
    state.offline = false;
    const box = $("#connectBox");
    if (box) box.hidden = true;
  } catch {
    state.caps = null;
    state.offline = true;
    setStatus(state.backend ? "backend tak terjangkau" : "belum tersambung", "err");
    const box = $("#connectBox");
    if (box) box.hidden = state.recording;
    const target = $("#connectTarget");
    if (target) target.textContent = state.backend || "belum diatur";
    const input = $("#backendInput");
    if (input) input.value = state.backend;
    const drawerInput = $("#backendInputDrawer");
    if (drawerInput && !drawerInput.value) drawerInput.value = state.backend;
    return;
  }
  const a = state.caps.asr || {}, t = state.caps.translate || {};
  const s = state.caps.settings || {};

  // sinkronkan pilihan UI dengan konfigurasi server
  state.settings.preset = s.asr_preset || state.settings.preset;
  state.settings.target = s.target_lang || state.settings.target;
  if (s.translator) state.settings.translator = s.translator;
  if (typeof s.translate_partials === "boolean") state.settings.translatePartials = s.translate_partials;

  $("#selPreset").value = state.settings.preset;
  $("#selTranslator").value = state.settings.translator;
  $("#selTarget").value = state.settings.target;
  $("#chkPartials").checked = state.settings.translatePartials;
  $("#rangeFont").value = state.settings.arabicSize;
  applyArabicSize();

  const engineName = a.demo ? "demo" : (a.cuda ? "GPU" : "CPU");
  if (a.asr_ready && !a.demo) {
    setStatus(`${a.preset_model} · ${engineName}`, "ok");
  } else if (a.demo) {
    setStatus("mode demo", "warn");
  } else {
    setStatus("model belum ada", "warn");
  }

  $("#chipEngine").textContent = a.demo ? "demo" : `${a.preset_model} · ${engineName}`;
  $("#chipTranslator").textContent = t.nllb ? "NLLB lokal" : t.ollama ? `Ollama · ${t.ollama_model}` : "tanpa terjemahan";
  $("#kvEngine").textContent = a.demo ? "demo (naskah contoh)" : `${a.preset_model} / ${a.cuda ? "cuda" : "cpu"}`;
  $("#kvTranslator").textContent = t.nllb ? "NLLB-200" : t.ollama ? "Ollama" : "—";
  $("#engineHint").textContent = a.demo
    ? "Model ASR belum terpasang di server. Pasang dengan: pip install -r requirements.txt lalu jalankan ulang. Untuk sekarang kamu bisa mencoba mode demo."
    : t.nllb || t.ollama
      ? "Semua proses ada di perangkat ini. Tidak ada audio yang dikirim ke internet."
      : "Penerjemah belum siap. Jalankan: python scripts/prepare_models.py --nllb (atau aktifkan Ollama).";

  if (state.caps.runtime) {
    $("#runtimeInfo").textContent = JSON.stringify(state.caps.runtime, null, 2);
  }
  updateExportLinks();
}

/* ------------------------------ view ------------------------------ */
function switchView(view) {
  state.view = view;
  $$(".tab").forEach((b) => b.classList.toggle("is-active", b.dataset.view === view));
  $("#view-live").classList.toggle("is-active", view === "live");
  $("#view-archive").classList.toggle("is-active", view === "archive");
  if (view === "archive") loadSessions();
}

/* ------------------------------ audio ------------------------------ */
async function startMic() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      sampleRate: 16000,
    },
  });
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx({ sampleRate: 16000, latencyHint: "interactive" });
  if (ctx.state === "suspended") await ctx.resume();

  let node = null;
  if (ctx.audioWorklet) {
    try {
      await ctx.audioWorklet.addModule("/worklet.js");
      node = new AudioWorkletNode(ctx, "pcm16");
      node.port.onmessage = (e) => sendAudio(e.data);
      state.audio.worklet = true;
    } catch (err) {
      console.warn("AudioWorklet gagal, pakai fallback:", err);
      node = null;
    }
  }
  if (!node) {
    // Fallback lama: ScriptProcessor (Safari < 14.5 / browser kuno)
    node = ctx.createScriptProcessor(4096, 1, 1);
    const ratio = ctx.sampleRate / 16000;
    let acc = 0, accN = 0, phase = 0, buf = [];
    node.onaudioprocess = (e) => {
      const ch = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < ch.length; i++) {
        acc += ch[i]; accN++; phase++;
        if (phase >= ratio) {
          buf.push(acc / Math.max(1, accN));
          acc = 0; accN = 0; phase = 0;
          if (buf.length >= 1600) {
            const i16 = new Int16Array(buf.length);
            for (let j = 0; j < buf.length; j++) {
              const v = Math.max(-1, Math.min(1, buf[j]));
              i16[j] = v < 0 ? v * 0x8000 : v * 0x7fff;
            }
            buf = [];
            sendAudio(i16.buffer);
          }
        }
      }
    };
  }

  const source = ctx.createMediaStreamSource(stream);
  const gain = ctx.createGain();
  gain.gain.value = 0; // tetap "hidup" tanpa memantulkan suara ke speaker
  source.connect(node);
  node.connect(gain);
  gain.connect(ctx.destination);

  state.audio = { ctx, stream, source, node, gain, worklet: !!ctx.audioWorklet };
}

function stopMic() {
  const a = state.audio;
  try { a.stream && a.stream.getTracks().forEach((t) => t.stop()); } catch {}
  try { a.node && a.node.disconnect(); } catch {}
  try { a.source && a.source.disconnect(); } catch {}
  try { a.ctx && a.ctx.close(); } catch {}
  state.audio = { ctx: null, stream: null, source: null, node: null, gain: null, worklet: false };
}

function sendAudio(buffer) {
  const ws = state.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (!state.ready) {
    if (state.pendingChunks.length < 50) state.pendingChunks.push(buffer);
    return;
  }
  if (ws.bufferedAmount > 512 * 1024) return; // hindari antrean menumpuk
  ws.send(buffer);
}

/* ------------------------------ websocket ------------------------------ */
function connectWS() {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsEndpoint());
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    const t = setTimeout(() => reject(new Error("WebSocket timeout")), 8000);
    ws.onopen = () => { clearTimeout(t); resolve(ws); };
    ws.onerror = () => { clearTimeout(t); reject(new Error("WebSocket error")); };
    ws.onclose = () => {
      if (state.recording) toast("Koneksi ke server terputus", "err");
      state.ready = false;
    };
    ws.onmessage = onServerMessage;
  });
}

function onServerMessage(ev) {
  let msg;
  try { msg = JSON.parse(ev.data); } catch { return; }
  switch (msg.type) {
    case "hello":
      break;
    case "ready": {
      state.ready = true;
      state.sessionId = msg.session_id || null;
      state.demo = msg.mode === "demo";
      $("#kvVad").textContent = msg.vad || "—";
      $("#chipEngine").textContent = msg.engine ? `${msg.engine.model || msg.engine.engine}` : "—";
      $("#chipTranslator").textContent = msg.translate ? (msg.translator?.translator || "aktif") : "dimatikan";
      $("#recLabel").textContent = state.demo ? "Mode demo" : "Merekam";
      if (msg.warning) toast(msg.warning, "err");
      for (const chunk of state.pendingChunks.splice(0)) state.ws.send(chunk);
      break;
    }
    case "partial": {
      state.partial = { seg: msg.seg, ar: msg.ar, id: msg.id || "" };
      renderPartial();
      break;
    }
    case "final": {
      state.partial = { seg: null, ar: "", id: "" };
      renderPartial();
      state.segments.push(msg);
      renderSegment(msg, true);
      updateStats(msg.stats);
      if (msg.latency_ms) $("#chipRtf").hidden = false;
      break;
    }
    case "bookmark": {
      state.bookmarks.push(msg);
      renderBookmarks();
      toast(`Penanda @ ${clock(msg.t)}`);
      break;
    }
    case "saved": {
      state.sessionId = msg.session_id;
      updateExportLinks();
      $("#resultCard").hidden = false;
      $("#resultMeta").textContent = `${msg.segments} kalimat · ${clock(audioSeconds())} audio`;
      break;
    }
    case "stopped": {
      finishUi();
      break;
    }
    case "status":
      if (msg.msg) toast(msg.msg);
      break;
    case "demo_end":
      finishUi();
      break;
    case "error":
      toast(msg.msg || "Terjadi kesalahan", "err");
      break;
    case "pong":
      break;
  }
}

/* ------------------------------ render ------------------------------ */
function renderSegment(seg, isNew = false) {
  const box = $("#transcript");
  const el = document.createElement("article");
  el.className = "seg" + (isNew ? " is-new" : "");
  const terms = (seg.terms || []).slice(0, 3).map((t) => `<span class="seg-term">${esc(t)}</span>`).join("");
  el.innerHTML = `
    <div class="seg-meta">
      <span class="ts">${clock(seg.t0)}</span>
      ${terms}
      ${seg.latency_ms ? `<span class="ts muted">${(seg.latency_ms / 1000).toFixed(2)}s</span>` : ""}
    </div>
    <p class="ar">${esc(seg.ar)}</p>
    ${seg.id ? `<p class="id">${esc(seg.id)}</p>` : `<p class="id empty">(terjemahan tidak aktif)</p>`}
  `;
  box.appendChild(el);
  if (state.settings.autoScroll) box.scrollTop = box.scrollHeight;
  updateCaption(seg.ar, seg.id);
}

function renderPartial() {
  const row = $("#partialRow");
  const has = !!(state.partial.ar && state.partial.ar.trim());
  row.hidden = !has;
  if (!has) return;
  $("#partialAr").textContent = state.partial.ar;
  $("#partialId").textContent = state.partial.id || "";
  const box = $("#transcript");
  if (state.settings.autoScroll) box.scrollTop = box.scrollHeight;
  updateCaption(state.partial.ar, state.partial.id);
}

let captionTimer = null;
function updateCaption(ar, id) {
  if ($("#captionOverlay").hidden) return;
  $("#captionAr").textContent = ar || "…";
  $("#captionId").textContent = id || "";
}

function renderBookmarks() {
  const list = $("#bmList");
  $("#bmCount").textContent = state.bookmarks.length;
  if (!state.bookmarks.length) {
    list.innerHTML = `<li class="muted">Tekan “Tandai” saat ada poin penting.</li>`;
    return;
  }
  list.innerHTML = state.bookmarks
    .map((b) => `<li><span class="ts">${clock(b.t)}</span><span>${esc(b.label)}${b.ar ? `<br><span class="muted" style="font-family:var(--font-ar);direction:rtl;display:block">${esc(b.ar.slice(0, 70))}</span>` : ""}</span></li>`)
    .join("");
}

function updateStats(stats) {
  if (!stats) return;
  $("#kvSegments").textContent = stats.segments ?? state.segments.length;
  $("#kvAudio").textContent = clock(stats.audio_s ?? audioSeconds());
  if (stats.rtf) {
    const chip = $("#chipRtf");
    chip.hidden = false;
    chip.textContent = `RTF ${stats.rtf.toFixed(2)}${stats.rtf < 0.5 ? " · cepat" : stats.rtf > 0.85 ? " · lambat" : ""}`;
    if (stats.rtf > 0.85 && !updateStats._warned) {
      updateStats._warned = true;
      toast("Perangkat kewalahan (RTF > 0.85). Turunkan preset ke balanced/fast, atau tutup aplikasi lain.", "err");
    }
  }
}

function audioSeconds() {
  if (state.demo) return (Date.now() - state.timer.t0) / 1000;
  return (Date.now() - state.timer.t0) / 1000;
}

function startTimer() {
  state.timer.t0 = Date.now();
  clearInterval(state.timer.id);
  state.timer.id = setInterval(() => {
    $("#timer").textContent = clock((Date.now() - state.timer.t0) / 1000);
  }, 500);
  $("#timer").textContent = "00:00";
}
function stopTimer() {
  clearInterval(state.timer.id);
  state.timer.id = null;
}

/* ------------------------------ alur rekam ------------------------------ */
async function start(mode = "mic") {
  if (state.recording) return;

  // Tanpa backend (mis. UI di Vercel yang belum disambungkan ke Colab/ngrok):
  // demo tetap jalan, tapi rekaman asli perlu server.
  if (state.offline) {
    if (mode === "mic") {
      toast("Belum tersambung ke server rekam. Isi URL ngrok/Colab dulu.", "err");
      const box = $("#connectBox");
      if (box) {
        box.hidden = false;
        $("#backendInput")?.focus();
      } else {
        openDrawer(true);
      }
      return;
    }
    startLocalDemo();
    return;
  }

  // kalau server belum punya model ASR, jangan minta mikrofon: putar demo saja
  if (state.caps?.asr?.demo && mode === "mic") {
    mode = "demo";
    toast("Model ASR belum terpasang — memutar demo. Lihat README untuk memasang model.");
  }
  if (!navigator.mediaDevices?.getUserMedia && mode !== "demo") {
    toast("Browser tidak mendukung mikrofon. Coba Chrome/Edge terbaru.", "err");
    return;
  }
  $("#btnRecord").disabled = true;
  try {
    if (mode === "mic") {
      await startMic();
    }
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
      await connectWS();
    }
    state.ready = false;
    state.segments = [];
    state.bookmarks = [];
    state.partial = { seg: null, ar: "", id: "" };
    $("#transcript").innerHTML = "";
    $("#emptyState")?.remove();
    renderPartial();
    renderBookmarks();
    $("#resultCard").hidden = true;
    $("#chipRtf").hidden = true;
    $("#kvSegments").textContent = "0";
    document.body.classList.add("is-recording");
    state.recording = true;
    clearTimeout(stop._watchdog);
    const cbox = $("#connectBox");
    if (cbox) cbox.hidden = true;
    state.demo = mode === "demo";
    $("#recLabel").textContent = mode === "demo" ? "Mode demo" : "Menyambungkan…";
    $("#recBtnLabel").textContent = "Stop";
    startTimer();
    state.ws.send(JSON.stringify({
      type: "start",
      mode,
      title: `Kajian ${new Date().toLocaleString("id-ID", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" })}`,
      translate: state.settings.translator !== "none",
    }));
  } catch (err) {
    console.error(err);
    toast(err.name === "NotAllowedError" ? "Izin mikrofon ditolak. Aktifkan di pengaturan browser." : `Gagal mulai: ${err.message}`, "err");
    stopMic();
    document.body.classList.remove("is-recording");
    state.recording = false;
    $("#recBtnLabel").textContent = "Mulai";
    stopTimer();
  } finally {
    $("#btnRecord").disabled = false;
  }
}

async function stop() {
  if (!state.recording) return;
  if (state.localDemo) {
    stopLocalDemo();
    return;
  }
  state.recording = false; // cegah klik ganda; UI penuh ditutup oleh pesan "stopped"
  $("#btnRecord").disabled = true;
  $("#recLabel").textContent = "Menyimpan…";
  $("#recBtnLabel").textContent = "Simpan…";
  try {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "stop" }));
    }
  } catch {}
  stopMic(); // mikrofon langsung dimatikan, sisa decode tetap diselesaikan server
  clearTimeout(stop._watchdog);
  stop._watchdog = setTimeout(() => {
    if (state.ws) {
      toast("Server lama menyimpan — transkrip tetap aman di arsip", "err");
      finishUi();
    }
  }, 30000);
}

/* ---------------- demo tanpa server (jalan di browser) ---------------- */
const LOCAL_DEMO = [
  ["الحمد لله رب العالمين، والصلاة والسلام على أشرف الأنبياء والمرسلين", "Segala puji bagi Allah, Tuhan semesta alam, dan salawat serta salam untuk nabi dan rasul yang paling mulia."],
  ["أما بعد، فإن أصدق الحديث كتاب الله، وخير الهدي هدي محمد صلى الله عليه وسلم", "Amma ba'du, sesungguhnya sebenar-benar perkataan adalah kitab Allah, dan sebaik-baik petunjuk adalah petunjuk Muhammad ﷺ."],
  ["في مجلسنا هذا سنتحدث عن علم مصطلح الحديث إن شاء الله", "Dalam majelis kita ini, kita akan membahas ilmu mustalah hadis, insyaallah."],
  ["الحديث هو ما أضيف إلى النبي صلى الله عليه وسلم من قول أو فعل أو تقرير", "Hadis adalah segala yang disandarkan kepada Nabi ﷺ, baik berupa ucapan, perbuatan, maupun ketetapan."],
  ["وأما السند فهو سلسلة الرجال الموصلة إلى المتن", "Adapun sanad, ia adalah rangkaian para perawi yang menyampaikan kepada matan."],
  ["والمتن هو كلام النبي صلى الله عليه وسلم الذي ينتهي إليه السند", "Sedangkan matan adalah sabda Nabi ﷺ yang menjadi ujung sanad."],
  ["ثم ينقسم الحديث باعتبار قوته إلى صحيح وحسن وضعيف", "Kemudian hadis dibagi dari sisi kekuatannya menjadi sahih, hasan, dan daif."],
];

function startLocalDemo() {
  state.localDemo = true;
  state.demo = true;
  state.recording = true;
  state.segments = [];
  state.bookmarks = [];
  state.partial = { seg: null, ar: "", id: "" };
  $("#transcript").innerHTML = "";
  $("#emptyState")?.remove();
  $("#resultCard").hidden = true;
  document.body.classList.add("is-recording");
  $("#recLabel").textContent = "Mode demo (browser)";
  $("#recBtnLabel").textContent = "Stop";
  startTimer();
  renderBookmarks();
  renderPartial();

  const wait = (ms) => new Promise((res) => {
    const t = setTimeout(res, ms);
    state.localTimers.push(t);
  });

  (async () => {
    for (let i = 0; i < LOCAL_DEMO.length && state.localDemo; i++) {
      const [ar, idText] = LOCAL_DEMO[i];
      const words = ar.split(" ");
      const idWords = idText.split(" ");
      for (let k = 1; k <= words.length && state.localDemo; k++) {
        await wait(105);
        state.partial = { seg: i, ar: words.slice(0, k).join(" "), id: idWords.slice(0, Math.ceil((k / words.length) * idWords.length)).join(" ") };
        renderPartial();
      }
      if (!state.localDemo) return;
      const seg = { seg: i, t0: audioSeconds() - 2.4, ar, id: idText, terms: [] };
      state.partial = { seg: null, ar: "", id: "" };
      renderPartial();
      state.segments.push(seg);
      renderSegment(seg, true);
      updateStats({ segments: state.segments.length, audio_s: audioSeconds() });
      await wait(600);
    }
    if (state.localDemo) {
      toast("Demo selesai — sambungkan ke server untuk merekam sungguhan");
      stopLocalDemo();
    }
  })();
}

function stopLocalDemo() {
  state.localDemo = false;
  state.localTimers.forEach(clearTimeout);
  state.localTimers = [];
  finishUi();
}

function finishUi() {
  clearTimeout(stop._watchdog);
  state.recording = false;
  $("#btnRecord").disabled = false;
  state.ready = false;
  document.body.classList.remove("is-recording");
  $("#recBtnLabel").textContent = "Mulai";
  $("#recLabel").textContent = $("#transcript").children.length ? "Selesai" : "Siap merekam";
  stopTimer();
  renderPartial();
  const ws = state.ws;
  state.ws = null;
  if (ws) {
    // beri waktu pesan "saved" terakhir sampai sebelum socket ditutup
    setTimeout(() => {
      try { ws.onclose = null; ws.close(); } catch {}
    }, 800);
  }
  if (state.sessionId && !state.offline) {
    $("#resultCard").hidden = false;
    $("#resultMeta").textContent = `${state.segments.length} kalimat · ${clock(audioSeconds())} audio`;
    updateExportLinks();
  }
}

function updateExportLinks() {
  const id = state.sessionId;
  if (!id) return;
  $("#dlMd").dataset.sid = id;
  $("#dlTxt").dataset.sid = id;
  $("#dlSrt").dataset.sid = id;
}

/* ------------------------------ arsip ------------------------------ */
async function loadSessions(q = "") {
  const r = await apiFetch(`/api/sessions?q=${encodeURIComponent(q)}`);
  const data = await r.json();
  const list = $("#sessionList");
  if (!data.sessions.length) {
    list.innerHTML = `<p class="muted">Belum ada catatan. Rekam kajian pertama kamu di tab Live.</p>`;
    return;
  }
  list.innerHTML = data.sessions.map((s) => `
    <article class="session-item" data-id="${esc(s.id)}">
      <div class="row1">
        <span class="title">${esc(s.title)}</span>
        <span class="when">${esc((s.created || "").replace("T", " ").slice(0, 16))}</span>
      </div>
      <div class="preview">${esc(s.preview || "—")}</div>
      <div class="meta">
        <span>${s.segments} kalimat</span>
        <span>${clock(s.duration)}</span>
        <span>${esc((s.engine || "").split(":")[0])}</span>
        ${s.bookmarks ? `<span>${s.bookmarks} penanda</span>` : ""}
      </div>
    </article>`).join("");
  $$(".session-item").forEach((el) => el.addEventListener("click", () => openSession(el.dataset.id)));
}

async function openSession(id) {
  const r = await apiFetch(`/api/sessions/${id}`);
  if (!r.ok) return toast("Sesi tidak ditemukan", "err");
  const s = await r.json();
  const det = $("#sessionDetail");
  det.hidden = false;
  det.innerHTML = `
    <div class="detail-head">
      <input id="detailTitle" value="${esc(s.title || "")}" />
      <button class="btn tiny" data-export="md" data-sid="${s.id}">Markdown</button>
      <button class="btn tiny" data-export="txt" data-sid="${s.id}">Teks</button>
      <button class="btn tiny" data-export="srt" data-sid="${s.id}">SRT</button>
      <button class="btn tiny ghost" id="btnDelete">Hapus</button>
      <button class="btn tiny ghost" id="btnCloseDetail">Tutup</button>
    </div>
    <div class="meta muted small">${esc((s.created || "").replace("T", " "))} · ${clock(s.duration)} · ${s.segments.length} kalimat · ${esc(s.engine || "")} + ${esc(s.translator || "")}</div>
    <textarea class="notes-area" id="detailNotes" placeholder="Catatan tambahan, faidah, atau PR…">${esc(s.notes || "")}</textarea>
    <div class="detail-body">
      ${s.segments.map((g) => `
        <div class="detail-seg">
          <div class="seg-meta"><span class="ts">${clock(g.t0)}</span>${(g.terms || []).slice(0, 3).map((t) => `<span class="seg-term">${esc(t)}</span>`).join("")}</div>
          <p class="ar">${esc(g.ar)}</p>
          ${g.id ? `<p class="id">${esc(g.id)}</p>` : ""}
        </div>`).join("")}
    </div>`;
  det.scrollIntoView({ behavior: "smooth", block: "start" });

  $$("[data-export]", det).forEach((btn) => {
    btn.onclick = async () => {
      try {
        await downloadExport(btn.dataset.sid, btn.dataset.export, `${(s.title || "kajian").slice(0, 60)}.${btn.dataset.export === "md" ? "md" : btn.dataset.export}`);
        toast("Berkas diunduh");
      } catch (err) {
        toast(`Gagal mengunduh: ${err.message}`, "err");
      }
    };
  });
  $("#btnCloseDetail").onclick = () => (det.hidden = true);
  $("#btnDelete").onclick = async () => {
    if (!confirm("Hapus catatan ini permanen?")) return;
    await apiFetch(`/api/sessions/${s.id}`, { method: "DELETE" });
    det.hidden = true;
    loadSessions($("#searchInput").value);
    toast("Catatan dihapus");
  };
  const saveMeta = async () => {
    await apiFetch(`/api/sessions/${s.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: $("#detailTitle").value, notes: $("#detailNotes").value }),
    });
    toast("Tersimpan");
    loadSessions($("#searchInput").value);
  };
  $("#detailTitle").onchange = saveMeta;
  $("#detailNotes").onblur = saveMeta;
}

/* ------------------------------ pengaturan ------------------------------ */
function applyArabicSize() {
  document.documentElement.style.setProperty("--ar-size", state.settings.arabicSize + "px");
}

function bumpFont(delta) {
  state.settings.arabicSize = Math.min(46, Math.max(18, state.settings.arabicSize + delta));
  $("#rangeFont").value = state.settings.arabicSize;
  applyArabicSize();
  saveSettings();
}

async function pushServerSettings(patch) {
  try {
    const r = await apiFetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await r.json();
    if (data.ok) {
      toast("Pengaturan disimpan — berlaku pada sesi berikutnya");
      setTimeout(loadCapabilities, 900);
    }
  } catch {
    toast("Gagal menyimpan pengaturan", "err");
  }
}

function openDrawer(open) {
  $("#drawer").hidden = !open;
  $("#drawerBackdrop").hidden = !open;
}

/* ------------------------------ events ------------------------------ */
function wire() {
  $$(".tab").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $("#btnSettings").onclick = () => openDrawer(true);
  $("#drawerClose").onclick = () => openDrawer(false);
  $("#drawerBackdrop").onclick = () => openDrawer(false);

  $("#btnRecord").onclick = () => (state.recording ? stop() : start("mic"));
  $("#btnStartHero").onclick = () => start("mic");
  $("#btnDemo").onclick = () => start("demo");

  $("#btnBookmark").onclick = () => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN && state.recording) {
      state.ws.send(JSON.stringify({ type: "bookmark", label: prompt("Label penanda:", "Poin penting") || "Poin penting" }));
    } else {
      toast("Mulai rekam dulu untuk menandai momen");
    }
  };

  $("#btnFontUp").onclick = () => bumpFont(2);
  $("#btnFontDown").onclick = () => bumpFont(-2);

  $("#btnCaption").onclick = () => {
    const ov = $("#captionOverlay");
    ov.hidden = !ov.hidden;
  };
  $("#captionClose").onclick = () => ($("#captionOverlay").hidden = true);

  // --- sambungkan ke backend (Colab/ngrok) ---
  const connectTo = async (raw) => {
    const norm = saveBackend(raw);
    if (!norm) {
      toast("URL kosong — memakai server yang sama dengan halaman ini");
    }
    state.backend = norm;
    $("#connectStatus").textContent = "Menguji koneksi…";
    const ping = await pingBackend();
    if (ping.ok) {
      $("#connectStatus").textContent = "Tersambung ✓";
      toast("Tersambung ke server rekam");
      await loadCapabilities();
      if (state.view === "archive") loadSessions();
    } else {
      $("#connectStatus").textContent = `Gagal: ${ping.error || "backend tidak merespons"}`;
      toast("Backend tidak merespons. Cek URL ngrok & pastikan server Colab masih jalan.", "err");
      loadCapabilities();
    }
  };
  $("#btnConnect").onclick = () => connectTo($("#backendInput").value);
  $("#backendInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") connectTo($("#backendInput").value);
  });
  $("#btnConnectDemo").onclick = () => start("demo");

  // --- tombol ekspor di kartu hasil ---
  [["#dlMd", "md"], ["#dlTxt", "txt"], ["#dlSrt", "srt"]].forEach(([sel, fmt]) => {
    $(sel).onclick = async () => {
      const sid = $(sel).dataset.sid || state.sessionId;
      if (!sid) return toast("Belum ada sesi tersimpan", "err");
      try {
        await downloadExport(sid, fmt, `kajian-${sid}.${fmt}`);
        toast("Berkas diunduh");
      } catch (err) {
        toast(`Gagal mengunduh: ${err.message}`, "err");
      }
    };
  });
  $("#btnOpenArchiveTop")?.addEventListener("click", () => switchView("archive"));
  $("#btnSaveBackend").onclick = () => connectTo($("#backendInputDrawer").value);
  $("#btnResetBackend").onclick = async () => {
    saveBackend("", { remember: true });
    $("#backendInputDrawer").value = "";
    toast("Kembali ke server bawaan halaman");
    await loadCapabilities();
  };

  $("#btnCopy").onclick = async () => {
    const text = state.segments.map((s) => `${s.ar}\n${s.id || ""}`).join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      toast("Transkrip disalin");
    } catch { toast("Browser menolak akses clipboard", "err"); }
  };
  $("#btnOpenArchive").onclick = () => switchView("archive");

  $("#selPreset").onchange = (e) => { state.settings.preset = e.target.value; saveSettings(); pushServerSettings({ asr_preset: e.target.value }); };
  $("#selTranslator").onchange = (e) => { state.settings.translator = e.target.value; saveSettings(); pushServerSettings({ translator: e.target.value }); };
  $("#selTarget").onchange = (e) => { state.settings.target = e.target.value; saveSettings(); pushServerSettings({ target_lang: e.target.value }); };
  $("#chkPartials").onchange = (e) => { state.settings.translatePartials = e.target.checked; saveSettings(); pushServerSettings({ translate_partials: e.target.checked }); };
  $("#rangeFont").oninput = (e) => { state.settings.arabicSize = +e.target.value; applyArabicSize(); saveSettings(); };

  // auto-scroll hanya saat pengguna masih di dasar transkrip
  $("#transcript").addEventListener("scroll", () => {
    const el = $("#transcript");
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
    state.settings.autoScroll = nearBottom;
  });

  let searchTimer = null;
  $("#searchInput").oninput = (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadSessions(e.target.value), 250);
  };

  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, textarea, select")) return;
    if (e.code === "Space") { e.preventDefault(); state.recording ? stop() : start("mic"); }
    else if (e.key.toLowerCase() === "b") $("#btnBookmark").click();
    else if (e.key.toLowerCase() === "c") $("#captionOverlay").hidden = !$("#captionOverlay").hidden;
    else if (e.key.toLowerCase() === "f") bumpFont(2);
    else if (e.key === "Escape") { $("#captionOverlay").hidden = true; openDrawer(false); }
  });

  window.addEventListener("beforeunload", (e) => {
    if (state.recording) { e.preventDefault(); e.returnValue = ""; }
  });
}

/* ------------------------------ boot ------------------------------ */
(async function boot() {
  loadSettings();
  wire();
  applyArabicSize();
  if (resolveBackend()) {
    $("#backendInput").value = resolveBackend();
    $("#backendInputDrawer").value = resolveBackend();
  }
  await loadCapabilities();
  if (state.offline) {
    const banner = document.createElement("div");
    banner.className = "hint";
    banner.style.marginTop = "14px";
    banner.innerHTML = isRemote()
      ? "UI ini terpisah dari server rekam. Jalankan server di Colab/laptop, lalu tempel URL ngrok-nya di kotak <b>Sambungkan</b>."
      : "Server rekam belum tersambung. Jalankan <code>python -m uvicorn server.main:app</code> di laptop atau notebook Colab, lalu tempel URL ngrok-nya di kotak <b>Sambungkan</b>.";
    $("#emptyState")?.appendChild(banner);
  }
  if (state.caps && (!state.caps.asr?.asr_ready || state.caps.asr?.demo)) {
    const banner = document.createElement("div");
    banner.className = "hint";
    banner.style.marginTop = "14px";
    banner.innerHTML = "Model ASR belum terpasang di server. Jalankan <code>pip install -r requirements.txt</code> lalu <code>python scripts/prepare_models.py</code>. Sementara itu, coba <b>Lihat demo</b>.";
    $("#emptyState")?.appendChild(banner);
  }
  setInterval(loadCapabilities, 30000);
})();
