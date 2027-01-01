/**
 * Resolusi alamat backend Archozy.
 *
 * Tiga mode:
 *  1. Same-origin (default) — server Python dan UI satu tempat (localhost / Colab webview).
 *  2. Remote backend — UI di Vercel, server di Colab/laptop lewat ngrok:
 *       - `?backend=https://xxxx.ngrok-free.app` di URL, atau
 *       - disimpan di localStorage lewat menu Pengaturan, atau
 *       - `window.ARCHOZY_BACKEND` di config.js (hasil build).
 *  3. Tanpa backend — halaman tetap hidup: arsip kosong, demo jalan di browser.
 */

const LS_BACKEND = "archozy.backend";

export function normalizeBackend(url) {
  if (!url) return "";
  let u = String(url).trim().replace(/\/+$/, "");
  if (!/^https?:\/\//i.test(u)) u = "https://" + u;
  try {
    const parsed = new URL(u);
    return `${parsed.protocol}//${parsed.host}${parsed.pathname.replace(/\/+$/, "")}`;
  } catch {
    return "";
  }
}

export function resolveBackend() {
  const params = new URLSearchParams(location.search);
  const fromQuery = params.get("backend") || params.get("api");
  const stored = localStorage.getItem(LS_BACKEND) || "";
  const injected = (typeof window !== "undefined" && window.ARCHOZY_BACKEND) || "";
  const chosen = fromQuery || stored || injected || "";
  return normalizeBackend(chosen);
}

export function saveBackend(url, { remember = true } = {}) {
  const norm = normalizeBackend(url);
  if (remember) {
    if (norm) localStorage.setItem(LS_BACKEND, norm);
    else localStorage.removeItem(LS_BACKEND);
  }
  return norm;
}

export function clearBackend() {
  localStorage.removeItem(LS_BACKEND);
}

export function isRemote() {
  return resolveBackend() !== "";
}

export function apiUrl(path) {
  return resolveBackend() + path;
}

/** Endpoint WebSocket audio, mengikuti backend yang dipilih. */
export function wsEndpoint() {
  const base = resolveBackend();
  if (!base) {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${location.host}/ws`;
  }
  const u = new URL(base);
  const proto = u.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${u.host}/ws`;
}

/**
 * fetch ke backend. Header `ngrok-skip-browser-warning` diperlukan agar
 * ngrok gratis tidak menyisipkan halaman peringatan HTML ke respons API.
 */
export async function apiFetch(path, opts = {}) {
  const headers = new Headers(opts.headers || {});
  headers.set("ngrok-skip-browser-warning", "1");
  return fetch(apiUrl(path), { ...opts, headers });
}

/** Unduh berkas ekspor via blob (aman untuk backend lintas-origin). */
export async function downloadExport(sessionId, fmt, filename) {
  const res = await apiFetch(`/api/sessions/${sessionId}/export?fmt=${encodeURIComponent(fmt)}`);
  if (!res.ok) throw new Error(`Gagal mengunduh (${res.status})`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename || `kajian.${fmt === "md" ? "md" : fmt}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

/** Cek cepat apakah backend hidup. */
export async function pingBackend(timeoutMs = 4000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await apiFetch("/api/health", { signal: ctrl.signal, cache: "no-store" });
    if (!res.ok) return { ok: false, status: res.status };
    return { ok: true, data: await res.json() };
  } catch (err) {
    return { ok: false, error: String(err.message || err) };
  } finally {
    clearTimeout(timer);
  }
}
