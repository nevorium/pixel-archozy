# Deploy Archozy — Colab, ngrok, Vercel

Archozy terdiri dari dua bagian yang bisa dipisah:

```
  ┌───────────────────────────────┐         ┌──────────────────────────────────┐
  │  UI statis (web/)             │  HTTPS  │  Server rekam (Python)           │
  │  Vercel / domain sendiri      │ ──────► │  laptop · Colab · VPS            │
  │  fushawhisper.vercel.app      │  WSS    │  Whisper + NLLB, CPU/GPU         │
  └───────────────────────────────┘         └──────────────────────────────────┘
                    ▲                                       ▲
                    └──── dibuka lewat ngrok / port sendiri ┘
```

- **Vercel** hanya menghosting UI (file statis). Vercel **tidak bisa** menjalankan Whisper — serverless function tidak cocok untuk audio streaming + model 1,6 GB.
- **Server rekam** harus jalan di mesin yang punya CPU/GPU (laptop, Colab, VPS).
- Keduanya disambungkan lewat kolom **“Sambungkan ke server rekam”** di UI, atau URL `?backend=...`.

Tiga cara pemakaian:

| Skenario | Yang dijalankan | URL yang dibuka |
| --- | --- | --- |
| **A. Lokal penuh** (paling privat) | `uvicorn` di laptop | `http://localhost:8000` |
| **B. Colab + ngrok** (tanpa laptop) | notebook Colab | URL ngrok, atau UI Vercel + tempel URL ngrok |
| **C. Laptop + ngrok** (bisa dipakai dari HP di majelis) | `scripts/serve_ngrok.py` | UI Vercel + URL ngrok |

---

## A. Google Colab (GPU gratis)

1. Buka notebook: `colab/Archozy_Colab.ipynb`
   - Dari GitHub: `https://colab.research.google.com/github/nevorium/pixel-archozy/blob/main/colab/Archozy_Colab.ipynb`
   - Atau unggah berkasnya ke <https://colab.research.google.com> (File → Upload notebook).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi `NGROK_AUTHTOKEN` (gratis di <https://dashboard.ngrok.com/get-started/your-authtoken>).
4. **Runtime → Run all**. Sel terakhir mencetak:

```
URL APLIKASI : https://abcd-1234-5678.ngrok-free.app
URL + backend: https://fushawhisper.vercel.app/?backend=https://abcd-1234-5678.ngrok-free.app
```

5. Buka salah satu URL → izinkan mikrofon → **Mulai catat**.

Setelan cepat di sel konfigurasi:

| Setelan | Nilai | Kapan |
| --- | --- | --- |
| `ASR_PRESET` | `turbo` | default, T4 GPU: RTF ± 0,05–0,1 |
| | `accurate` | large-v3, akurasi tertinggi, T4 masih sanggup (RTF ± 0,15) |
| `TRANSLATOR` | `nllb` | terjemahan Arab→Indonesia jalan di Colab |
| `DEVICE` | `auto` | pakai GPU bila ada; `cpu` bila CUDA rewel |

Yang perlu diingat:

- Colab gratis memutus runtime setelah ~90 menit tanpa interaksi; simpan/unduh catatan sebelum itu.
- URL ngrok **berubah** setiap kali dijalankan ulang → tempel ulang di UI.
- Audio mikrofon dikirim ke VM Colab. Kalau ingin 100% lokal, pakai skenario A/C.

---

## B. Laptop sendiri + ngrok

```bash
pip install -r requirements.txt -r requirements-tunnel.txt
python scripts/prepare_models.py --all

export NGROK_AUTHTOKEN=xxxxxxxx
python scripts/serve_ngrok.py --preset turbo
```

Skrip mencetak URL ngrok dan URL UI Vercel yang sudah terisi backend. Mikrofon dari HP di majelis akan mengalir ke laptopmu, dan semua pemrosesan tetap di laptop.

Tanpa ngrok (cukup satu jaringan), pakai cara biasa + HTTPS lokal:

```bash
python -m uvicorn server.main:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

---

## C. Vercel (UI saja)

Proyek: **fushawhisper** → `https://fushawhisper.vercel.app`

Repo sudah disiapkan untuk deploy statis:

- `web/vercel.json` → hanya `cleanUrls` + header cache (tanpa build).
- **Root Directory proyek = `web`**, **Output Directory = `out`**, dan Build Command menyalin folder apa adanya:
  `mkdir -p out && for f in *; do [ "$f" != out ] && cp -r "$f" out/; done`
  (tanpa build command, `vercel build` tidak mengumpulkan berkas sama sekali → deploy kosong).
- Frontend memakai `web/backend.js` untuk menentukan alamat server (query `?backend=`, localStorage, atau `web/config.js`).
- Semua permintaan API membawa header `ngrok-skip-browser-warning` supaya tidak kena halaman perantara ngrok.
- Server Python sudah membuka **CORS** untuk semua origin (tanpa kredensial).

### Deploy ulang lewat CLI

```bash
npm i -g vercel
vercel link            # hubungkan folder ke proyek "fushawhisper"
vercel --prod          # deploy
```

### Deploy ulang lewat dashboard

1. Buka proyek **fushawhisper** → *Settings → Build & Development*:

   | Kolom | Nilai |
   | --- | --- |
   | Framework Preset | **Other** |
   | Root Directory | `web` |
   | Build Command | `mkdir -p out && for f in *; do [ "$f" != out ] && cp -r "$f" out/; done` |
   | Output Directory | `out` |
   | Install Command | `echo 'no dependencies'` |

2. Di *Settings → Git* hubungkan `nevorium/pixel-archozy` (branch `main`) supaya tiap push otomatis deploy. Untuk deploy manual tanpa Git, jalankan `vercel --prod` dari root repo (pengaturan di atas tetap dipakai) — atau drag-and-drop folder `web/` di dashboard (tanpa build command).

> Sudah terpasang: `https://fushawhisper.vercel.app` (alias produksi, commit `2634612`).

### Ingin backend default tanpa mengetik URL?

Ubah `web/config.js`:

```js
window.ARCHOZY_BACKEND = "https://abcd-1234.ngrok-free.app";
```

Lalu deploy ulang. Pengguna masih bisa menimpanya lewat menu Pengaturan (disimpan di localStorage browser).

---

## Troubleshooting: tunnel ngrok

### `field schemes not found in type config.Endpoint` (paling sering)

```
PyngrokNgrokHTTPError: ngrok client exception, API returned 400:
{"error_code":103,...,"msg":"invalid endpoint configuration",
 "details":{"err":"yaml: unmarshal errors:\n line 1: field schemes not found in type config.Endpoint"}}
```

Agen ngrok baru menolak field `schemes` yang dikirim `pyngrok.connect()` saat `bind_tls=True`. `scripts/tunnel.py` menanganinya otomatis dengan tiga jalur berurutan:

1. **CLI agen langsung** — `ngrok http <port> --log stdout` (URL dibaca dari log).
2. **pyngrok** — `ngrok.connect(port, "http")` tanpa `bind_tls`.
3. **Agen versi lama** — `pyngrok.install_ngrok(ngrok_version="3.19.1", force=True)`, ulangi jalur 1.

Notebook (`sel 6`) dan `scripts/serve_ngrok.py` sudah memakai helper ini; tidak ada yang perlu diubah. Kalau ingin memaksa versi lain: `ARCHOZY_NGROK_VERSION=3.12.1`.

Helper ini juga menoleransi perbedaan API pyngrok (7.x: `get_ngrok_bin(config)`, 9.x: `installer.get_ngrok_bin()` dan `install_ngrok(ngrok_path, ngrok_version=...)`), jadi jangan menurunkan versi pyngrok secara manual.

Manual, kalau mau langsung tanpa helper:

```python
from pyngrok import installer, conf, ngrok
conf.get_default().ngrok_path = installer.install_ngrok(ngrok_version="3.19.1", force=True)
conf.get_default().auth_token = "TOKEN_NGROK_KAMU"
print(ngrok.connect(8000, "http").public_url)      # tanpa bind_tls / schemes
```

```bash
# atau murni binary ngrok (paling tahan versi)
ngrok config add-authtoken TOKEN_NGROK_KAMU
ngrok http 8000
```

### Penerjemah LLM 7B lokal (opsional, paling akurat)

Jalur ini memakai API OpenAI-compatible, jadi bisa dilayani llama.cpp / vLLM / LM Studio / Ollama `/v1`:

```bash
pip install -r requirements-llm.txt
python scripts/serve_llm.py --hf-repo bartowski/Qwen2.5-7B-Instruct-GGUF \
    --hf-file Qwen2.5-7B-Instruct-Q4_K_M.gguf      # unduh ±4,7 GB + jalankan di :8080

ARCHOZY_TRANSLATOR=llm ARCHOZY_LLM_URL=http://127.0.0.1:8080 \
    python -m uvicorn server.main:app --port 8000
```

Di Colab sudah disiapkan **sel 6b** yang melakukan ini otomatis (set `TRANSLATOR = "llm"` di sel 1). Cek kesiapannya:

```bash
curl -s http://127.0.0.1:8080/v1/models | head -c 200
```

Kalau `/api/health` menampilkan `"translator": "llm", "ready": true` berarti aktif. Tanpa GPU, jalankan dengan `--gpu-layers 0` (CPU) — lebih lambat tetapi tetap jalan.

### `health` menunjukkan `"hotwords": false`

Artinya `faster-whisper` yang terpasang (< 1.1.0) belum punya parameter `hotwords`, sehingga istilah kajian hanya dibantu lewat `initial_prompt`. Perbaiki di sel baru:

```python
!pip install -q -U "faster-whisper>=1.1.0"
```

lalu jalankan ulang sel server. `curl /api/health` harus menampilkan `"hotwords": true`.

### Server sehat tapi UI "tidak bisa tersambung"

- Pastikan authtoken ngrok valid dan **hanya satu agen** online (kuota gratis = 1 sesi).
- URL ngrok gratis **berubah** setiap runtime dijalankan ulang → tempel ulang di kotak *Sambungkan*.
- Buka URL ngrok langsung di tab baru: kalau muncul halaman peringatan ngrok, itu normal; Archozy mengirim `ngrok-skip-browser-warning` untuk API-nya.
- `curl https://<ngrok>/api/health` harus mengembalikan `{"ok": true, "warm": true}`.

---

## Batasan & catatan keamanan

- Server rekam **tanpa autentikasi**. Siapa pun yang tahu URL ngrok dapat mengirim audio dan membaca arsip. Untuk pemakaian pribadi ini biasanya cukup; kalau dipakai rame-rame, tambahkan `.htpasswd`/Cloudflare Access, atau jalankan ngrok dengan `--basic-auth`.
- Arsip tersimpan di mesin server (Colab: hilang saat runtime berhenti). Unduh Markdown/SRT sebelum sesi ditutup.
- `vercel.app` domain gratis: `fushawhisper` hanya bisa dipakai kalau namanya belum diambil akun lain. Kalau bentrok, ganti nama proyek (mis. `fushawhisper-id`) lalu sesuaikan tautannya.
