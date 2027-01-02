# Archozy — Transkrip & Terjemah Kajian Kitab (real-time, 100% lokal)

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nevorium/pixel-archozy/blob/main/colab/Archozy_Colab.ipynb)
[![UI Vercel](https://img.shields.io/badge/UI-fushawhisper.vercel.app-black)](https://fushawhisper.vercel.app)

Dengarkan syekh bicara Arab → **teks Arab muncul langsung**, di bawahnya **terjemahan Indonesia**, lalu semuanya tersimpan sebagai catatan yang bisa diunduh (Markdown / SRT / teks).

Semua pemrosesan (ASR + terjemahan) berjalan **di perangkat kamu sendiri**. Audio tidak pernah dikirim ke layanan cloud — aman untuk majelis, hemat kuota, dan tetap jalan walau internet mati.

```
┌──────────────┐   PCM 16 kHz   ┌───────────────────────────────┐
│ Browser/HP   │ ─────────────► │ Server lokal (Python)         │
│ mikrofon +   │   via WebSocket│  VAD → potong kalimat →       │
│ UI transkrip │ ◄───────────── │  Whisper (ASR) → NLLB/LLM     │
└──────────────┘  partial/final └───────────────────────────────┘
```

---

## 1. Jalankan (3 langkah)

Butuh Python 3.9–3.12.

```bash
# 1. dependensi
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. unduh model sekali saja (± 2,2 GB, butuh internet)
python scripts/prepare_models.py --all

# 3. jalankan
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

Buka **http://localhost:8000** di Chrome/Edge/Safari (boleh dari HP di jaringan yang sama: `http://IP-laptop:8000`).

> **Catatan HTTPS & mikrofon.** Browser hanya memberi akses mikrofon pada `localhost` atau HTTPS. Kalau mau merekam dari HP lewat jaringan, pasang HTTPS (lihat bagian *Akses dari HP* di bawah) atau pakai aplikasi desktop.

Tanpa model (mis. server tanpa internet), app otomatis masuk **mode demo** — UI tetap bisa dicoba dengan naskah contoh. Tombol **“Lihat demo”** memutarnya.

---

## 2. Model lokal: mana yang dipakai? (akurasi vs kecepatan)

Ringkasnya — semua bisa diganti dari menu **⚙ Pengaturan** tanpa restart:

| Preset | Model | Kapan dipakai | Real-time di |
| --- | --- | --- | --- |
| `auto` **(default)** | GPU → **large-v3**, CPU → **large-v3-turbo** | otomatis: tak perlu memilih; GPU dapat model penuh, CPU dapat yang cepat | semua perangkat |
| `kitab` | Whisper **large-v3** + jeda 700 ms | **bacaan kitab cepat** (Fath al-Khabir dll): kalimat tidak terpotong, akurasi tertinggi | GPU NVIDIA 6 GB+ (CPU kuat: RTF ~0,5–1) |
| `accurate` | Whisper **large-v3**, int8/float16 | audio bersih, istilah padat; paling akurat di keluarga Whisper | GPU NVIDIA 6 GB+ |
| `turbo` | Whisper **large-v3-turbo**, int8 | kecepatan maksimal; **model distilasi** — akurasi Arab di bawah large-v3 | CPU modern 8 core+ |
| `balanced` | Whisper **medium**, int8 | laptop/HP mini PC pas-pasan | CPU 4 core |
| `fast` | Whisper **small**, int8 | perangkat sangat terbatas, akurasi turun | CPU 2 core |

> **Soal akurasi:** `large-v3-turbo` bukan versi "lebih baru" dari `large-v3`, tapi **versi yang dipangkas** (decoder distilasi). Kalau akurasi Arab terasa kurang, naikkan ke `kitab`/`accurate` — itu lonjakan terbesar sebelum menyentuh model fine-tune.

Untuk **terjemahan** ada tiga jalur lokal:

| Penerjemah | Plus | Minus |
| --- | --- | --- |
| **NLLB-200-distilled-600M** (int8, CPU) | cepat (≈0,1–0,3 s/kalimat), konsisten, tidak “ngarang” | kadang kaku, istilah kitab perlu glossary — **kualitas terendah dari ketiganya** |
| **LLM lokal 7B via llama.cpp** (`llm`) | kualitas paling mendekati penerjemah manusia; paham konteks & glossary | butuh unduhan ±4–5 GB, 1–3 s/kalimat di GPU T4 |
| **LLM lokal via Ollama** (`ollama`) | sama seperti di atas, lebih mudah dipasang di laptop | 0,3–2 s/kalimat, RAM/VRAM besar |

Jalur `llm` memakai API OpenAI-compatible, jadi bisa dilayani llama.cpp server, vLLM, LM Studio, atau Ollama (`/v1`):

```bash
pip install -r requirements-llm.txt
python scripts/serve_llm.py --hf-repo bartowski/Qwen2.5-7B-Instruct-GGUF \
    --hf-file Qwen2.5-7B-Instruct-Q4_K_M.gguf      # sekali: unduh + jalankan server
ARCHOZY_TRANSLATOR=llm ARCHOZY_LLM_URL=http://127.0.0.1:8080 \
    python -m uvicorn server.main:app --port 8000
```

**Akurasi Arab itu soal detail kecil** — ini yang sudah ditangani app:

1. **Segmentasi per kalimat** (VAD, jeda 420 ms). Whisper jauh lebih akurat untuk potongan 2–12 detik daripada satu blok 30 detik.
2. **Hotwords istilah kajian**: daftar istilah (`حديث`, `سند`, `متن`, `فقه`, `إسناد` …) dikirim lewat parameter `hotwords` faster-whisper, sehingga decoding dibiaskan ke kosakata majelis. Ini biasanya menurunkan salah-dengar istilah secara nyata.
3. **Konteks berjalan**: akhir transkrip sebelumnya dikirim sebagai `initial_prompt` (3 kalimat terakhir), jadi istilah yang sudah muncul cenderung konsisten.
4. **Pembersihan halusinasi**: pengulangan frasa pada audio hening dibuang, hasil non-Arab dibuang.
5. **Terjemahan berkonteks**: NLLB menerjemah per kalimat, LLM diberi 3 kalimat sebelumnya + glossary.

> Untuk angka akurasi/kecepatan **di mesin kamu sendiri**, jangan percaya tabel mana pun — ukur:
> ```bash
> python -m server.cli bench rekaman-uji.m4a --preset turbo
> ```
> Output-nya `RTF` (mis. `0.35` = butuh 0,35 detik hitung untuk 1 detik audio). Untuk live, target **RTF < 0,5** agar tidak menumpuk.

Panduan model lengkap (termasuk NeMo FastConformer Arab, spesifikasi VRAM, dan cara memilih) ada di **[docs/MODELS.md](docs/MODELS.md)**.

---

## 3. Fitur

- **Live Arab + Indonesia**: hipotesis sementara muncul saat masih bicara (≈0,6 s), dikunci jadi kalimat final setelah jeda.
- **Mode layar besar** (`C`): tampilan caption raksasa untuk dibaca dari jauh / ditampilkan ke proyektor.
- **Catatan otomatis**: setiap sesi tersimpan di `data/sessions/*.json` lengkap dengan waktu per kalimat.
- **Penanda momen** (`B`): tandai faidah penting saat kajian, ikut terekspor.
- **Ekspor** Markdown / teks / SRT (untuk subtitle video rekaman) / JSON.
- **Arsip + pencarian**, edit judul & catatan, hapus.
- **PWA ringan**: “Install app” di Chrome, atau Add to Home Screen di iPhone.
- **UI bisa dipisah dari server**: host di Vercel, arahkan ke server Colab/laptop lewat URL ngrok (lihat *Deploy*).
- **Keyboard**: `Space` mulai/stop, `B` tandai, `C` layar besar, `F` perbesar teks.
- **CLI** untuk memproses rekaman lama (mp3/m4a) tanpa perlu real-time.

---

## 4. Kalau mau hasil lebih akurat lagi

1. **Mikrofon.** Mic HP 1–2 m dari speaker sudah lumayan; mic clip-on/karaoke Rp100 ribuan memberi lompatan besar. Jangan taruh HP di meja yang bergetar.
2. **Audio bersih.** Matikan AC/kisi-kisi dekat mic; hindari banyak orang bicara bersamaan.
3. **Preset `accurate`** untuk kitab fikih/usul yang istilahnya padat, kalau perangkat kuat.
4. **Tambahkan istilah kajianmu.** Edit `server/data/glossary.json` → masukkan nama kitab, nama ulama, istilah khusus pesantren. Istilah ini masuk ke prompt ASR *dan* panduan penerjemah.
5. **GPU.** Kalau ada NVIDIA (≥6 GB), semuanya otomatis pakai CUDA — latensi turun drastis, sehingga bisa pakai `accurate`.

---

## 5. Akses dari HP (opsional, disarankan)

Browser butuh HTTPS untuk mikrofon. Cara tercepat:

```bash
# opsi A — tunnel cepat (butuh internet sesaat)
npx localtunnel --port 8000      # atau: cloudflared tunnel --url http://localhost:8000

# opsi B — sertifikat lokal
pip install "uvicorn[standard]"
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 -subj "/CN=archozy.local"
python -m uvicorn server.main:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
```

Lalu buka alamat HTTPS itu dari HP. Semua audio tetap diproses di laptop kamu — tunnel hanya mengantar audio dari HP ke laptop.

---

## 6. Deploy: Colab + ngrok + Vercel

Tiga cara. Detail lengkap: **[docs/DEPLOY.md](docs/DEPLOY.md)**.

**A. Lokal penuh** (paling privat) — `uvicorn` di laptop, buka `localhost:8000`.

**B. Google Colab (GPU gratis) + ngrok** — tanpa laptop:

1. Buka `colab/Archozy_Colab.ipynb` (badge di atas) → *Runtime → Change runtime type → T4 GPU*.
2. Tempel ngrok authtoken (gratis di dashboard ngrok), lalu **Run all**.
3. Sel terakhir mencetak `https://xxxx.ngrok-free.app` — buka itu, atau pakai
   `https://fushawhisper.vercel.app/?backend=https://xxxx.ngrok-free.app`.

**C. Laptop + ngrok, UI di Vercel**:

```bash
export NGROK_AUTHTOKEN=xxxxxxxx
python scripts/serve_ngrok.py --preset turbo
```

Tunnel dibuka oleh `scripts/tunnel.py` (CLI `ngrok http` → pyngrok → agen versi lama), jadi error agen ngrok baru seperti `field schemes not found in type config.Endpoint` tidak lagi menghentikan sesi. Rincian & cara manual: [docs/DEPLOY.md → Troubleshooting](docs/DEPLOY.md#troubleshooting-tunnel-ngrok).

### UI di Vercel

`fushawhisper.vercel.app` hanya menghosting **UI statis** (Vercel tidak bisa menjalankan Whisper). Alur pakainya:

1. Jalankan server di Colab/laptop → dapat URL ngrok.
2. Buka UI Vercel → kotak **“Sambungkan ke server rekam”** → tempel URL ngrok → **Sambungkan**.
3. Status kanan atas berubah jadi `large-v3-turbo · GPU` → siap merekam.

URL backend tersimpan di browser (localStorage), bisa juga dipaksa lewat `?backend=...` atau `web/config.js`. Tanpa server, UI tetap hidup: arsip kosong + **demo jalan langsung di browser**.

Redeploy UI: `vercel --prod` dari root repo (proyek Vercel: *Root Directory* `web`, *Output Directory* `out`).

## 7. Konfigurasi

Lewat environment variable (prefix `ARCHOZY_`) atau file `config.json` di root:

```bash
ARCHOZY_ASR_PRESET=accurate \
ARCHOZY_TRANSLATOR=ollama ARCHOZY_OLLAMA_MODEL=qwen2.5:7b-instruct \
ARCHOZY_TARGET_LANG=id \
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `ARCHOZY_ASR_PRESET` | `auto` | `auto` (GPU→accurate, CPU→turbo) / `kitab` / `accurate` / `turbo` / `balanced` / `fast` |
| `ARCHOZY_ASR_MODEL` | — | override nama/path model Whisper (mis. `large-v2`, folder lokal) |
| `ARCHOZY_ASR_ENGINE` | `auto` | `auto` / `faster-whisper` / `nemo` |
| `ARCHOZY_DEVICE` | `auto` | `cpu` / `cuda` |
| `ARCHOZY_LANGUAGE` | `ar` | bahasa sumber ASR |
| `ARCHOZY_USE_HOTWORDS` | `1` | bias decoding ke istilah kajian (glossary) |
| `ARCHOZY_TRANSLATOR` | `auto` | `auto` / `llm` / `ollama` / `nllb` / `none` |
| `ARCHOZY_LLM_URL` | `http://127.0.0.1:8080` | endpoint OpenAI-compatible untuk penerjemah `llm` |
| `ARCHOZY_LLM_MODEL` | `qwen2.5-7b-instruct` | label model (llama.cpp melayani satu model) |
| `ARCHOZY_TARGET_LANG` | `id` | `id` / `en` / `ms` |
| `ARCHOZY_END_SILENCE_MS` | ikut preset (`420`, `kitab`: `700`) | jeda yang menutup satu kalimat (kecil = lebih responsif, risiko kalimat terpotong) |
| `ARCHOZY_PARTIAL_MS` | `620` | interval teks sementara |
| `ARCHOZY_MAX_SEGMENT_MS` | ikut preset (`12000`, `kitab`: `16000`) | batas panjang satu kalimat |
| `ARCHOZY_OLLAMA_URL` | `http://127.0.0.1:11434` | endpoint Ollama |
| `ARCHOZY_DEMO` | `0` | `1` = paksa mode demo |

---

## 8. CLI (rekaman lama → catatan)

```bash
# transkrip + terjemah, simpan Markdown
python -m server.cli transcribe kajian-minggu-lalu.m4a -o kajian.md

# subtitle SRT (Arab + terjemahan)
python -m server.cli transcribe kajian.mp4 -f srt -o kajian.srt

# ukur kecepatan mesinmu
python -m server.cli bench uji-30detik.wav --preset turbo
```

Format audio apa pun yang didukung ffmpeg/PyAV (mp3, m4a, mp4, ogg) bisa langsung dipakai.

---

## 9. Struktur repo

```
server/
  main.py            FastAPI: API, WebSocket, static web
  pipeline.py        sesi live: segmentasi → ASR → terjemah → UI
  audio.py           VAD (WebRTC) + segmenter kalimat
  asr/               engine: faster-whisper (default), NeMo (opsional), demo
  translate/         engine: LLM lokal (OpenAI-compatible), Ollama, NLLB (CT2), none
  glossary.py        istilah kajian: prompt ASR + koreksi ejaan
  text.py            normalisasi Arab/Indonesia, format waktu
  storage.py         simpan sesi + ekspor md/txt/srt/json
  batch.py, cli.py   pemrosesan file & CLI
web/                 UI (tanpa build step): index.html, app.js, backend.js, config.js, styles.css, worklet.js
colab/               notebook Colab (server GPU + tunnel ngrok)
scripts/serve_ngrok.py   laptop + ngrok dalam satu perintah
scripts/tunnel.py    buka tunnel ngrok tahan bentrok versi (CLI → pyngrok → agen lama)
docs/DEPLOY.md       Colab / ngrok / Vercel
scripts/prepare_models.py   unduh & konversi model
tests/               pytest (37 test, jalan tanpa model & tanpa jaringan)
docs/MODELS.md       panduan model & benchmark
```

## 10. Protokol WebSocket (kalau mau bikin klien sendiri)

Server membuka **CORS** (semua origin, tanpa kredensial) supaya UI bisa di-host terpisah dari server.

Kirim: `{"type":"start","mode":"mic"}`, lalu frame **biner PCM16 mono 16 kHz**, lalu `{"type":"stop"}`.
Terima: `ready`, `partial`, `final`, `bookmark`, `saved`, `stopped`, `error`.

## 11. Batasan yang perlu diketahui

- Whisper **bukan** model streaming sejati; teks muncul setelah ±0,4–0,9 detik jeda bicara. Untuk latensi <300 ms, pakai NeMo cache-aware streaming (lihat docs).
- Arab dialek berat (bukan fusha) dan suara berisik menurunkan akurasi — perbaiki di sisi audio.
- NLLB cenderung harfiah; LLM lokal lebih enak dibaca tapi butuh sumber daya lebih.
- Rekaman panjang sangat bergantung pada disiplin memori; satu sesi 2 jam masih aman (audio tidak disimpan, hanya teks).

## 12. Test

```bash
pip install pytest httpx
python -m pytest -q        # 29 test: teks, VAD/segmentasi, storage, WebSocket demo
```

Dibuat untuk pengajian di Yogyakarta — semoga bermanfaat. 🤲
