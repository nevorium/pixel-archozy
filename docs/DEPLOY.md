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
   - Dari GitHub: `https://colab.research.google.com/github/nevorium/pixel-archozy/blob/arena/b4f25f69-pixel-archozy/colab/Archozy_Colab.ipynb`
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

2. Di *Settings → Git* hubungkan `nevorium/pixel-archozy` (branch `arena/b4f25f69-pixel-archozy`) supaya tiap push otomatis deploy. Untuk deploy manual tanpa Git, jalankan `vercel --prod` dari root repo (pengaturan di atas tetap dipakai) — atau drag-and-drop folder `web/` di dashboard (tanpa build command).

> Sudah terpasang: `https://fushawhisper.vercel.app` (alias produksi, commit `2634612`).

### Ingin backend default tanpa mengetik URL?

Ubah `web/config.js`:

```js
window.ARCHOZY_BACKEND = "https://abcd-1234.ngrok-free.app";
```

Lalu deploy ulang. Pengguna masih bisa menimpanya lewat menu Pengaturan (disimpan di localStorage browser).

---

## Batasan & catatan keamanan

- Server rekam **tanpa autentikasi**. Siapa pun yang tahu URL ngrok dapat mengirim audio dan membaca arsip. Untuk pemakaian pribadi ini biasanya cukup; kalau dipakai rame-rame, tambahkan `.htpasswd`/Cloudflare Access, atau jalankan ngrok dengan `--basic-auth`.
- Arsip tersimpan di mesin server (Colab: hilang saat runtime berhenti). Unduh Markdown/SRT sebelum sesi ditutup.
- `vercel.app` domain gratis: `fushawhisper` hanya bisa dipakai kalau namanya belum diambil akun lain. Kalau bentrok, ganti nama proyek (mis. `fushawhisper-id`) lalu sesuaikan tautannya.
