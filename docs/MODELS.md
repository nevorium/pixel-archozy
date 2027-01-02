# Panduan Model Lokal — Archozy

Dokumen ini menjelaskan **model mana yang dipakai, kenapa, dan cara menukarnya** tanpa menyentuh kode. Semua angka di sini adalah **kisaran tipikal** untuk audio ceramah Arab fusha yang bersih di CPU/GPU umum — bukan janji. Ukur sendiri dengan:

```bash
python -m server.cli bench rekaman-uji.m4a --preset turbo
python -m server.cli bench rekaman-uji.m4a --preset accurate
```

`RTF` (real-time factor) = detik komputasi ÷ detik audio.
- `RTF 0,2` → 5× lebih cepat dari real-time (sangat nyaman untuk live)
- `RTF 0,5` → masih aman
- `RTF > 0,9` → antrean akan menumpuk; turunkan preset atau pakai GPU

---

## 1. ASR (Arab → teks)

### Keluarga Whisper (default)

| Model | Ukuran unduh | Arab (fusha, audio bersih) | RTF CPU 8 core (int8) | RTF GPU (RTX 3060) | Catatan |
| --- | --- | --- | --- | --- | --- |
| `large-v3` | ± 3,1 GB | paling akurat di keluarga Whisper | ≈ 0,8–1,3 | ≈ 0,05–0,1 | pakai kalau ada GPU |
| `large-v3-turbo` | ± 1,6 GB | decoder distilasi: cepat, lebih sering salah di istilah langka | ≈ 0,25–0,45 | ≈ 0,03–0,06 | dipakai `auto` saat CPU, atau preset `turbo` |
| `medium` | ± 1,5 GB | cukup; lebih sering salah pada harakat/istilah | ≈ 0,15–0,3 | ≈ 0,02 | laptop 4 core |
| `small` | ± 480 MB | kasar, hanya untuk gist | ≈ 0,08–0,15 | — | perangkat sangat lemah |

**Untuk bacaan kitab cepat, `large-v3` penuh hampir selalu lebih baik daripada `turbo`.** Preset `kitab` melakukan tiga hal sekaligus: model besar, jeda 700 ms (pembaca kitab tidak berhenti 0,42 detik), dan segmen maksimum 16 detik supaya satu kalimat utuh.

Kalau masih kurang, **jangan menebak — ukur**:

```bash
# rekam 1–2 menit bacaan, buat transkrip manualnya, lalu bandingkan
python scripts/bench_asr.py --audio rekam.m4a --ref transkrip-manual.txt \
    --models large-v3-turbo,large-v3,models/whisper-ar-finetuned
```

Keluarannya WER (kata salah), CER (karakter salah), dan RTF (kecepatan) per model, dihitung pada teks ternormalisasi (tanpa harakat, varian alif/ya diseragamkan) — adil untuk dibandingkan. Pemenangnya dipakai lewat:

```bash
export ARCHOZY_ASR_MODEL=models/whisper-ar-finetuned
export ARCHOZY_ASR_PRESET=kitab
```

Kandidat model fine-tune (unduh + konversi otomatis ke CTranslate2):

```bash
python scripts/prepare_models.py --list-asr
python scripts/prepare_models.py --asr-hf Abu-Dju/whisper-large-v3-ar     # Qur'an + Hadis + MSA
python scripts/prepare_models.py --asr-hf wasimlhr/whisper-quran-v1       # khusus bacaan Qur'an
```

Laporan model card: `Abu-Dju/whisper-large-v3-ar` mencatat WER Qur'an ≈ 0,33% vs 3,50% untuk `large-v3` zero-shot, dan MSA broadcast ≈ 9,52% vs 10,85%. **Tetapi** model yang kuat di bacaan ayat belum tentu unggul di prosa fikih berharakat seperti Fath al-Khabir — karena itu `bench_asr.py` ada.

Hal yang perlu diketahui:

- **`distil-whisper` jangan dipakai di sini**: varian itu hanya bahasa Inggris.
- `large-v3` dan `turbo` sama-sama multibahasa; `turbo` = decoder yang dipangkas, jadi lebih cepat dengan penurunan akurasi kecil. Untuk kajian, perbedaannya biasanya berupa salah tulis istilah langka.
- Whisper **tidak** mengeluarkan harakat penuh dan kadang menormalkan ejaan. Teks yang dihasilkan tanpa harakat itu wajar untuk transkrip kajian.
- Whisper cenderung **halusinasi** pada keheningan panjang (mengulang kalimat). Archozy memotong audio dengan VAD dan membuang hasil non-Arab/pengulangan, jadi masalah ini jauh berkurang.

### NVIDIA NeMo FastConformer (opsional, eksperimental)

Model: `nvidia/stt_ar_fastconformer_hybrid_large_pc` — dilatih khusus untuk Arab (MSA + sebagian dialek), sudah mengeluarkan tanda baca & kapitalisasi.

```bash
pip install -r requirements-optional.txt        # menarik nemo_toolkit[asr] + torch
ARCHOZY_ASR_ENGINE=nemo python -m uvicorn server.main:app --port 8000
```

- **Plus**: pada audio bersih, akurasi istilah Arab sering lebih baik dari Whisper; ukuran model ± 460 M parameter (jauh lebih ringan dari large-v3).
- **Minus**: butuh `torch` (unduhan besar), API NeMo lebih rewel; engine ini di Archozy memproses **per kalimat** (bukan streaming cache-aware), jadi latensinya mirip Whisper.
- Kalau ingin latensi <300 ms, NeMo menyediakan model *cache-aware streaming* untuk beberapa bahasa; integrasinya bisa ditambahkan di `server/asr/nemo_engine.py` (antarmukanya hanya `transcribe()`).

### Model lain yang bisa dipasang (tanpa ubah kode)

`ARCHOZY_ASR_MODEL` menerima nama HuggingFace (format CTranslate2) atau path folder lokal:

```bash
# fine-tune komunitas untuk Arab, mis. model hasil fine-tune di HF dengan format CT2
ARCHOZY_ASR_MODEL=/path/ke/model-ct2 python -m uvicorn server.main:app --port 8000
```

Model fine-tune Arab (banyak tersedia di HuggingFace) biasanya menaikkan akurasi istilah secara signifikan kalau audionya mirip dengan data latihnya (mis. rekaman mimbar).

---

## 2. Penerjemah (Arab → Indonesia)

| Penerjemah | Model | Latensi per kalimat | RAM | Kualitas |
| --- | --- | --- | --- | --- |
| **NLLB-200-distilled-600M** int8 (CPU) | `facebook/nllb-200-distilled-600M` → CT2 | ≈ 0,1–0,3 s | ± 0,9 GB | setia pada teks, kadang kaku; istilah perlu glossary |
| **NLLB-200 1.3B** (kalau RAM lega) | konversi sendiri | ≈ 0,3–0,7 s | ± 1,8 GB | lebih halus dari 600M |
| **LLM lokal (Ollama)**, mis. `qwen2.5:7b-instruct` / `gemma3:4b` | Q4 | ≈ 0,3–2 s | 4–8 GB | paling enak dibaca, paham konteks & glossary |
| LLM lokal 14B+ (GPU 12 GB+) | Q4 | ≈ 1–3 s | 10 GB+ | mendekati penerjemah manusia untuk teks keagamaan |

Mengaktifkan Ollama:

```bash
ollama pull qwen2.5:7b-instruct
ARCHOZY_TRANSLATOR=ollama ARCHOZY_OLLAMA_MODEL=qwen2.5:7b-instruct \
  python -m uvicorn server.main:app --port 8000
```

Catatan penting: **LLM kecil bisa “menambah tafsir”**. Prompt di `server/translate/ollama.py` sudah memaksa “hanya terjemahan, jangan menambah penjelasan”, dan hasilnya masih melewati koreksi ejaan KBBI. Untuk akurasi makna yang bisa dipertanggungjawabkan, NLLB lebih aman; untuk kenyamanan membaca, LLM lebih enak.

### Glossary = pendongkrak termurah

`server/data/glossary.json` berisi tiga bagian:

- `prompt_terms` → istilah Arab yang dikirim ke Whisper lewat `hotwords` (membiaskan decoding). Dibatasi 24 istilah karena berbagi anggaran prompt dengan konteks berjalan.
- `terms` → padanan istilah untuk panduan LLM + badge di UI.
- `indonesian_fixups` → ejaan baku (hadits→hadis, sholat→salat, dst).

Tambahkan nama kitab, nama ulama, dan istilah khusus pesantrenmu di situ. Kalau `hotwords` justru membuat model “memaksakan” istilah yang tidak diucapkan, matikan dengan `ARCHOZY_USE_HOTWORDS=0`. Ini biasanya memberi perbaikan yang lebih terasa daripada naik dari `turbo` ke `large-v3`.

---

## 3. Kebutuhan perangkat (perkiraan)

| Skenario | Perangkat | Setelan |
| --- | --- | --- |
| Laptop biasa (i5/Ryzen 5, 8 GB RAM, tanpa GPU) | CPU 4–8 core | `turbo` + NLLB 600M, RTF ± 0,4 |
| Mini PC / laptop gaming (16 GB RAM) | CPU 8+ core | `turbo` atau `accurate` + NLLB |
| Ada GPU NVIDIA 6–8 GB | CUDA | `accurate` + NLLB CUDA, RTF < 0,15 |
| GPU 12 GB+ | CUDA | `large-v3` float16 + Ollama 7B–8B |
| HP (lewat browser) | — | audio dikirim ke server di laptop; HP hanya UI |

RAM yang dipakai saat live: model ASR (int8: 0,6–1,7 GB) + NLLB int8 (± 0,9 GB) + buffer audio beberapa MB. **Audio tidak disimpan ke disk** — hanya teks.

---

## 4. Menambah mesin baru

ASR: buat subclass `server/asr/base.py::Engine` dengan metode `transcribe(audio, partial=True/False, prompt=str, t_start=float) -> Transcript`, lalu daftarkan di `server/asr/__init__.py::create_engine`.

Penerjemah: subclass `server/translate/__init__.py::Translator` dengan `translate(text, context) -> str` dan atribut `fast` (True = boleh dipakai untuk teks sementara), lalu daftarkan di `create_translator`.

Tidak ada tempat lain yang perlu diubah — pipeline, penyimpanan, dan UI bekerja dengan antarmuka itu.
