# Aero Tower — Google Colab Full-Stack & GPU Engine

Folder ini berisi **GPU Engine Python (FastAPI + OpenCV + PyTorch + SciPy + SQLite + RustFS S3)** dan notebook **All-in-One Google Colab Runtime** yang menjalankan **seluruh aplikasi Aero Tower** (React UI + Express/SQLite `:3000` + GPU Engine `:8000` via proxy internal `/colab-gpu`) di satu runtime **Google Colab (T4 / L4 / A100 GPU)**.

## File di Folder Ini
- `AeroTower_Colab_Backend.ipynb` — Notebook Colab lengkap (*All-in-One Full-Stack Runtime*): pre-check hardware/Python/GPU, `git clone`, instalasi `ffmpeg` + Node.js 22 + `npm install` + smoke test `node:sqlite`, instalasi `requirements.txt` + `pyngrok` (menjaga PyTorch CUDA bawaan Colab), verifikasi import/GPU/unittest, konfigurasi `.env` / Colab Secrets, `npm run lint` + `npm run build` + `npm test`, lalu **Pre-Flight Readiness Gate** (memastikan `/health`, `/api/health`, dan `/colab-gpu/health` sehat) **sebelum** mengaktifkan satu tunnel publik `ngrok`.
- `main.py` — Server FastAPI dengan CORS aktif dan endpoint:
  - `GET /health` — Status server, CUDA GPU, status gating `HF_TOKEN`/SAM, status `gsplat`, kesiapan SQLite DB, dan konektivitas RustFS S3.
  - `POST /api/fusion/jobs` & `GET /api/fusion/jobs/{id}/events` — Antrean job asinkron & streaming progres SSE terautentikasi (`POST /api/fusion/process` juga tersedia untuk mode sinkron).
  - `POST /api/rf/parse` — Parser cepat untuk `.srt` & RF `.csv/.json`.
  - `GET /api/jobs` & `GET /api/jobs/{job_id}` — Riwayat *fusion job* persisten dari database SQLite.
  - `GET /api/jobs/{job_id}/cloud.splat` & `/cloud.ply` — Unduh *point cloud* `.splat` (32-byte *anisotropic*) atau `.ply` dari cache lokal/disk atau RustFS bucket.
  - `GET /api/jobs/{job_id}/report.csv` & `/report.html` — Ekspor laporan audit teknis (CSV & HTML siap cetak PDF).
- `fusion_pipeline.py` — Engine pemrosesan video VFR-safe, `.SRT` (termasuk `gb_yaw`, `gb_pitch`, `focal_len`), RF `.CSV`, PyTorch/CUDA `gsplat` 3DGS, dan gating `HF_TOKEN` untuk model SAM 3 / 2.1.
- `storage_db.py` — Lapisan persistensi dual-mode **PostgreSQL** (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_SSL`, `DB_SCHEMA` — memakai tabel `colab_towers` & `fusion_jobs` agar tidak bentrok dengan tabel `towers` milik Express) dengan *fallback* otomatis ke SQLite lokal, plus klien S3 `boto3` untuk RustFS.
- `colab_launch.py` — Launcher opsional khusus jika ingin menjalankan engine Python secara terpisah (`uvicorn` port `8000` + tunnel `cloudflared` / `pyngrok`).
- `requirements.txt` — Dependensi inti Python untuk GPU engine (termasuk `psycopg2-binary`).
- `.env.example` — Contoh variabel lingkungan (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_SSL`, `DB_SCHEMA`, `HF_TOKEN`, `SAM_MODEL_ID`, `RUSTFS_*`, `AEROTOWER_DB_PATH`).

## Cara Menjalankan Penuh di Google Colab
1. Buka [`AeroTower_Colab_Backend.ipynb` di Google Colab](https://colab.research.google.com/github/Muhammad-Yunus/AeroTower/blob/main/colab_backend/AeroTower_Colab_Backend.ipynb) lalu pilih **Runtime → Change runtime type → T4 GPU**.
2. Jalankan sel **Clone Repo**, **Node.js 22 + npm + smoke test**, dan **Python GPU Dependencies + self-check**.
3. Isi `.env` atau **Colab Secrets** (`GMAPS_API_KEY`, `NGROK_AUTHTOKEN`, serta opsional `DB_*` PostgreSQL, `HF_TOKEN`, `COLAB_API_TOKEN`, `RUSTFS_*`).
4. Jalankan sel **Type-Check, Build & Vitest**, lalu jalankan sel **Pre-Flight Readiness Gate & Launch** — tunnel `ngrok` hanya dibuka setelah Express (`:3000`), FastAPI GPU (`:8000`), dan proxy internal `/colab-gpu/health` terkonfirmasi sehat.

*(Opsional: Untuk arsitektur terpisah di mana hanya engine GPU Python yang berjalan di Colab, jalankan `python colab_launch.py` dari folder `colab_backend/`.)*

