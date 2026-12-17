# Aero Tower — Google Colab GPU Backend

Backend Python (**FastAPI + OpenCV + PyTorch + SciPy + SQLite + RustFS S3**) siap pakai untuk dideploy di **Google Colab (T4 / L4 / A100 GPU)**.

## File di Folder Ini
- `main.py` — Server FastAPI dengan CORS aktif dan endpoint:
  - `GET /health` — Status server, CUDA GPU, status gating `HF_TOKEN`/SAM, status `gsplat`, kesiapan SQLite DB, dan konektivitas RustFS S3.
  - `POST /api/fusion/process` — Menerima `video` (`.mp4/.mov/.webm`), `srt` (`.srt`), dan `rf_csv` (`.csv/.json`), lalu menjalankan ekstraksi frame + *Lucas-Kanade Optical Flow*, rekonstruksi 3DGS berbasiskan pose gimbal `.SRT` + optimasi tensor PyTorch & skala kovarians *anisotropic*, segmentasi SAM neural (jika `HF_TOKEN` aktif) / klaster 3D, fusi RF (`time_drift_sec`, `datum_m`), persistensi SQLite + RustFS, dan pratinjau PNG.
  - `POST /api/rf/parse` — Parser cepat untuk `.srt` & RF `.csv/.json`.
  - `GET /api/jobs` & `GET /api/jobs/{job_id}` — Riwayat *fusion job* persisten dari database SQLite.
  - `GET /api/jobs/{job_id}/cloud.splat` & `/cloud.ply` — Unduh *point cloud* `.splat` (32-byte *anisotropic*) atau `.ply` dari cache lokal/disk atau RustFS bucket.
  - `GET /api/jobs/{job_id}/report.csv` & `/report.html` — Ekspor laporan audit teknis (CSV & HTML siap cetak PDF).
- `fusion_pipeline.py` — Engine pemrosesan video, `.SRT` (termasuk `gb_yaw`, `gb_pitch`, `focal_len`), RF `.CSV`, PyTorch 3DGS, dan gating `HF_TOKEN` untuk model SAM.
- `storage_db.py` — Lapisan persistensi SQLite (`towers`, `fusion_jobs`) dan klien S3 `boto3` untuk RustFS.
- `colab_launch.py` — Launcher satu perintah yang menjalankan `uvicorn` di port `8000` dan membuka tunnel HTTPS publik otomatis via `cloudflared` (tanpa perlu daftar/token) atau `pyngrok` (jika `NGROK_AUTHTOKEN` diset).
- `.env.example` — Contoh variabel lingkungan (`HF_TOKEN`, `SAM_MODEL_ID`, `RUSTFS_ENDPOINT`, `RUSTFS_ACCESS_KEY`, `RUSTFS_SECRET_KEY`, `RUSTFS_BUCKET`, `AEROTOWER_DB_PATH`).
- `AeroTower_Colab_Backend.ipynb` — Notebook Colab lengkap (*Full-Stack + GPU Runtime*): `git clone`, instalasi Node.js 22 + `npm install`, instalasi dependensi Python GPU, konfigurasi `.env` / Colab Secrets, `npm run build`, menjalankan FastAPI GPU (port `8000`) + Express Full-Stack (`port 3000` dengan proxy `/colab-gpu`), dan mengekspos satu tunnel publik `ngrok`.

## Cara Deploy Cepat di Google Colab
1. Buka `AeroTower_Colab_Backend.ipynb` di [Google Colab](https://colab.research.google.com/) dan pilih **Runtime → Change runtime type → T4 GPU**.
2. Jalankan sel **Clone Repo**, **Install Node.js 22 & npm dependencies**, dan **Install Python GPU dependencies**.
3. Buat `.env` di root repo (isi `GMAPS_API_KEY`, dan opsional `HF_TOKEN`, `COLAB_API_TOKEN`, `RUSTFS_*`) atau simpan di **Colab Secrets** (termasuk `NGROK_AUTHTOKEN`).
4. Jalankan `npm run build` lalu jalankan sel peluncuran terakhir untuk menyalakan FastAPI GPU (`8000`) + Full-Stack Node (`3000`) + tunnel `ngrok`.

*(Opsional: Jika Anda hanya ingin menjalankan GPU backend Python saja tanpa UI/Node.js di Colab, jalankan `python colab_launch.py` dari folder `colab_backend/`.)*

