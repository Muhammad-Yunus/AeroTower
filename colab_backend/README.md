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
- `AeroTower_Colab_Backend.ipynb` — Notebook Colab siap jalan (membaca **Colab Secrets** secara opsional).

## Cara Deploy Cepat di Google Colab
1. Buka `AeroTower_Colab_Backend.ipynb` di [Google Colab](https://colab.research.google.com/) dan pilih **Runtime → Change runtime type → T4 GPU**.
2. *(Opsional)* Tambahkan **Colab Secrets** (ikon kunci di panel kiri Colab) untuk fitur penuh:
   - `HF_TOKEN` — Token Hugging Face untuk model SAM yang memerlukan akses *gated* (`facebook/sam2.1-hiera-large`).
   - `RUSTFS_ENDPOINT`, `RUSTFS_ACCESS_KEY`, `RUSTFS_SECRET_KEY`, `RUSTFS_BUCKET` — Kredensial bucket RustFS S3-compatible untuk penyimpanan artefak permanen.
3. Upload file di `colab_backend/` ke `/content/colab_backend/` (atau `git clone` repo ini).
4. Jalankan sel instalasi & peluncuran pada notebook.
5. Salin URL publik `https://xxxx.trycloudflare.com` yang tercetak, lalu tempel ke menu **Settings → Colab GPU Backend URL** pada aplikasi Aero Tower.
