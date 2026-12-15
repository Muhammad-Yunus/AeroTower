# Aero Tower — Google Colab GPU Backend

Backend Python (**FastAPI + OpenCV + PyTorch + SciPy**) siap pakai untuk dideploy di **Google Colab (T4 / L4 / A100 GPU)**.

## File di Folder Ini
- `main.py` — Server FastAPI dengan CORS aktif dan endpoint:
  - `GET /health` — Status server, deteksi CUDA GPU, versi PyTorch & OpenCV.
  - `POST /api/fusion/process` — Menerima `video` (`.mp4/.mov/.webm`), `srt` (`.srt`), dan `rf_csv` (`.csv/.json`), lalu menjalankan ekstraksi frame + *Lucas-Kanade Optical Flow*, rekonstruksi 3DGS + optimasi tensor PyTorch, segmentasi klaster 3D, fusi RF (`time_drift_sec`, `datum_m`), dan menghasilkan pratinjau PNG serta *point cloud* `.splat` / `.ply`.
  - `POST /api/rf/parse` — Parser cepat untuk `.srt` & RF `.csv/.json`.
  - `GET /api/jobs/{job_id}/cloud.splat` & `/cloud.ply` — Unduh file biner `.splat` (32-byte format) atau `.ply`.
- `fusion_pipeline.py` — Engine pemrosesan video, `.SRT`, RF `.CSV`, dan PyTorch 3DGS.
- `colab_launch.py` — Launcher satu perintah yang menjalankan `uvicorn` di port `8000` dan membuka tunnel HTTPS publik otomatis via `cloudflared` (tanpa perlu daftar/token) atau `pyngrok` (jika `NGROK_AUTHTOKEN` diset).
- `AeroTower_Colab_Backend.ipynb` — Notebook Colab siap jalan.

## Cara Deploy Cepat di Google Colab
1. Buka [Google Colab](https://colab.research.google.com/), pilih **Upload notebook** dan unggah `AeroTower_Colab_Backend.ipynb` (atau buat notebook baru dengan runtime **T4 GPU**).
2. Upload `main.py`, `fusion_pipeline.py`, `colab_launch.py`, dan `requirements.txt` ke `/content/colab_backend/`.
3. Jalankan sel instalasi:
   ```bash
   !pip install -q -r /content/colab_backend/requirements.txt
   ```
4. Jalankan server + tunnel:
   ```bash
   !cd /content/colab_backend && python colab_launch.py
   ```
5. Salin URL publik `https://xxxx.trycloudflare.com` yang tercetak, lalu buka `<URL>/docs` untuk Swagger UI atau masukkan ke mode **Colab GPU Backend** di pengaturan/halaman **Sync & 3DGS Fusion Pipeline** pada Aero Tower.
