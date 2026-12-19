"""
Aero Tower Colab FastAPI Server
Exposes REST endpoints for Video -> 3DGS -> SAM Segmentation/Clustering, RF CSV Fusion,
Async Job Queue + SSE Progress Streaming, Bearer Token Auth, SQLite Persistent Job History,
RustFS (S3) Storage, and Audit Report Export.
"""

from __future__ import annotations

import asyncio
import csv
import hmac
import html
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import cv2
import numpy as np
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from logging_utils import (
    configure_logging,
    get_log_file_path,
    get_logger,
    get_recent_logs,
    reset_log_job_id,
    set_log_job_id,
)
from colmap_gsplat import (
    get_colmap_status,
    get_gsplat_status,
    run_colmap_gsplat_pipeline,
)
from fusion_pipeline import (
    HAS_GSPLAT,
    HAS_TORCH,
    WORLD_SCALE,
    encode_ply_text,
    encode_splat_binary,
    extract_video_frames_and_optical_flow,
    get_sam_status,
    parse_drone_srt,
    parse_rf_csv_or_json,
    reconstruct_3dgs_splats,
    run_sam31_segmentation_and_rf_fusion,
)
from storage_db import (
    RUSTFS,
    check_db_health,
    delete_tower_record,
    get_fusion_job,
    init_db,
    list_fusion_jobs,
    list_towers_with_latest_jobs,
    load_cloud_bytes,
    persist_fusion_job,
    upsert_tower_record,
)

configure_logging()
logger = get_logger("api")

try:
    import torch
except Exception:
    torch = None  # type: ignore


def _cleanup_stale_colab_temps(max_age_sec: int = 7200) -> None:
    tmp_dir = tempfile.gettempdir()
    cutoff = time.time() - max_age_sec
    try:
        for name in os.listdir(tmp_dir):
            if not name.startswith("aerotower_vid_"):
                continue
            fpath = os.path.join(tmp_dir, name)
            try:
                if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                    os.remove(fpath)
            except Exception:
                pass
    except Exception:
        pass


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _cleanup_stale_colab_temps()
    db_info = init_db()
    logger.info(
        "GPU backend ready (db=%s target=%s, rustfs_configured=%s)",
        db_info.get("dbEngine"),
        db_info.get("dbTarget"),
        RUSTFS.configured,
    )
    try:
        yield
    finally:
        JOB_EXECUTOR.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="Aero Tower Colab GPU Backend",
    description="Drone Video 3D Gaussian Splatting, Gated SAM, Optical Flow, Async Queue, SQLite & RustFS API",
    version="1.2.0",
    lifespan=_lifespan,
)


def _resolve_cors_origins() -> List[str]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        if origins:
            return origins
    defaults = ["http://localhost:3000", "http://127.0.0.1:3000"]
    app_url = os.environ.get("APP_URL", "").strip().rstrip("/")
    if app_url and app_url not in defaults:
        defaults.append(app_url)
    return defaults


_CORS_ORIGINS = _resolve_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_colab_token(authorization: Optional[str] = Header(default=None)) -> None:
    """Enforces Bearer COLAB_API_TOKEN when configured in server environment."""
    expected = os.environ.get("COLAB_API_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer COLAB_API_TOKEN.")
    supplied = authorization[7:].strip()
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid COLAB_API_TOKEN.")


# Keep up to 12 most recent generated .splat / .ply clouds in RAM for zero-latency reads
JOB_CACHE: "OrderedDict[str, Dict[str, bytes]]" = OrderedDict()
CACHE_LOCK = threading.Lock()
MAX_CACHED_JOBS = 12

# Large Drone Video Upload Guards (chunked disk spooling, never buffered whole in RAM)
MAX_VIDEO_UPLOAD_MB = max(256, int(os.environ.get("MAX_VIDEO_UPLOAD_MB", "1536")))
MAX_VIDEO_UPLOAD_BYTES = MAX_VIDEO_UPLOAD_MB * 1024 * 1024
VIDEO_SPOOL_CHUNK_BYTES = 4 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}

# Async Job Queue State
ASYNC_JOBS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
ASYNC_LOCK = threading.Lock()
JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aerotower-3dgs")


def _sanitize_video_extension(filename: Optional[str]) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    return ext if ext in ALLOWED_VIDEO_EXTENSIONS else ".mp4"


def _cleanup_temp_path(path: Optional[str]) -> None:
    if not path:
        return
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


async def _spool_upload_to_tempfile(
    upload: Optional[UploadFile],
    *,
    max_bytes: int = MAX_VIDEO_UPLOAD_BYTES,
) -> Tuple[Optional[str], Optional[str], int]:
    """Streams UploadFile in 4 MB chunks directly to disk to prevent OOM on 0.5 GB–1 GB+ drone videos."""
    if upload is None:
        return None, None, 0

    raw_name = os.path.basename(upload.filename or "drone.mp4") or "drone.mp4"
    ext = _sanitize_video_extension(raw_name)
    tmp = tempfile.NamedTemporaryFile(delete=False, prefix="aerotower_vid_", suffix=ext)
    tmp_path = tmp.name
    total_bytes = 0

    try:
        while True:
            chunk = await upload.read(VIDEO_SPOOL_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                tmp.close()
                _cleanup_temp_path(tmp_path)
                max_mb = max(1, max_bytes // (1024 * 1024))
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded drone video exceeds the {max_mb} MB limit.",
                )
            tmp.write(chunk)
        tmp.close()
    except HTTPException:
        raise
    except Exception:
        try:
            tmp.close()
        except Exception:
            pass
        _cleanup_temp_path(tmp_path)
        raise
    finally:
        try:
            await upload.close()
        except Exception:
            pass

    if total_bytes == 0:
        _cleanup_temp_path(tmp_path)
        return None, None, 0

    return tmp_path, raw_name, total_bytes


def _store_job_cloud(job_id: str, splat_bytes: bytes, ply_bytes: bytes) -> None:
    with CACHE_LOCK:
        JOB_CACHE[job_id] = {"splat": splat_bytes, "ply": ply_bytes}
        while len(JOB_CACHE) > MAX_CACHED_JOBS:
            JOB_CACHE.popitem(last=False)


def _get_cached_cloud(job_id: str, kind: str) -> Optional[bytes]:
    with CACHE_LOCK:
        item = JOB_CACHE.get(job_id)
        return item.get(kind) if item else None


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    return value


def _update_async_job(
    job_id: str,
    *,
    status: Optional[str] = None,
    stage_index: Optional[int] = None,
    progress_pct: Optional[int] = None,
    detail: Optional[str] = None,
    error: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
) -> None:
    with ASYNC_LOCK:
        entry = ASYNC_JOBS.get(job_id)
        if not entry:
            return
        if status is not None:
            entry["status"] = status
        if stage_index is not None:
            entry["stageIndex"] = stage_index
        if progress_pct is not None:
            entry["progressPct"] = progress_pct
        if detail is not None:
            entry["detail"] = detail
        if error is not None:
            entry["error"] = error
        if result is not None:
            entry["result"] = result
        entry["logs"] = get_recent_logs(job_id=job_id, limit=80)


def _execute_fusion_pipeline(
    *,
    job_id: str,
    raw_video_bytes: Optional[bytes] = None,
    video_path: Optional[str] = None,
    video_filename: Optional[str],
    srt_points: List[Dict[str, Any]],
    srt_filename: Optional[str],
    rf_entries: List[Dict[str, Any]],
    rf_warnings: List[str],
    tower_id: str,
    tower_name: str,
    tower_code: str,
    tower_region: str,
    tower_address: str,
    tower_lat: Optional[float],
    tower_lon: Optional[float],
    height_meters: float,
    ring_count: int,
    structure_type: str,
    time_drift_sec: float,
    datum_m: float,
    operators: List[Dict[str, Any]],
    bands: List[Dict[str, Any]],
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    has_video_input = bool((video_path and os.path.exists(video_path)) or raw_video_bytes)
    if not srt_points and not rf_entries and not has_video_input:
        raise ValueError("Upload at least one scan file (video, .srt, or rf_csv).")

    gps_pool = srt_points if srt_points else rf_entries
    if tower_lat is None or tower_lon is None:
        if gps_pool:
            tower_lat = float(np.mean([p["lat"] for p in gps_pool]))
            tower_lon = float(np.mean([p["lon"] for p in gps_pool]))
        else:
            tower_lat, tower_lon = -6.18, 106.84

    if (
        not (math.isfinite(float(tower_lat)) and math.isfinite(float(tower_lon)))
        or abs(float(tower_lat)) > 90.0
        or abs(float(tower_lon)) > 180.0
    ):
        raise ValueError("Invalid tower_lat / tower_lon coordinates.")

    if not math.isfinite(float(height_meters)) or float(height_meters) <= 0.0:
        raise ValueError("Invalid height_meters: must be a positive finite number.")
    height_meters = max(8.0, min(300.0, float(height_meters)))
    ring_count = max(2, min(60, int(ring_count)))
    if not math.isfinite(float(time_drift_sec)):
        time_drift_sec = 0.0
    if not math.isfinite(float(datum_m)):
        datum_m = 0.0

    t_pipeline_start = time.perf_counter()
    stage_timings_ms: Dict[str, float] = {}
    logger.info(
        "Starting fusion pipeline (tower=%s, srt=%d, rf=%d, has_video=%s, height=%.1fm, type=%s)",
        tower_id,
        len(srt_points),
        len(rf_entries),
        has_video_input,
        float(height_meters),
        structure_type,
    )

    video_frames: List[Dict[str, Any]] = []
    temp_video_for_colmap: Optional[str] = None
    active_video_path: Optional[str] = video_path if (video_path and os.path.exists(video_path)) else None
    t_video_start = time.perf_counter()
    try:
        if not active_video_path and raw_video_bytes:
            suffix = _sanitize_video_extension(video_filename)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_video_bytes)
                temp_video_for_colmap = tmp.name
                active_video_path = temp_video_for_colmap

        if active_video_path:
            if progress_cb:
                progress_cb(0, 12, "Extracting RGB keyframes & Lucas-Kanade optical flow...")
            video_frames = extract_video_frames_and_optical_flow(active_video_path, srt_points)
        elif progress_cb:
            progress_cb(1, 24, "Aligning .SRT telemetry poses & airborne RF logs...")
        stage_timings_ms["videoOpticalFlowMs"] = round((time.perf_counter() - t_video_start) * 1000.0, 2)

        t_splat_start = time.perf_counter()
        splat: Optional[Dict[str, Any]] = None
        colmap_fallback_reason: Optional[str] = None
        colmap_enabled = os.environ.get("AEROTOWER_ENABLE_COLMAP", "1").strip() != "0"

        if active_video_path and colmap_enabled and get_colmap_status().get("installed"):
            try:
                splat = run_colmap_gsplat_pipeline(
                    active_video_path,
                    srt_points,
                    tower_lat=float(tower_lat),
                    tower_lon=float(tower_lon),
                    height_meters=float(height_meters),
                    datum_m=float(datum_m),
                    source_name=video_filename or srt_filename or "colab-colmap-3dgs",
                    world_scale=WORLD_SCALE,
                    is_cancelled=is_cancelled,
                    progress_cb=progress_cb,
                )
            except Exception as colmap_exc:
                if is_cancelled and is_cancelled():
                    raise
                if "cancelled" in str(colmap_exc).lower():
                    raise
                colmap_fallback_reason = str(colmap_exc)
                logger.warning(
                    "COLMAP+gsplat pipeline failed (%s); falling back to geometric 3DGS refinement.",
                    colmap_fallback_reason,
                )
                if progress_cb:
                    progress_cb(3, 52, "COLMAP fallback: running PyTorch 3DGS geometric refinement...")

        if splat is None:
            if progress_cb and not colmap_fallback_reason:
                progress_cb(3, 48, "Training volumetric 3D Gaussian Splatting cloud...")
            splat = reconstruct_3dgs_splats(
                srt_points=srt_points,
                video_frames=video_frames,
                tower_lat=float(tower_lat),
                tower_lon=float(tower_lon),
                height_meters=float(height_meters),
                structure_type=structure_type,
                datum_m=float(datum_m),
                source_name=video_filename or srt_filename or "colab-3dgs",
            )
            if colmap_fallback_reason:
                prev_notice = splat.get("gsplatNotice") or ""
                splat["gsplatNotice"] = f"COLMAP fallback ({colmap_fallback_reason}). {prev_notice}".strip()
        stage_timings_ms["gaussianSplattingMs"] = round((time.perf_counter() - t_splat_start) * 1000.0, 2)
    finally:
        if temp_video_for_colmap:
            _cleanup_temp_path(temp_video_for_colmap)

    resolved_tower_id = (
        f"tower-colab-{uuid.uuid4().hex[:8]}"
        if tower_id == "NEW_FROM_SCAN"
        else tower_id
    )

    if progress_cb:
        progress_cb(4, 72, "Running SAM segmentation & RF boresight raycast fusion...")

    t_sam_start = time.perf_counter()
    fusion = run_sam31_segmentation_and_rf_fusion(
        tower_id=resolved_tower_id,
        tower_name=tower_name,
        tower_lat=float(tower_lat),
        tower_lon=float(tower_lon),
        height_meters=float(height_meters),
        ring_count=int(ring_count),
        srt_points=srt_points,
        rf_logs=rf_entries,
        video_frames=video_frames,
        splat=splat,
        time_drift_sec=float(time_drift_sec),
        datum_m=float(datum_m),
        operators=operators,
        bands=bands,
    )
    stage_timings_ms["samAndRfFusionMs"] = round((time.perf_counter() - t_sam_start) * 1000.0, 2)

    if progress_cb:
        progress_cb(6, 90, "Persisting .splat binary, SQLite DB & RustFS object store...")

    t_persist_start = time.perf_counter()
    splat_bytes = encode_splat_binary(
        splat["positions"],
        splat["colors"],
        scales=splat.get("scales"),
        quats=splat.get("quats"),
        opacities=splat.get("opacities"),
    )
    ply_pos = splat.get("fullPositions") if splat.get("fullPositions") is not None else splat["positions"]
    ply_col = splat.get("fullColors") if splat.get("fullColors") is not None else splat["colors"]
    if len(ply_pos) > 120000:
        stride_idx = np.linspace(0, len(ply_pos) - 1, 120000, dtype=int)
        ply_pos = ply_pos[stride_idx]
        ply_col = ply_col[stride_idx]
    ply_bytes = encode_ply_text(ply_pos, ply_col)
    _store_job_cloud(job_id, splat_bytes, ply_bytes)

    persisted = persist_fusion_job(
        job_id=job_id,
        tower_meta={
            "towerId": resolved_tower_id,
            "towerName": tower_name,
            "code": tower_code or resolved_tower_id.upper()[:12],
            "region": tower_region or "Field Scan",
            "address": tower_address or f"GPS {float(tower_lat):.5f}, {float(tower_lon):.5f}",
            "lat": float(tower_lat),
            "lon": float(tower_lon),
            "heightMeters": float(height_meters),
            "ringCount": int(ring_count),
            "structureType": structure_type,
            "groundElevationMsl": float(datum_m),
        },
        sam_mode=fusion.get("samMode", "spatial-3dgs-clustering"),
        gsplat_mode=fusion.get("gsplatMode", "photogrammetry-3dgs"),
        splat_bytes=splat_bytes,
        ply_bytes=ply_bytes,
        report=fusion["report"],
        assets=fusion["assets"],
        flight_frames=fusion["flightFrames"],
        previews={
            "splatPreviewUrl": fusion.get("splatPreviewUrl"),
            "samMaskUrl": fusion.get("samMaskUrl"),
            "rfHeatmapUrl": fusion.get("rfHeatmapUrl"),
        },
        video_bytes=raw_video_bytes,
        video_path=video_path,
        video_filename=video_filename,
    )
    stage_timings_ms["persistAndStoreMs"] = round((time.perf_counter() - t_persist_start) * 1000.0, 2)
    stage_timings_ms["totalMs"] = round((time.perf_counter() - t_pipeline_start) * 1000.0, 2)
    fusion["report"]["stageTimingsMs"] = stage_timings_ms
    logger.info(
        "Completed fusion pipeline in %.1f ms (splats=%d [%s], assets=%d [%s])",
        stage_timings_ms["totalMs"],
        splat["pointCount"],
        fusion.get("gsplatMode"),
        len(fusion["assets"]),
        fusion.get("samMode"),
    )

    return {
        "jobId": job_id,
        "towerId": resolved_tower_id,
        "lat": float(tower_lat),
        "lon": float(tower_lon),
        "warnings": rf_warnings,
        "splat": {
            "positions": splat["positions"].flatten().tolist(),
            "colors": splat["colors"].flatten().tolist(),
            "scales": splat["scales"].flatten().tolist() if splat.get("scales") is not None else None,
            "quats": splat["quats"].flatten().tolist() if splat.get("quats") is not None else None,
            "opacities": splat["opacities"].flatten().tolist() if splat.get("opacities") is not None else None,
            "pointCount": splat["pointCount"],
            "source": splat["source"],
            "sourceName": splat["sourceName"],
            "generatedAt": splat["generatedAt"],
        },
        "stageTimingsMs": stage_timings_ms,
        "logs": get_recent_logs(job_id=job_id, limit=80),
        "downloadSplatPath": f"/api/jobs/{job_id}/cloud.splat",
        "downloadPlyPath": f"/api/jobs/{job_id}/cloud.ply",
        "downloadReportCsvPath": f"/api/jobs/{job_id}/report.csv",
        "downloadReportHtmlPath": f"/api/jobs/{job_id}/report.html",
        **persisted,
        **fusion,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    cuda_ok = bool(HAS_TORCH and torch is not None and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok and torch is not None else "CPU"
    db_info = check_db_health(max_wait_sec=1.0)
    rustfs_info = RUSTFS.check_health(max_wait_sec=1.0)
    colmap_info = get_colmap_status()
    gsplat_info = get_gsplat_status()
    with CACHE_LOCK:
        cached_count = len(JOB_CACHE)
    return {
        "status": "ok",
        "cuda": cuda_ok,
        "device": gpu_name,
        "opencv": cv2.__version__,
        "torch": torch.__version__ if (HAS_TORCH and torch is not None) else None,
        "colmapInstalled": bool(colmap_info["installed"]),
        "colmapStatus": colmap_info,
        "gsplatInstalled": HAS_GSPLAT,
        "gsplatStatus": gsplat_info,
        "samStatus": get_sam_status(),
        "database": db_info,
        "rustfs": rustfs_info,
        "authRequired": bool(os.environ.get("COLAB_API_TOKEN", "").strip()),
        "cachedJobs": cached_count,
        "maxVideoUploadMb": MAX_VIDEO_UPLOAD_MB,
        "logFilePath": get_log_file_path(),
    }


@app.get("/api/logs", dependencies=[Depends(verify_colab_token)])
def get_logs_endpoint(job_id: Optional[str] = None, limit: int = 120) -> Dict[str, Any]:
    return _sanitize_json(
        {
            "jobId": job_id,
            "logFilePath": get_log_file_path(),
            "logs": get_recent_logs(job_id=job_id, limit=limit),
        }
    )


@app.post("/api/rf/parse")
async def parse_rf_endpoint(
    rf_csv: Optional[UploadFile] = File(default=None),
    srt: Optional[UploadFile] = File(default=None),
) -> Dict[str, Any]:
    srt_points: List[Dict[str, Any]] = []
    rf_entries: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if srt is not None:
        srt_text = (await srt.read()).decode("utf-8", errors="replace")
        srt_points = parse_drone_srt(srt_text)

    if rf_csv is not None:
        rf_text = (await rf_csv.read()).decode("utf-8", errors="replace")
        try:
            rf_entries, warnings = parse_rf_csv_or_json(rf_text, rf_csv.filename or "rf.csv")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid RF log file: {exc}") from exc

    return {
        "srtPoints": srt_points,
        "rfEntries": rf_entries,
        "warnings": warnings,
    }


@app.post("/api/fusion/jobs", status_code=202, dependencies=[Depends(verify_colab_token)])
async def enqueue_fusion_job(
    video: Optional[UploadFile] = File(default=None),
    srt: Optional[UploadFile] = File(default=None),
    rf_csv: Optional[UploadFile] = File(default=None),
    tower_id: str = Form(default="NEW_FROM_SCAN"),
    tower_name: str = Form(default="Colab Scanned Site"),
    tower_code: str = Form(default=""),
    tower_region: str = Form(default="Field Scan"),
    tower_address: str = Form(default=""),
    tower_lat: Optional[float] = Form(default=None),
    tower_lon: Optional[float] = Form(default=None),
    height_meters: float = Form(default=60.0),
    ring_count: int = Form(default=15),
    structure_type: str = Form(default="SST 4-Leg"),
    time_drift_sec: float = Form(default=0.0),
    datum_m: float = Form(default=6.0),
    operators_json: str = Form(default="[]"),
    bands_json: str = Form(default="[]"),
) -> Dict[str, Any]:
    try:
        operators = json.loads(operators_json) if operators_json else []
        bands = json.loads(bands_json) if bands_json else []
        if not isinstance(operators, list) or not isinstance(bands, list):
            raise ValueError("operators_json and bands_json must be JSON arrays")
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid operators_json / bands_json: {exc}") from exc

    srt_points: List[Dict[str, Any]] = []
    srt_name = srt.filename if srt is not None else None
    if srt is not None:
        srt_text = (await srt.read()).decode("utf-8", errors="replace")
        srt_points = parse_drone_srt(srt_text)

    rf_entries: List[Dict[str, Any]] = []
    rf_warnings: List[str] = []
    if rf_csv is not None:
        rf_text = (await rf_csv.read()).decode("utf-8", errors="replace")
        try:
            rf_entries, rf_warnings = parse_rf_csv_or_json(rf_text, rf_csv.filename or "rf.csv")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid RF log file: {exc}") from exc

    video_temp_path, video_name, _video_bytes_len = await _spool_upload_to_tempfile(video)

    if not srt_points and not rf_entries and not video_temp_path:
        _cleanup_temp_path(video_temp_path)
        raise HTTPException(
            status_code=400,
            detail="Upload at least one scan file (video, .srt, or rf_csv).",
        )

    job_id = uuid.uuid4().hex[:12]
    with ASYNC_LOCK:
        ASYNC_JOBS[job_id] = {
            "jobId": job_id,
            "status": "queued",
            "cancelled": False,
            "stageIndex": 0,
            "progressPct": 5,
            "detail": "Queued for Colab GPU 3DGS + SAM pipeline...",
            "error": None,
            "result": None,
        }
        while len(ASYNC_JOBS) > 30:
            ASYNC_JOBS.popitem(last=False)

    def _is_cancelled() -> bool:
        with ASYNC_LOCK:
            return bool(ASYNC_JOBS.get(job_id, {}).get("cancelled"))

    def _worker() -> None:
        tok = set_log_job_id(job_id)
        try:
            if _is_cancelled():
                _update_async_job(job_id, status="cancelled", progress_pct=100, detail="Cancelled by user.")
                return
            logger.info("Async worker picked up job %s (video=%s, srt=%d, rf=%d)", job_id, video_name, len(srt_points), len(rf_entries))
            _update_async_job(job_id, status="running", stage_index=0, progress_pct=10, detail="Starting scan pipeline...")
            try:
                def _progress(stg: int, pct: int, msg: str) -> None:
                    if _is_cancelled():
                        raise RuntimeError("Cancelled by user.")
                    _update_async_job(job_id, status="running", stage_index=stg, progress_pct=pct, detail=msg)

                res = _execute_fusion_pipeline(
                    job_id=job_id,
                    video_path=video_temp_path,
                    video_filename=video_name,
                    srt_points=srt_points,
                    srt_filename=srt_name,
                    rf_entries=rf_entries,
                    rf_warnings=rf_warnings,
                    tower_id=tower_id,
                    tower_name=tower_name,
                    tower_code=tower_code,
                    tower_region=tower_region,
                    tower_address=tower_address,
                    tower_lat=tower_lat,
                    tower_lon=tower_lon,
                    height_meters=height_meters,
                    ring_count=ring_count,
                    structure_type=structure_type,
                    time_drift_sec=time_drift_sec,
                    datum_m=datum_m,
                    operators=operators,
                    bands=bands,
                    progress_cb=_progress,
                    is_cancelled=_is_cancelled,
                )
                if _is_cancelled():
                    _update_async_job(job_id, status="cancelled", progress_pct=100, detail="Cancelled by user.")
                    return
                _update_async_job(
                    job_id,
                    status="completed",
                    stage_index=6,
                    progress_pct=100,
                    detail="3DGS + SAM Digital Twin ready.",
                    result=res,
                )
            except Exception as exc:
                if _is_cancelled():
                    logger.info("Async fusion job %s cancelled during execution.", job_id)
                    _update_async_job(job_id, status="cancelled", progress_pct=100, detail="Cancelled by user.")
                    return
                logger.exception("Async fusion job %s failed: %s", job_id, exc)
                _update_async_job(
                    job_id,
                    status="failed",
                    progress_pct=100,
                    detail=f"Pipeline failed: {exc}",
                    error=str(exc),
                )
        finally:
            _cleanup_temp_path(video_temp_path)
            reset_log_job_id(tok)

    try:
        JOB_EXECUTOR.submit(_worker)
    except Exception:
        _cleanup_temp_path(video_temp_path)
        raise
    return {
        "jobId": job_id,
        "status": "queued",
        "stageIndex": 0,
        "progressPct": 5,
        "detail": "Queued for Colab GPU 3DGS + SAM pipeline...",
    }


@app.post("/api/fusion/jobs/{job_id}/cancel", dependencies=[Depends(verify_colab_token)])
def cancel_async_job(job_id: str) -> Dict[str, Any]:
    with ASYNC_LOCK:
        entry = ASYNC_JOBS.get(job_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Async fusion job not found.")
        entry["cancelled"] = True
        if entry["status"] == "queued":
            entry["status"] = "cancelled"
            entry["detail"] = "Cancelled by user."
        return {"ok": True, "jobId": job_id, "status": entry["status"]}


@app.get("/api/fusion/jobs/{job_id}/status", dependencies=[Depends(verify_colab_token)])
def get_async_job_status(job_id: str) -> Dict[str, Any]:
    with ASYNC_LOCK:
        entry = ASYNC_JOBS.get(job_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Async fusion job not found.")
        return _sanitize_json(dict(entry))


@app.get("/api/fusion/jobs/{job_id}/events", dependencies=[Depends(verify_colab_token)])
async def stream_async_job_events(job_id: str, request: Request) -> StreamingResponse:
    async def _event_gen():
        last_sig = None
        while True:
            if await request.is_disconnected():
                break
            with ASYNC_LOCK:
                entry = ASYNC_JOBS.get(job_id)
                snapshot = dict(entry) if entry else None
            if snapshot is None:
                yield f"data: {json.dumps({'jobId': job_id, 'status': 'failed', 'error': 'Job not found'})}\n\n"
                break
            sig = (snapshot["status"], snapshot["stageIndex"], snapshot["progressPct"], snapshot["detail"])
            if sig != last_sig:
                last_sig = sig
                # Omit heavy result array from intermediate SSE frames; include only when completed
                payload = snapshot if snapshot["status"] == "completed" else {
                    k: v for k, v in snapshot.items() if k != "result"
                }
                yield f"data: {json.dumps(_sanitize_json(payload), allow_nan=False)}\n\n"
            if snapshot["status"] in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.35)

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@app.post("/api/fusion/process", dependencies=[Depends(verify_colab_token)])
async def process_fusion(
    video: Optional[UploadFile] = File(default=None),
    srt: Optional[UploadFile] = File(default=None),
    rf_csv: Optional[UploadFile] = File(default=None),
    tower_id: str = Form(default="NEW_FROM_SCAN"),
    tower_name: str = Form(default="Colab Scanned Site"),
    tower_code: str = Form(default=""),
    tower_region: str = Form(default="Field Scan"),
    tower_address: str = Form(default=""),
    tower_lat: Optional[float] = Form(default=None),
    tower_lon: Optional[float] = Form(default=None),
    height_meters: float = Form(default=60.0),
    ring_count: int = Form(default=15),
    structure_type: str = Form(default="SST 4-Leg"),
    time_drift_sec: float = Form(default=0.0),
    datum_m: float = Form(default=6.0),
    operators_json: str = Form(default="[]"),
    bands_json: str = Form(default="[]"),
) -> Dict[str, Any]:
    try:
        operators = json.loads(operators_json) if operators_json else []
        bands = json.loads(bands_json) if bands_json else []
        if not isinstance(operators, list) or not isinstance(bands, list):
            raise ValueError("operators_json and bands_json must be JSON arrays")
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid operators_json / bands_json: {exc}") from exc

    srt_points: List[Dict[str, Any]] = []
    srt_name = srt.filename if srt is not None else None
    if srt is not None:
        srt_text = (await srt.read()).decode("utf-8", errors="replace")
        srt_points = parse_drone_srt(srt_text)

    rf_entries: List[Dict[str, Any]] = []
    rf_warnings: List[str] = []
    if rf_csv is not None:
        rf_text = (await rf_csv.read()).decode("utf-8", errors="replace")
        try:
            rf_entries, rf_warnings = parse_rf_csv_or_json(rf_text, rf_csv.filename or "rf.csv")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid RF log file: {exc}") from exc

    video_temp_path, video_name, _video_bytes_len = await _spool_upload_to_tempfile(video)

    job_id = uuid.uuid4().hex[:12]
    tok = set_log_job_id(job_id)
    try:
        return _sanitize_json(
            _execute_fusion_pipeline(
                job_id=job_id,
                video_path=video_temp_path,
                video_filename=video_name,
                srt_points=srt_points,
                srt_filename=srt_name,
                rf_entries=rf_entries,
                rf_warnings=rf_warnings,
                tower_id=tower_id,
                tower_name=tower_name,
                tower_code=tower_code,
                tower_region=tower_region,
                tower_address=tower_address,
                tower_lat=tower_lat,
                tower_lon=tower_lon,
                height_meters=height_meters,
                ring_count=ring_count,
                structure_type=structure_type,
                time_drift_sec=time_drift_sec,
                datum_m=datum_m,
                operators=operators,
                bands=bands,
            )
        )
    except ValueError as exc:
        logger.warning("Sync fusion validation error on job %s: %s", job_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sync fusion job %s failed unexpectedly: %s", job_id, exc)
        raise HTTPException(status_code=500, detail=f"Fusion pipeline failed: {exc}") from exc
    finally:
        _cleanup_temp_path(video_temp_path)
        reset_log_job_id(tok)


@app.get("/api/towers", dependencies=[Depends(verify_colab_token)])
def get_towers_endpoint() -> Dict[str, Any]:
    return _sanitize_json({"towers": list_towers_with_latest_jobs()})


@app.post("/api/towers", dependencies=[Depends(verify_colab_token)])
def upsert_tower_endpoint(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    try:
        saved = upsert_tower_record(payload)
        return _sanitize_json({"ok": True, **saved})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/towers/{tower_id}", dependencies=[Depends(verify_colab_token)])
def delete_tower_endpoint(tower_id: str) -> Dict[str, Any]:
    deleted = delete_tower_record(tower_id)
    return {"ok": True, "deleted": deleted}


@app.get("/api/jobs", dependencies=[Depends(verify_colab_token)])
def get_jobs_endpoint(limit: int = 25) -> Dict[str, Any]:
    return _sanitize_json({"jobs": list_fusion_jobs(limit=max(1, min(100, limit)))})


@app.get("/api/jobs/{job_id}", dependencies=[Depends(verify_colab_token)])
def get_job_endpoint(job_id: str) -> Dict[str, Any]:
    job = get_fusion_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Fusion job not found.")
    return _sanitize_json(job)


@app.get("/api/jobs/{job_id}/cloud.splat", dependencies=[Depends(verify_colab_token)])
def download_splat(job_id: str) -> Response:
    data = _get_cached_cloud(job_id, "splat") or load_cloud_bytes(job_id, "splat")
    if not data:
        raise HTTPException(status_code=404, detail="Job cloud expired or not found.")
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="aerotower_{job_id}.splat"'},
    )


@app.get("/api/jobs/{job_id}/cloud.ply", dependencies=[Depends(verify_colab_token)])
def download_ply(job_id: str) -> Response:
    data = _get_cached_cloud(job_id, "ply") or load_cloud_bytes(job_id, "ply")
    if not data:
        raise HTTPException(status_code=404, detail="Job cloud expired or not found.")
    return Response(
        content=data,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="aerotower_{job_id}.ply"'},
    )


@app.get("/api/jobs/{job_id}/report.csv", dependencies=[Depends(verify_colab_token)])
def download_report_csv(job_id: str) -> Response:
    job = get_fusion_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Fusion job not found.")

    rep = job["report"]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Aero Tower Engineering Audit Report"])
    writer.writerow(["Job ID", job_id, "Tower ID", job["towerId"], "Created At", job["createdAt"]])
    writer.writerow(
        [
            "Tower Name",
            rep.get("towerName", ""),
            "SAM Mode",
            job["samMode"],
            "3DGS Mode",
            job["gsplatMode"],
        ]
    )
    writer.writerow(
        [
            "Splat Points",
            rep.get("splatPointCount", 0),
            "Segmented Assets",
            rep.get("segmentedAssetCount", 0),
            "Verified Assets",
            rep.get("verifiedAssetCount", 0),
        ]
    )
    writer.writerow([])
    writer.writerow(
        [
            "Asset ID",
            "Type",
            "Ring",
            "Height (m)",
            "Azimuth (deg)",
            "Operator ID",
            "RAT",
            "Band",
            "ARFCN",
            "PCI",
            "Peak RSRP (dBm)",
            "Confidence",
            "Audit Status",
        ]
    )
    for a in job["assets"]:
        writer.writerow(
            [
                a.get("id", ""),
                a.get("type", ""),
                a.get("ringNumber", ""),
                a.get("heightMeters", ""),
                a.get("azimuth", ""),
                a.get("operatorId", ""),
                a.get("rat", ""),
                a.get("band", ""),
                a.get("arfcn", ""),
                a.get("pci", ""),
                a.get("peakRsrp", ""),
                a.get("confidence", ""),
                a.get("auditStatus", ""),
            ]
        )

    return Response(
        content=out.getvalue().encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="aerotower_audit_{job_id}.csv"'},
    )


@app.get(
    "/api/jobs/{job_id}/report.html",
    response_class=HTMLResponse,
    dependencies=[Depends(verify_colab_token)],
)
def download_report_html(job_id: str) -> HTMLResponse:
    job = get_fusion_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Fusion job not found.")

    rep = job["report"]
    previews = job.get("previews", {})
    rows_html = "\n".join(
        f"<tr><td>{html.escape(str(a.get('id', '')))}</td>"
        f"<td>{html.escape(str(a.get('type', '')))}</td>"
        f"<td>R{html.escape(str(a.get('ringNumber', '')))} / {html.escape(str(a.get('heightMeters', '')))}m</td>"
        f"<td>{html.escape(str(a.get('azimuth', '')))}&deg;</td>"
        f"<td>{html.escape(str(a.get('rat', '')))} {html.escape(str(a.get('band', '')))}</td>"
        f"<td>{html.escape(str(a.get('arfcn', '')))} / {html.escape(str(a.get('pci', '')))}</td>"
        f"<td>{html.escape(str(a.get('peakRsrp', '')))} dBm</td>"
        f"<td>{html.escape(str(a.get('auditStatus', '')))}</td></tr>"
        for a in job["assets"]
    )

    imgs = "".join(
        f'<figure><img src="{html.escape(url)}" alt="{html.escape(label)}"/><figcaption>{html.escape(label)}</figcaption></figure>'
        for label, url in [
            ("3DGS Cloud Reconstruction", previews.get("splatPreviewUrl") or ""),
            ("SAM Asset Segmentation", previews.get("samMaskUrl") or ""),
            ("Airborne RF RSRP Heatmap", previews.get("rfHeatmapUrl") or ""),
        ]
        if url
    )

    def _safe_int(val: Any, default: int = 0) -> int:
        try:
            if val is None:
                return default
            num = float(val)
            return int(num) if math.isfinite(num) else default
        except (TypeError, ValueError):
            return default

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Aero Tower Audit Report - {html.escape(str(rep.get('towerName', job_id)))}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:32px;color:#0f172a;background:#fff}}
h1{{margin:0 0 4px;font-size:22px}} .meta{{color:#475569;font-size:12px;margin-bottom:20px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px}}
.kpi{{border:1px solid #e2e8f0;border-radius:10px;padding:12px;background:#f8fafc}}
.kpi span{{font-size:11px;color:#64748b;display:block}} .kpi strong{{font-size:18px}}
.imgs{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:24px}}
figure{{margin:0;border:1px solid #e2e8f0;border-radius:10px;overflow:hidden}}
img{{width:100%;display:block}} figcaption{{font-size:11px;padding:6px 10px;background:#f8fafc;color:#475569}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:8px;text-align:left}} th{{background:#f1f5f9}}
</style></head><body>
<h1>Aero Tower Digital Twin &amp; RF Opname Audit</h1>
<div class="meta">Job {html.escape(job_id)} &middot; Tower {html.escape(str(rep.get('towerName', '')))} &middot; SAM: {html.escape(str(job.get('samMode', '')))} &middot; 3DGS: {html.escape(str(job.get('gsplatMode', '')))}</div>
<div class="kpis">
  <div class="kpi"><span>3DGS Splats</span><strong>{_safe_int(rep.get('splatPointCount'), 0):,}</strong></div>
  <div class="kpi"><span>Segmented Assets</span><strong>{_safe_int(rep.get('segmentedAssetCount'), 0)}</strong></div>
  <div class="kpi"><span>RF Verified</span><strong>{_safe_int(rep.get('verifiedAssetCount'), 0)}</strong></div>
  <div class="kpi"><span>Synced Frames</span><strong>{_safe_int(rep.get('syncedFrameCount'), 0)}</strong></div>
</div>
<div class="imgs">{imgs}</div>
<table><thead><tr><th>Asset ID</th><th>Type</th><th>Ring / Height</th><th>Azimuth</th><th>RAT / Band</th><th>ARFCN / PCI</th><th>Peak RSRP</th><th>Status</th></tr></thead>
<tbody>{rows_html}</tbody></table>
</body></html>"""
    return HTMLResponse(content=doc)
