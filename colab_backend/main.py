"""
AeroTower Colab FastAPI Server
Exposes REST endpoints for Video -> 3DGS -> SAM Clustering & RF CSV Fusion.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from fusion_pipeline import (
    HAS_TORCH,
    encode_ply_text,
    encode_splat_binary,
    extract_video_frames_and_optical_flow,
    parse_drone_srt,
    parse_rf_csv_or_json,
    reconstruct_3dgs_splats,
    run_sam31_segmentation_and_rf_fusion,
)

try:
    import torch
except Exception:
    torch = None  # type: ignore


app = FastAPI(
    title="AeroTower Colab GPU Backend",
    description="Drone Video 3D Gaussian Splatting, Optical Flow & RF CSV Fusion API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Keep up to 12 most recent generated .splat / .ply clouds in memory
JOB_CACHE: "OrderedDict[str, Dict[str, bytes]]" = OrderedDict()
MAX_CACHED_JOBS = 12


def _store_job_cloud(job_id: str, splat_bytes: bytes, ply_bytes: bytes) -> None:
    JOB_CACHE[job_id] = {"splat": splat_bytes, "ply": ply_bytes}
    while len(JOB_CACHE) > MAX_CACHED_JOBS:
        JOB_CACHE.popitem(last=False)


@app.get("/health")
def health() -> Dict[str, Any]:
    cuda_ok = bool(HAS_TORCH and torch is not None and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok and torch is not None else "CPU"
    return {
        "status": "ok",
        "cuda": cuda_ok,
        "device": gpu_name,
        "opencv": cv2.__version__,
        "torch": torch.__version__ if (HAS_TORCH and torch is not None) else None,
        "cachedJobs": len(JOB_CACHE),
    }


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
        rf_entries, warnings = parse_rf_csv_or_json(rf_text, rf_csv.filename or "rf.csv")

    return {
        "srtPoints": srt_points,
        "rfEntries": rf_entries,
        "warnings": warnings,
    }


@app.post("/api/fusion/process")
async def process_fusion(
    video: Optional[UploadFile] = File(default=None),
    srt: Optional[UploadFile] = File(default=None),
    rf_csv: Optional[UploadFile] = File(default=None),
    tower_id: str = Form(default="NEW_FROM_SCAN"),
    tower_name: str = Form(default="Colab Scanned Site"),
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
    srt_points: List[Dict[str, Any]] = []
    if srt is not None:
        srt_text = (await srt.read()).decode("utf-8", errors="replace")
        srt_points = parse_drone_srt(srt_text)

    rf_entries: List[Dict[str, Any]] = []
    rf_warnings: List[str] = []
    if rf_csv is not None:
        rf_text = (await rf_csv.read()).decode("utf-8", errors="replace")
        rf_entries, rf_warnings = parse_rf_csv_or_json(rf_text, rf_csv.filename or "rf.csv")

    if not srt_points and not rf_entries and video is None:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one scan file (video, .srt, or rf_csv).",
        )

    # Compute GPS centroid if tower_lat/lon not provided
    gps_pool = srt_points if srt_points else rf_entries
    if tower_lat is None or tower_lon is None:
        if gps_pool:
            tower_lat = float(np.mean([p["lat"] for p in gps_pool]))
            tower_lon = float(np.mean([p["lon"] for p in gps_pool]))
        else:
            tower_lat, tower_lon = -6.18, 106.84

    if not (math.isfinite(float(tower_lat)) and math.isfinite(float(tower_lon))):
        raise HTTPException(status_code=400, detail="Invalid tower_lat / tower_lon coordinates.")

    try:
        operators = json.loads(operators_json) if operators_json else []
        bands = json.loads(bands_json) if bands_json else []
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid operators_json / bands_json: {exc}") from exc

    video_frames: List[Dict[str, Any]] = []
    video_name = None
    if video is not None:
        raw_video = await video.read()
        if raw_video:
            video_name = video.filename or "drone.mp4"
            suffix = os.path.splitext(video_name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_video)
                tmp_path = tmp.name
            try:
                video_frames = extract_video_frames_and_optical_flow(tmp_path, srt_points)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    splat = reconstruct_3dgs_splats(
        srt_points=srt_points,
        video_frames=video_frames,
        tower_lat=float(tower_lat),
        tower_lon=float(tower_lon),
        height_meters=float(height_meters),
        structure_type=structure_type,
        datum_m=float(datum_m),
        source_name=video_name or (srt.filename if srt else None) or "colab-3dgs",
    )

    resolved_tower_id = (
        f"tower-colab-{uuid.uuid4().hex[:8]}"
        if tower_id == "NEW_FROM_SCAN"
        else tower_id
    )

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

    job_id = uuid.uuid4().hex[:12]
    splat_bytes = encode_splat_binary(splat["positions"], splat["colors"])
    ply_bytes = encode_ply_text(splat["positions"], splat["colors"])
    _store_job_cloud(job_id, splat_bytes, ply_bytes)

    return {
        "jobId": job_id,
        "towerId": resolved_tower_id,
        "lat": float(tower_lat),
        "lon": float(tower_lon),
        "warnings": rf_warnings,
        "splat": {
            "positions": splat["positions"].flatten().tolist(),
            "colors": splat["colors"].flatten().tolist(),
            "pointCount": splat["pointCount"],
            "source": splat["source"],
            "sourceName": splat["sourceName"],
            "generatedAt": splat["generatedAt"],
        },
        "downloadSplatPath": f"/api/jobs/{job_id}/cloud.splat",
        "downloadPlyPath": f"/api/jobs/{job_id}/cloud.ply",
        **fusion,
    }


@app.get("/api/jobs/{job_id}/cloud.splat")
def download_splat(job_id: str) -> Response:
    item = JOB_CACHE.get(job_id)
    if not item:
        raise HTTPException(status_code=404, detail="Job cloud expired or not found.")
    return Response(
        content=item["splat"],
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="aerotower_{job_id}.splat"'},
    )


@app.get("/api/jobs/{job_id}/cloud.ply")
def download_ply(job_id: str) -> Response:
    item = JOB_CACHE.get(job_id)
    if not item:
        raise HTTPException(status_code=404, detail="Job cloud expired or not found.")
    return Response(
        content=item["ply"],
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="aerotower_{job_id}.ply"'},
    )
