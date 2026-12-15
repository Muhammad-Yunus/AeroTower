"""
Aero Tower Colab FastAPI Server
Exposes REST endpoints for Video -> 3DGS -> SAM Segmentation/Clustering, RF CSV Fusion,
SQLite Persistent Job History, RustFS (S3) Storage, and Audit Report Export.
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import sys
import tempfile
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response

from fusion_pipeline import (
    HAS_GSPLAT,
    HAS_TORCH,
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
    delete_tower_record,
    get_fusion_job,
    init_db,
    list_fusion_jobs,
    list_towers_with_latest_jobs,
    load_cloud_bytes,
    persist_fusion_job,
    upsert_tower_record,
)

try:
    import torch
except Exception:
    torch = None  # type: ignore


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Aero Tower Colab GPU Backend",
    description="Drone Video 3D Gaussian Splatting, Gated SAM, Optical Flow, RF Fusion, SQLite & RustFS API",
    version="1.1.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Keep up to 12 most recent generated .splat / .ply clouds in RAM for zero-latency reads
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
    db_info = init_db()
    return {
        "status": "ok",
        "cuda": cuda_ok,
        "device": gpu_name,
        "opencv": cv2.__version__,
        "torch": torch.__version__ if (HAS_TORCH and torch is not None) else None,
        "gsplatInstalled": HAS_GSPLAT,
        "samStatus": get_sam_status(),
        "database": db_info,
        "rustfs": RUSTFS.check_health(),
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
    video_name: Optional[str] = None
    raw_video_bytes: Optional[bytes] = None
    if video is not None:
        raw_video_bytes = await video.read()
        if raw_video_bytes:
            video_name = video.filename or "drone.mp4"
            suffix = os.path.splitext(video_name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_video_bytes)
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
    splat_bytes = encode_splat_binary(splat["positions"], splat["colors"], scales=splat.get("scales"))
    ply_bytes = encode_ply_text(splat["positions"], splat["colors"])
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
        video_filename=video_name,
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
            "pointCount": splat["pointCount"],
            "source": splat["source"],
            "sourceName": splat["sourceName"],
            "generatedAt": splat["generatedAt"],
        },
        "downloadSplatPath": f"/api/jobs/{job_id}/cloud.splat",
        "downloadPlyPath": f"/api/jobs/{job_id}/cloud.ply",
        "downloadReportCsvPath": f"/api/jobs/{job_id}/report.csv",
        "downloadReportHtmlPath": f"/api/jobs/{job_id}/report.html",
        **persisted,
        **fusion,
    }


@app.get("/api/towers")
def get_towers_endpoint() -> Dict[str, Any]:
    return {"towers": list_towers_with_latest_jobs()}


@app.post("/api/towers")
def upsert_tower_endpoint(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    try:
        saved = upsert_tower_record(payload)
        return {"ok": True, **saved}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/towers/{tower_id}")
def delete_tower_endpoint(tower_id: str) -> Dict[str, Any]:
    deleted = delete_tower_record(tower_id)
    return {"ok": True, "deleted": deleted}


@app.get("/api/jobs")
def get_jobs_endpoint(limit: int = 25) -> Dict[str, Any]:
    return {"jobs": list_fusion_jobs(limit=max(1, min(100, limit)))}


@app.get("/api/jobs/{job_id}")
def get_job_endpoint(job_id: str) -> Dict[str, Any]:
    job = get_fusion_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Fusion job not found.")
    return job


@app.get("/api/jobs/{job_id}/cloud.splat")
def download_splat(job_id: str) -> Response:
    item = JOB_CACHE.get(job_id)
    data = item["splat"] if item else load_cloud_bytes(job_id, "splat")
    if not data:
        raise HTTPException(status_code=404, detail="Job cloud expired or not found.")
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="aerotower_{job_id}.splat"'},
    )


@app.get("/api/jobs/{job_id}/cloud.ply")
def download_ply(job_id: str) -> Response:
    item = JOB_CACHE.get(job_id)
    data = item["ply"] if item else load_cloud_bytes(job_id, "ply")
    if not data:
        raise HTTPException(status_code=404, detail="Job cloud expired or not found.")
    return Response(
        content=data,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="aerotower_{job_id}.ply"'},
    )


@app.get("/api/jobs/{job_id}/report.csv")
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


@app.get("/api/jobs/{job_id}/report.html", response_class=HTMLResponse)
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
<div class="meta">Job {html.escape(job_id)} &middot; Tower {html.escape(str(rep.get('towerName', '')))} &middot; SAM: {html.escape(job['samMode'])} &middot; 3DGS: {html.escape(job['gsplatMode'])}</div>
<div class="kpis">
  <div class="kpi"><span>3DGS Splats</span><strong>{int(rep.get('splatPointCount', 0)):,}</strong></div>
  <div class="kpi"><span>Segmented Assets</span><strong>{int(rep.get('segmentedAssetCount', 0))}</strong></div>
  <div class="kpi"><span>RF Verified</span><strong>{int(rep.get('verifiedAssetCount', 0))}</strong></div>
  <div class="kpi"><span>Synced Frames</span><strong>{int(rep.get('syncedFrameCount', 0))}</strong></div>
</div>
<div class="imgs">{imgs}</div>
<table><thead><tr><th>Asset ID</th><th>Type</th><th>Ring / Height</th><th>Azimuth</th><th>RAT / Band</th><th>ARFCN / PCI</th><th>Peak RSRP</th><th>Status</th></tr></thead>
<tbody>{rows_html}</tbody></table>
</body></html>"""
    return HTMLResponse(content=doc)
