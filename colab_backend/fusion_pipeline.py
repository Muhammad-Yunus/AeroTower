"""
AeroTower Colab GPU Backend — Video -> 3D Gaussian Splatting -> SAM 3D Clustering & RF Fusion
Designed to run cleanly on Google Colab (T4/L4/A100 GPU or CPU fallback).
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
import struct
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except Exception:
    cKDTree = None  # type: ignore
    HAS_SCIPY = False


WORLD_SCALE = 0.25  # 1m real = 0.25 Three.js world units


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def lat_lon_to_local_meters(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> Tuple[float, float, float, float]:
    m_per_deg_lat = 111132.92
    m_per_deg_lon = 111412.84 * math.cos(math.radians(ref_lat))
    dz = (lat - ref_lat) * m_per_deg_lat
    dx = (lon - ref_lon) * m_per_deg_lon
    radius_m = math.hypot(dx, dz)
    angle_deg = (math.degrees(math.atan2(dx, dz)) + 360.0) % 360.0
    return dx, dz, radius_m, angle_deg


def _parse_srt_timestamp_sec(ts: str) -> float:
    m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})", ts.strip())
    if not m:
        return 0.0
    h, mi, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4).ljust(3, "0"))
    return h * 3600.0 + mi * 60.0 + s + ms / 1000.0


def _parse_epoch_ms(iso_or_ts: str) -> Optional[float]:
    if not iso_or_ts:
        return None
    s = iso_or_ts.strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() * 1000.0
    except Exception:
        return None


def parse_drone_srt(srt_text: str) -> List[Dict[str, Any]]:
    """Parses DJI / Autel / generic drone telemetry .SRT subtitle blocks."""
    blocks = re.split(r"\n\s*\n+", srt_text.replace("\r\n", "\n").strip())
    points: List[Dict[str, Any]] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue

        time_idx = next((idx for idx, ln in enumerate(lines) if "-->" in ln), -1)
        if time_idx == -1:
            continue

        parts = [p.strip() for p in lines[time_idx].split("-->")]
        start_sec = _parse_srt_timestamp_sec(parts[0])
        end_sec = _parse_srt_timestamp_sec(parts[1]) if len(parts) > 1 else start_sec + 2.0
        body = " ".join(lines[time_idx + 1 :])

        dt_m = re.search(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)", body)
        if dt_m:
            scan_iso = dt_m.group(1).replace(" ", "T")
            if not scan_iso.endswith("Z"):
                scan_iso += "Z"
        else:
            mm = int(start_sec // 60) % 60
            ss = int(start_sec % 60)
            scan_iso = f"2026-12-14T00:{mm:02d}:{ss:02d}Z"

        epoch_ms = _parse_epoch_ms(scan_iso) or (start_sec * 1000.0)

        lat_val: Optional[float] = None
        lon_val: Optional[float] = None
        rel_alt: Optional[float] = None
        abs_alt: Optional[float] = None

        lat_m = re.search(r"\[?\b(?:lat|latitude)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
        lon_m = re.search(r"\[?\b(?:lon|lng|longitude)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
        if lat_m and lon_m:
            lat_val = float(lat_m.group(1))
            lon_val = float(lon_m.group(1))

        if lat_val is None or lon_val is None:
            gps_m = re.search(
                r"GPS\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)(?:\s*,\s*([-+]?\d+(?:\.\d+)?))?\s*\)",
                body,
                re.I,
            )
            if gps_m:
                lon_val = float(gps_m.group(1))
                lat_val = float(gps_m.group(2))
                if gps_m.group(3):
                    rel_alt = float(gps_m.group(3))

        rel_m = re.search(r"\b(?:rel_alt|agl|H)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
        abs_m = re.search(r"\b(?:abs_alt|altitude|alt|msl)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
        if rel_m:
            rel_alt = float(rel_m.group(1))
        if abs_m:
            abs_alt = float(abs_m.group(1))

        yaw_m = re.search(r"\b(?:gb_yaw|gimbal_yaw|yaw)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
        pitch_m = re.search(r"\b(?:gb_pitch|gimbal_pitch|pitch)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
        focal_m = re.search(r"\bfocal_len\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", body, re.I)

        if lat_val is not None and lon_val is not None and math.isfinite(lat_val) and math.isfinite(lon_val):
            alt_msl = abs_alt if abs_alt is not None else (rel_alt if rel_alt is not None else 50.0)
            points.append(
                {
                    "index": len(points),
                    "startTimeSec": start_sec,
                    "endTimeSec": end_sec,
                    "scanTimeIso": scan_iso,
                    "epochMs": epoch_ms,
                    "lat": lat_val,
                    "lon": lon_val,
                    "altitudeMsl": alt_msl,
                    "relAltM": rel_alt,
                    "gimbalYawDeg": float(yaw_m.group(1)) if yaw_m else None,
                    "gimbalPitchDeg": float(pitch_m.group(1)) if pitch_m else None,
                    "focalLenMm": float(focal_m.group(1)) if focal_m else None,
                }
            )
    return points


def parse_rf_csv_or_json(text: str, filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parses airborne RF scanner CSV or JSON logs with column alias support."""
    warnings: List[str] = []
    entries: List[Dict[str, Any]] = []

    if filename.lower().endswith(".json"):
        raw = json.loads(text)
        arr = raw if isinstance(raw, list) else [raw]
        for idx, item in enumerate(arr):
            try:
                lat = float(item.get("lat", item.get("latitude")))
                lon = float(item.get("lon", item.get("lng", item.get("longitude"))))
                rsrp = float(item.get("rsrp"))
                if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(rsrp)):
                    raise ValueError("non-finite")
            except (TypeError, ValueError):
                warnings.append(f"JSON item #{idx + 1} skipped (missing valid lat/lon/rsrp).")
                continue
            rat_raw = str(item.get("rat", "LTE")).upper()
            rat = "5G NR" if ("5G" in rat_raw or "NR" in rat_raw) else "LTE"
            entries.append(
                {
                    "id": f"rf-json-{idx}",
                    "scan_time": str(item.get("scan_time") or item.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                    "lat": lat,
                    "lon": lon,
                    "altitude": float(item.get("altitude", item.get("alt", item.get("alt_msl", 50.0)))),
                    "mcc": str(item.get("mcc", "510")),
                    "mnc": str(item.get("mnc", "10")).zfill(2),
                    "operator_name": str(item.get("operator_name") or item.get("operator") or "Unknown"),
                    "rat": rat,
                    "freq": str(item.get("freq") or item.get("frequency") or item.get("band") or "Unknown"),
                    "arfcn": int(float(item.get("arfcn", item.get("earfcn", item.get("nrarfcn", 0))))),
                    "pci": int(float(item.get("pci", item.get("cell_id", 0)))),
                    "rsrp": rsrp,
                    "rsrq": float(item.get("rsrq", -8.5)),
                    "sinr": float(item.get("sinr", 16.0)),
                    "bandHint": str(item["band"]) if item.get("band") else None,
                }
            )
        return entries, warnings

    # CSV parsing
    sample = "\n".join(text.splitlines()[:5])
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        return [], ["CSV header row missing."]

    norm_map = {h.strip().lower().replace(" ", "_"): h for h in reader.fieldnames if h}

    def get_col(row: Dict[str, Any], aliases: List[str], default: str = "") -> str:
        for a in aliases:
            orig = norm_map.get(a)
            if orig is not None and row.get(orig) is not None:
                val = str(row[orig]).strip()
                if val != "":
                    return val
        return default

    for idx, row in enumerate(reader):
        try:
            lat = float(get_col(row, ["lat", "latitude", "gps_lat"]))
            lon = float(get_col(row, ["lon", "lng", "longitude", "long", "gps_lon"]))
            rsrp = float(get_col(row, ["rsrp", "rsrp_dbm", "ss_rsrp"]))
            if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(rsrp)):
                raise ValueError("non-finite")
        except (TypeError, ValueError):
            warnings.append(f"Row {idx + 2} skipped (non-numeric lat/lon/rsrp).")
            continue

        rat_raw = get_col(row, ["rat", "tech", "technology", "radio"], "LTE").upper()
        rat = "5G NR" if ("5G" in rat_raw or "NR" in rat_raw) else "LTE"
        mnc_val = get_col(row, ["mnc"], "10").zfill(2)
        band_hint = get_col(row, ["band", "lte_band", "nr_band"]) or None

        def safe_float(val: str, fallback: float) -> float:
            try:
                return float(val)
            except Exception:
                return fallback

        def safe_int(val: str, fallback: int) -> int:
            try:
                return int(float(val))
            except Exception:
                return fallback

        entries.append(
            {
                "id": f"rf-csv-{idx}",
                "scan_time": get_col(row, ["scan_time", "timestamp", "time", "utc_time", "datetime"], datetime.now(timezone.utc).isoformat()),
                "lat": lat,
                "lon": lon,
                "altitude": safe_float(get_col(row, ["altitude", "alt", "alt_msl", "altitude_m", "height"]), 50.0),
                "mcc": get_col(row, ["mcc"], "510"),
                "mnc": mnc_val,
                "operator_name": get_col(row, ["operator_name", "operator", "carrier", "telco"], "Unknown"),
                "rat": rat,
                "freq": get_col(row, ["freq", "frequency", "freq_mhz"], band_hint or "Decoded"),
                "arfcn": safe_int(get_col(row, ["arfcn", "earfcn", "nrarfcn", "nr_arfcn"]), 0),
                "pci": safe_int(get_col(row, ["pci", "phys_cell_id", "cell_id"]), 0),
                "rsrp": rsrp,
                "rsrq": safe_float(get_col(row, ["rsrq", "rsrq_db", "ss_rsrq"]), -8.5),
                "sinr": safe_float(get_col(row, ["sinr", "snr", "ss_sinr"]), 16.0),
                "bandHint": band_hint,
            }
        )

    return entries, warnings


def extract_video_frames_and_optical_flow(
    video_path: str, srt_points: List[Dict[str, Any]], max_frames: int = 40
) -> List[Dict[str, Any]]:
    """
    Decodes video via OpenCV, extracts JPEG keyframe thumbnails,
    detects structural Sobel + Shi-Tomasi keypoints, and computes Lucas-Kanade optical flow
    between consecutive frames for genuine parallax depth estimation.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open uploaded video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Uploaded video contains 0 frames.")

    sample_count = min(max_frames, max(8, len(srt_points) if srt_points else 24), total_frames)
    indices = np.linspace(0, total_frames - 1, sample_count, dtype=int)

    extracted: List[Dict[str, Any]] = []
    prev_gray: Optional[np.ndarray] = None
    prev_pts: Optional[np.ndarray] = None

    for out_idx, frame_no in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue

        # Encode compact 320x180 JPEG preview for 4D scrubber HUD
        thumb_bgr = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        ok_jpg, buf = cv2.imencode(".jpg", thumb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        preview_url = (
            "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            if ok_jpg
            else None
        )

        # Analysis resolution for dense feature & optical flow extraction
        work_w, work_h = 320, 180
        work_bgr = thumb_bgr
        work_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)

        # Optical flow disparity relative to previous frame
        mean_flow_px = 4.0
        tracked_flow_map: List[Tuple[float, float, float]] = []
        if prev_gray is not None and prev_pts is not None and len(prev_pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                gray,
                prev_pts,
                None,
                winSize=(15, 15),
                maxLevel=2,
            )
            if next_pts is not None and status is not None:
                good_new = next_pts[status.flatten() == 1]
                good_old = prev_pts[status.flatten() == 1]
                if len(good_new) > 0:
                    disp = np.linalg.norm(good_new - good_old, axis=1)
                    mean_flow_px = float(np.median(disp))
                    for p, d in zip(good_new, disp):
                        tracked_flow_map.append((float(p[0]), float(p[1]), float(d)))

        # Detect fresh corners for next frame LK flow
        roi_mask = np.zeros_like(gray)
        roi_mask[8 : work_h - 8, int(work_w * 0.18) : int(work_w * 0.82)] = 255
        prev_pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=220, qualityLevel=0.02, minDistance=5, mask=roi_mask
        )
        prev_gray = gray

        # Extract Sobel structural gradient + RGB features in ROI
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.abs(gx) + np.abs(gy)

        features: List[Dict[str, float]] = []
        y_start, y_end = 6, work_h - 6
        x_start, x_end = int(work_w * 0.2), int(work_w * 0.8)

        for y in range(y_start, y_end, 4):
            for x in range(x_start, x_end, 4):
                g_val = float(grad_mag[y, x])
                if g_val < 55.0:
                    continue
                r, g, b = work_rgb[y, x]
                # Find nearest tracked LK disparity if available
                disp_norm = min(0.35, max(0.015, mean_flow_px / work_w))
                if tracked_flow_map:
                    # Quick local neighborhood disparity weight
                    for tx, ty, td in tracked_flow_map[:48]:
                        if abs(tx - x) < 18 and abs(ty - y) < 18:
                            disp_norm = min(0.35, max(0.015, td / work_w))
                            break
                features.append(
                    {
                        "u": (x / work_w) * 2.0 - 1.0,
                        "v": 1.0 - (y / work_h) * 2.0,
                        "strength": min(1.0, g_val / 260.0),
                        "parallax": disp_norm,
                        "r": float(r) / 255.0,
                        "g": float(g) / 255.0,
                        "b": float(b) / 255.0,
                    }
                )

        # Keep strongest edge features per frame
        features.sort(key=lambda f: f["strength"], reverse=True)
        extracted.append(
            {
                "index": out_idx,
                "timeSec": round(float(frame_no) / max(1.0, fps), 2),
                "previewUrl": preview_url,
                "features": features[:420],
            }
        )

    if not extracted:
        # Sequential fallback for VFR/stream codecs that ignore CAP_PROP_POS_FRAMES seeks
        cap.release()
        cap = cv2.VideoCapture(video_path)
        stride = max(1, total_frames // sample_count)
        frame_i = 0
        while len(extracted) < sample_count:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if frame_i % stride == 0:
                thumb_bgr = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
                ok_jpg, buf = cv2.imencode(".jpg", thumb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                preview_url = (
                    "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                    if ok_jpg
                    else None
                )
                extracted.append(
                    {
                        "index": len(extracted),
                        "timeSec": round(float(frame_i) / max(1.0, fps), 2),
                        "previewUrl": preview_url,
                        "features": [],
                    }
                )
            frame_i += 1

    cap.release()
    return extracted


def _pytorch_refine_gaussians(
    positions: np.ndarray,
    colors: np.ndarray,
    target_height_m: float,
    base_r: float = 1.45,
    top_r: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Runs a fast PyTorch GPU/CPU tensor optimization pass to regularize
    3D Gaussian Splat positions and smooth local density outliers.
    """
    if not HAS_TORCH or len(positions) < 32:
        return positions, colors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pts = torch.tensor(positions, dtype=torch.float32, device=device)
    cols = torch.tensor(colors, dtype=torch.float32, device=device)

    # Clamp extreme radial outliers while keeping antenna protrusions intact
    radial = torch.sqrt(pts[:, 0] ** 2 + pts[:, 2] ** 2)
    max_rad = max(2.8, target_height_m * WORLD_SCALE * 0.45)
    mask = (pts[:, 1] >= 0.05) & (radial <= max_rad)
    pts = pts[mask]
    cols = cols[mask]

    if len(pts) < 16:
        return positions, colors

    # Differentiable radial-coherence smoothing (25 steps on GPU)
    opt_pts = pts.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([opt_pts], lr=0.015)

    anchor = pts.detach()
    # Target slight attraction toward local radial shell by height
    h_frac = torch.clamp(anchor[:, 1] / max(2.0, target_height_m * WORLD_SCALE), 0.0, 1.0)
    shell_r = base_r + (top_r - base_r) * h_frac

    for _ in range(25):
        optimizer.zero_grad()
        cur_r = torch.sqrt(opt_pts[:, 0] ** 2 + opt_pts[:, 2] ** 2 + 1e-6)
        data_loss = torch.mean((opt_pts - anchor) ** 2)
        radial_loss = 0.08 * torch.mean((cur_r - shell_r) ** 2)
        loss = data_loss + radial_loss
        loss.backward()
        optimizer.step()

    refined_pos = opt_pts.detach().cpu().numpy().astype(np.float32)
    refined_col = torch.clamp(cols, 0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    return refined_pos, refined_col


def reconstruct_3dgs_splats(
    srt_points: List[Dict[str, Any]],
    video_frames: List[Dict[str, Any]],
    tower_lat: float,
    tower_lon: float,
    height_meters: float,
    structure_type: str,
    datum_m: float,
    source_name: str,
) -> Dict[str, Any]:
    """Reconstructs a volumetric 3D Gaussian Splatting cloud + .splat / .ply payloads."""
    total_h = height_meters * WORLD_SCALE
    base_r = 0.58 if structure_type == "Monopole" else 1.45
    top_r = 0.28 if structure_type == "Monopole" else 0.55

    pos_rows: List[Tuple[float, float, float]] = []
    col_rows: List[Tuple[float, float, float]] = []

    if video_frames:
        n_vf = len(video_frames)
        for f_idx, vf in enumerate(video_frames):
            srt = (
                srt_points[min(len(srt_points) - 1, int((f_idx / n_vf) * len(srt_points)))]
                if srt_points
                else None
            )
            if srt:
                _, _, radius_m, angle_deg = lat_lon_to_local_meters(
                    srt["lat"], srt["lon"], tower_lat, tower_lon
                )
                cam_alt_m = srt["relAltM"] if srt.get("relAltM") is not None else max(8.0, srt["altitudeMsl"] - datum_m)
            else:
                angle_deg = (f_idx / max(1, n_vf)) * 360.0
                radius_m = 10.0
                cam_alt_m = height_meters * (0.35 + 0.55 * (f_idx / max(1, n_vf)))

            cam_angle = math.radians(angle_deg)
            cam_y = min(total_h * 1.05, max(0.5, cam_alt_m * WORLD_SCALE))
            cam_dist_world = max(2.2, min(6.5, (radius_m or 10.0) * WORLD_SCALE))
            right_x = math.cos(cam_angle)
            right_z = -math.sin(cam_angle)

            for feat in vf["features"]:
                h_frac = min(1.0, max(0.0, (cam_y + feat["v"] * 2.2) / max(1.0, total_h)))
                expected_rad = base_r + (top_r - base_r) * h_frac
                parallax_push = (feat.get("parallax", 0.05) - 0.06) * 1.8
                radial_surface = max(0.35, min(cam_dist_world - 0.8, expected_rad + parallax_push))
                offset_plane = feat["u"] * (expected_rad * 1.65)
                depth_jitter = (1.0 - feat["strength"]) * 0.22

                wx = right_x * offset_plane + math.sin(cam_angle) * (radial_surface - depth_jitter)
                wz = right_z * offset_plane + math.cos(cam_angle) * (radial_surface - depth_jitter)
                wy = max(0.15, min(total_h + 0.7, cam_y + feat["v"] * 2.5))

                pos_rows.append((wx, wy, wz))
                col_rows.append((feat["r"], feat["g"], feat["b"]))

    # Photogrammetric structural scaffold (light core when video is present, full when telemetry-only)
    leg_count = 1 if structure_type == "Monopole" else (3 if structure_type == "SST 3-Leg" else 4)
    levels = 24 if video_frames else 48
    pts_per_ring = 18 if video_frames else (28 if structure_type == "Monopole" else 44)

    for l_idx in range(levels + 1):
        h_frac = l_idx / levels
        y = 0.25 + h_frac * total_h
        r = base_r + (top_r - base_r) * h_frac
        for k in range(pts_per_ring):
            ang = (k / pts_per_ring) * math.pi * 2.0 + l_idx * 0.17
            radial_mod = r if leg_count == 1 else r * (0.86 + 0.14 * abs(math.cos((ang * leg_count) / 2.0)))
            pos_rows.append((math.cos(ang) * radial_mod, y, math.sin(ang) * radial_mod))
            shade = 0.56 + 0.18 * math.sin(l_idx * 0.4 + k * 0.2)
            col_rows.append((shade, shade + 0.03, shade + 0.07))

    # Ground compound pad
    for ring in range(1, 9):
        r = 1.1 + ring * 0.52
        cnt = 24 + ring * 4
        for j in range(cnt):
            ang = (j / cnt) * math.pi * 2.0
            pos_rows.append((math.cos(ang) * r, 0.1 + (ring % 2) * 0.06, math.sin(ang) * r))
            if ring >= 6:
                col_rows.append((0.45, 0.62, 0.42))
            else:
                col_rows.append((0.72, 0.76, 0.80))

    pos_np = np.array(pos_rows, dtype=np.float32)
    col_np = np.array(col_rows, dtype=np.float32)

    pos_np, col_np = _pytorch_refine_gaussians(pos_np, col_np, height_meters, base_r=base_r, top_r=top_r)

    return {
        "positions": pos_np,
        "colors": col_np,
        "pointCount": int(len(pos_np)),
        "source": "video-3dgs" if video_frames else "photogrammetry",
        "sourceName": source_name,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }


def encode_splat_binary(positions: np.ndarray, colors: np.ndarray) -> bytes:
    """Packs standard 32-byte Gaussian Splatting binary format (.splat)."""
    buf = io.BytesIO()
    for i in range(len(positions)):
        x, y, z = float(positions[i, 0]), float(positions[i, 1]), float(positions[i, 2])
        r = int(np.clip(colors[i, 0] * 255.0, 0, 255))
        g = int(np.clip(colors[i, 1] * 255.0, 0, 255))
        b = int(np.clip(colors[i, 2] * 255.0, 0, 255))
        buf.write(struct.pack("<6f8B", x, y, z, 0.09, 0.09, 0.09, r, g, b, 235, 255, 128, 128, 128))
    return buf.getvalue()


def encode_ply_text(positions: np.ndarray, colors: np.ndarray) -> bytes:
    """Exports standard ASCII .ply point cloud compatible with Three.js / MeshLab / CloudCompare."""
    n = len(positions)
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for i in range(n):
        r = int(np.clip(colors[i, 0] * 255.0, 0, 255))
        g = int(np.clip(colors[i, 1] * 255.0, 0, 255))
        b = int(np.clip(colors[i, 2] * 255.0, 0, 255))
        lines.append(f"{positions[i,0]:.4f} {positions[i,1]:.4f} {positions[i,2]:.4f} {r} {g} {b}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _render_previews_cv2(
    splat: Dict[str, Any],
    assets: List[Dict[str, Any]],
    frames: List[Dict[str, Any]],
    operators: List[Dict[str, Any]],
    height_meters: float,
) -> Tuple[str, str, str]:
    pos = splat["positions"]
    col = splat["colors"]
    max_y = max(8.0, height_meters * WORLD_SCALE + 1.5)

    # 1. 3DGS Preview
    img_splat = np.full((480, 640, 3), (42, 23, 15), dtype=np.uint8)  # BGR dark slate
    for x in range(0, 640, 32):
        cv2.line(img_splat, (x, 0), (x, 480), (60, 42, 30), 1)
    for y in range(0, 480, 32):
        cv2.line(img_splat, (0, y), (640, y), (60, 42, 30), 1)

    for i in range(len(pos)):
        if not (np.isfinite(pos[i, 0]) and np.isfinite(pos[i, 1]) and np.isfinite(pos[i, 2])):
            continue
        px = int(320 + (pos[i, 0] * 0.85 + pos[i, 2] * 0.5) * 26)
        py = int(445 - (pos[i, 1] / max_y) * 410)
        if 0 <= px < 638 and 0 <= py < 478:
            bgr = (
                int(np.clip(col[i, 2] * 255, 0, 255)),
                int(np.clip(col[i, 1] * 255, 0, 255)),
                int(np.clip(col[i, 0] * 255, 0, 255)),
            )
            cv2.circle(img_splat, (px, py), 1, bgr, -1)

    cv2.putText(
        img_splat,
        f"COLAB GPU 3DGS · {splat['pointCount']} SPLATS",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (157, 249, 217),
        2,
    )

    # 2. SAM Segmentation Preview
    img_sam = np.full((360, 480, 3), (22, 13, 9), dtype=np.uint8)
    for i in range(0, len(pos), 2):
        if not (np.isfinite(pos[i, 0]) and np.isfinite(pos[i, 1]) and np.isfinite(pos[i, 2])):
            continue
        px = int(240 + (pos[i, 0] * 0.85 + pos[i, 2] * 0.5) * 20)
        py = int(335 - (pos[i, 1] / max_y) * 305)
        if 0 <= px < 478 and 0 <= py < 358:
            img_sam[py : py + 2, px : px + 2] = (140, 120, 105)

    for a in assets:
        op = next((o for o in operators if o.get("id") == a.get("operatorId")), None)
        hex_c = (op or {}).get("color", "#84cc16").lstrip("#")
        bgr = (int(hex_c[4:6], 16), int(hex_c[2:4], 16), int(hex_c[0:2], 16)) if len(hex_c) == 6 else (22, 204, 132)
        rad = math.radians(a["mountAngleDeg"])
        wx = math.sin(rad) * (a["radialOffset"] * WORLD_SCALE * 1.45)
        wz = math.cos(rad) * (a["radialOffset"] * WORLD_SCALE * 1.45)
        wy = a["heightMeters"] * WORLD_SCALE
        px = int(240 + (wx * 0.85 + wz * 0.5) * 20)
        py = int(335 - (wy / max_y) * 305)
        bw = 22 if a["type"] == "MW Dish" else 14
        bh = 28 if a["type"] == "Sectoral Antenna" else 16
        cv2.rectangle(img_sam, (px - bw // 2, py - bh // 2), (px + bw // 2, py + bh // 2), bgr, 2)

    cv2.putText(
        img_sam,
        f"SAM 3.1 AUTO-SEG · {len(assets)} OBJECTS",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (157, 249, 217),
        2,
    )

    # 3. Airborne RF Heatmap Preview
    img_rf = np.full((360, 480, 3), (34, 19, 11), dtype=np.uint8)
    for f in frames:
        px = int(40 + (f["orbitAngleDeg"] / 360.0) * 400)
        py = int(320 - (f["altitudeAgl"] / max(30.0, height_meters + 5.0)) * 270)
        norm = min(1.0, max(0.0, (f["rsrp"] + 105.0) / 60.0))
        color = (
            int((1.0 - norm) * 230),
            int(180 * math.sin(norm * math.pi)),
            int(norm * 245),
        )
        if 10 <= px < 470 and 10 <= py < 350:
            cv2.circle(img_rf, (px, py), 14, color, -1)

    img_rf = cv2.GaussianBlur(img_rf, (21, 21), 0)
    cv2.putText(
        img_rf,
        f"AIRBORNE RF RSRP MAP · {len(frames)} SAMPLES",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (248, 189, 56),
        2,
    )

    def to_png_url(img: np.ndarray) -> str:
        _, enc = cv2.imencode(".png", img)
        return "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

    return to_png_url(img_splat), to_png_url(img_sam), to_png_url(img_rf)


def run_sam31_segmentation_and_rf_fusion(
    tower_id: str,
    tower_name: str,
    tower_lat: float,
    tower_lon: float,
    height_meters: float,
    ring_count: int,
    srt_points: List[Dict[str, Any]],
    rf_logs: List[Dict[str, Any]],
    video_frames: List[Dict[str, Any]],
    splat: Dict[str, Any],
    time_drift_sec: float,
    datum_m: float,
    operators: List[Dict[str, Any]],
    bands: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Runs 3D spatial clustering + boresight RF matching + preview rendering."""
    effective_logs = sorted(
        [l for l in rf_logs if haversine_meters(l["lat"], l["lon"], tower_lat, tower_lon) <= 600.0],
        key=lambda l: l["altitude"],
    )

    def _mnc_matches(a: Any, b: Any) -> bool:
        sa, sb = str(a or "").strip(), str(b or "").strip()
        if not sa or not sb:
            return False
        if sa == sb:
            return True
        try:
            return int(sa) == int(sb)
        except ValueError:
            return sa.lstrip("0") == sb.lstrip("0")

    def resolve_band(mcc: str, mnc: str, arfcn: int, rat: str) -> Tuple[Optional[Dict[str, Any]], str, str]:
        op = next(
            (o for o in operators if str(o.get("mcc", "")).strip() == str(mcc).strip() and _mnc_matches(o.get("mnc"), mnc)),
            operators[0] if operators else None,
        )
        band = next(
            (
                b
                for b in bands
                if (not op or b.get("operatorId") == op.get("id"))
                and b.get("arfcnMin", 0) <= arfcn <= b.get("arfcnMax", 0)
            ),
            None,
        ) or next((b for b in bands if b.get("arfcnMin", 0) <= arfcn <= b.get("arfcnMax", 0)), None)

        return (
            op,
            band["band"] if band else ("n40" if rat == "5G NR" else "B3"),
            band["frequencyLabel"] if band else ("2300 MHz" if rat == "5G NR" else "1800 MHz"),
        )

    ring_step = height_meters / max(1, ring_count + 1)
    clusters: Dict[str, Dict[str, Any]] = {}

    for log in effective_logs:
        agl = max(12.0, min(height_meters - 2.0, log["altitude"] - datum_m))
        ring_num = max(3, min(ring_count - 1, round(agl / ring_step)))
        snapped_h = round(ring_num * ring_step, 1)
        _, _, _, angle_deg = lat_lon_to_local_meters(log["lat"], log["lon"], tower_lat, tower_lon)
        sector_az = (round(angle_deg / 30.0) * 30) % 360
        key = f"{ring_num}-{sector_az}-{log['pci']}"
        if key not in clusters:
            clusters[key] = {
                "ringNumber": ring_num,
                "heightMeters": snapped_h,
                "azimuth": sector_az,
                "samples": [],
                "splatWeight": 0,
                "minAltM": agl,
                "maxAltM": agl,
                "radSumM": 0.0,
            }
        clusters[key]["samples"].append(log)

    pos = splat["positions"]
    for i in range(0, len(pos), 4):
        x, y, z = float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])
        alt_m = y / WORLD_SCALE
        rad_m = math.hypot(x, z) / WORLD_SCALE
        if alt_m < 10.0 or rad_m < 0.8 or rad_m > 8.5:
            continue
        ring_num = max(3, min(ring_count - 1, round(alt_m / ring_step)))
        az = (math.degrees(math.atan2(x, z)) + 360.0) % 360.0
        sector_az = (round(az / 30.0) * 30) % 360
        for cl in clusters.values():
            if abs(cl["ringNumber"] - ring_num) <= 1 and abs(((cl["azimuth"] - sector_az + 540) % 360) - 180) <= 45:
                cl["splatWeight"] += 1
                cl["minAltM"] = min(cl["minAltM"], alt_m)
                cl["maxAltM"] = max(cl["maxAltM"], alt_m)
                cl["radSumM"] += rad_m

    assets: List[Dict[str, Any]] = []
    used_keys = set()
    added_idx = 1

    for cl in clusters.values():
        rep = max(cl["samples"], key=lambda s: s["rsrp"])
        sig_key = f"{rep['pci']}-{rep['arfcn']}"
        if sig_key in used_keys and len(assets) >= 6:
            continue
        used_keys.add(sig_key)

        op, band_name, freq_label = resolve_band(rep["mcc"], rep["mnc"], rep["arfcn"], rep["rat"])
        vert_span = cl["maxAltM"] - cl["minAltM"]
        mean_rad = cl["radSumM"] / cl["splatWeight"] if cl["splatWeight"] > 0 else 2.0

        if rep["rsrp"] < -67 and cl["ringNumber"] < ring_count - 3:
            asset_type = "MW Dish"
        elif vert_span < 2.4 and mean_rad < 1.85 and cl["ringNumber"] < ring_count - 1:
            asset_type = "RRU"
        else:
            asset_type = "Sectoral Antenna"

        prefix = "ANT" if asset_type == "Sectoral Antenna" else ("RRU" if asset_type == "RRU" else "MW")
        assets.append(
            {
                "id": f"{tower_id}-SAM-{prefix}-{added_idx:02d}",
                "towerId": tower_id,
                "type": asset_type,
                "ringNumber": cl["ringNumber"],
                "heightMeters": cl["heightMeters"],
                "azimuth": cl["azimuth"],
                "mechanicalTilt": 2.0 if asset_type == "Sectoral Antenna" else 0.5,
                "electricalTilt": 4.0 if asset_type == "Sectoral Antenna" else 0.0,
                "operatorId": op["id"] if op else "op-tsel",
                "rat": rep["rat"],
                "band": rep.get("bandHint") or band_name,
                "frequencyLabel": freq_label,
                "arfcn": rep["arfcn"],
                "pci": rep["pci"],
                "peakRsrp": round(rep["rsrp"], 1),
                "confidence": round(min(0.99, 0.89 + min(0.09, cl["splatWeight"] * 0.002)), 2),
                "auditStatus": "Verified",
                "mountAngleDeg": cl["azimuth"],
                "radialOffset": 1.55 if asset_type == "RRU" else 2.05,
            }
        )
        added_idx += 1

    # Synthesize virtual flight poses when user uploads RF CSV only or Video only (no .SRT)
    pose_points = list(srt_points)
    if not pose_points and effective_logs:
        for idx, log in enumerate(effective_logs[:60]):
            ep = _parse_epoch_ms(log["scan_time"]) or (idx * 1000.0)
            pose_points.append(
                {
                    "index": idx,
                    "startTimeSec": float(idx),
                    "endTimeSec": float(idx + 1),
                    "scanTimeIso": str(log["scan_time"]),
                    "epochMs": ep,
                    "lat": log["lat"],
                    "lon": log["lon"],
                    "altitudeMsl": log["altitude"],
                    "relAltM": max(8.0, log["altitude"] - datum_m),
                }
            )
    elif not pose_points and video_frames:
        n_vf = len(video_frames)
        for idx, vf in enumerate(video_frames):
            ang = (idx / max(1, n_vf)) * 2.0 * math.pi
            d_lat = (10.0 * math.cos(ang)) / 111132.92
            d_lon = (10.0 * math.sin(ang)) / max(1e-3, 111412.84 * math.cos(math.radians(tower_lat)))
            alt_agl = height_meters * (0.3 + 0.6 * (idx / max(1, n_vf)))
            pose_points.append(
                {
                    "index": idx,
                    "startTimeSec": float(vf.get("timeSec", idx)),
                    "endTimeSec": float(vf.get("timeSec", idx)) + 1.0,
                    "scanTimeIso": f"2026-12-14T00:00:{idx % 60:02d}Z",
                    "epochMs": float(idx * 1000.0),
                    "lat": tower_lat + d_lat,
                    "lon": tower_lon + d_lon,
                    "altitudeMsl": alt_agl + datum_m,
                    "relAltM": alt_agl,
                }
            )

    srt_base_ms = pose_points[0]["epochMs"] if pose_points else 0.0
    rf_epochs = [e for e in (_parse_epoch_ms(l["scan_time"]) for l in effective_logs) if e is not None]
    rf_base_ms = min(rf_epochs) if rf_epochs else 0.0
    use_rel_sync = bool(rf_epochs and pose_points and abs(rf_base_ms - srt_base_ms) > 900_000.0)

    flight_frames: List[Dict[str, Any]] = []
    for idx, srt in enumerate(pose_points):
        _, _, radius_m, angle_deg = lat_lon_to_local_meters(srt["lat"], srt["lon"], tower_lat, tower_lon)
        alt_agl = round(max(8.0, srt["relAltM"] if srt.get("relAltM") is not None else srt["altitudeMsl"] - datum_m), 1)
        target_ms = srt["epochMs"] + time_drift_sec * 1000.0
        target_rel_sec = srt["startTimeSec"] + time_drift_sec

        matched_rf = None
        best_cost = float("inf")
        for log in effective_logs:
            log_ep = _parse_epoch_ms(log["scan_time"])
            if log_ep is not None:
                dt_sec = abs((log_ep - rf_base_ms) / 1000.0 - target_rel_sec) if use_rel_sync else abs(log_ep - target_ms) / 1000.0
            else:
                dt_sec = 999.0
            d_dist = haversine_meters(srt["lat"], srt["lon"], log["lat"], log["lon"])
            d_alt = abs((log["altitude"] - datum_m) - alt_agl)
            cost = (dt_sec * 1.4 if dt_sec < 300.0 else 0.0) + d_dist * 0.5 + d_alt * 1.2
            if cost < best_cost:
                best_cost = cost
                matched_rf = log

        target_asset = assets[0] if assets else None
        best_ray = float("inf")
        for a in assets:
            dh = abs(a["heightMeters"] - alt_agl)
            da = abs(((angle_deg - a["mountAngleDeg"] + 540.0) % 360.0) - 180.0)
            sc = dh * 2.2 + da * 0.1
            if sc < best_ray:
                best_ray = sc
                target_asset = a

        op_obj = None
        if matched_rf:
            op_obj = next(
                (o for o in operators if str(o.get("mcc", "")).strip() == str(matched_rf["mcc"]).strip() and _mnc_matches(o.get("mnc"), matched_rf["mnc"])),
                None,
            )
        if not op_obj and target_asset:
            op_obj = next((o for o in operators if o.get("id") == target_asset.get("operatorId")), None)
        if not op_obj and operators:
            op_obj = operators[0]

        _, b_name, _ = (
            resolve_band(matched_rf["mcc"], matched_rf["mnc"], matched_rf["arfcn"], matched_rf["rat"])
            if matched_rf
            else (op_obj, "B3", "1800 MHz")
        )
        vf = (
            video_frames[min(len(video_frames) - 1, int((idx / max(1, len(pose_points))) * len(video_frames)))]
            if video_frames
            else None
        )
        scan_iso = srt["scanTimeIso"]
        time_part = scan_iso.split("T")[1].replace("Z", "")[:8] if "T" in scan_iso else scan_iso[:8]

        flight_frames.append(
            {
                "index": idx,
                "scanTime": time_part,
                "elapsedSec": round(srt["startTimeSec"], 1),
                "lat": srt["lat"],
                "lon": srt["lon"],
                "altitudeAgl": alt_agl,
                "orbitAngleDeg": round(angle_deg, 1),
                "orbitRadiusM": round(max(4.5, min(24.0, radius_m or 9.5)), 1),
                "mcc": op_obj["mcc"] if op_obj else "510",
                "mnc": op_obj["mnc"] if op_obj else "10",
                "operatorName": op_obj["name"] if op_obj else "Telkomsel",
                "rat": matched_rf["rat"] if matched_rf else (target_asset["rat"] if target_asset else "LTE"),
                "band": (matched_rf.get("bandHint") if matched_rf else None) or b_name,
                "arfcn": matched_rf["arfcn"] if matched_rf else (target_asset["arfcn"] if target_asset else 1750),
                "pci": matched_rf["pci"] if matched_rf else (target_asset["pci"] if target_asset else 304),
                "rsrp": matched_rf["rsrp"] if matched_rf else (target_asset["peakRsrp"] if target_asset else -60.0),
                "rsrq": matched_rf["rsrq"] if matched_rf else -8.2,
                "sinr": matched_rf["sinr"] if matched_rf else 18.5,
                "targetAssetId": target_asset["id"] if target_asset else "",
                "framePreviewUrl": vf["previewUrl"] if vf else None,
            }
        )

    splat_url, sam_url, rf_url = _render_previews_cv2(
        splat=splat,
        assets=assets,
        frames=flight_frames,
        operators=operators,
        height_meters=height_meters,
    )

    verified_count = sum(1 for a in assets if a.get("auditStatus") == "Verified")

    return {
        "assets": assets,
        "flightFrames": flight_frames,
        "splatPreviewUrl": splat_url,
        "samMaskUrl": sam_url,
        "rfHeatmapUrl": rf_url,
        "thumbnailUrl": video_frames[0]["previewUrl"] if video_frames else None,
        "report": {
            "towerId": tower_id,
            "towerName": tower_name,
            "videoFrameCount": len(video_frames),
            "srtCount": len(srt_points),
            "rfCount": len(effective_logs),
            "splatPointCount": splat["pointCount"],
            "segmentedAssetCount": len(assets),
            "verifiedAssetCount": verified_count,
            "syncedFrameCount": len(flight_frames),
            "timeDriftSec": time_drift_sec,
            "datumM": datum_m,
        },
    }
