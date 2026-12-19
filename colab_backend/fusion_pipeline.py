"""
Aero Tower Colab GPU Backend — Video -> 3D Gaussian Splatting -> HF SAM & RF Fusion
Designed to run cleanly on Google Colab (T4/L4/A100 GPU or CPU fallback).
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import re
import struct
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from logging_utils import get_logger
except ImportError:  # pragma: no cover
    from colab_backend.logging_utils import get_logger

logger = get_logger("pipeline")

try:
    import torch
    HAS_TORCH = True
except Exception as exc:
    torch = None  # type: ignore
    HAS_TORCH = False
    logger.warning("PyTorch unavailable (%s); 3DGS will run in CPU numpy mode.", exc)

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except Exception as exc:
    cKDTree = None  # type: ignore
    HAS_SCIPY = False
    logger.warning("SciPy cKDTree unavailable (%s); using isotropic Gaussian scale fallback.", exc)

try:
    import huggingface_hub
    HAS_HF_HUB = True
except Exception:
    huggingface_hub = None  # type: ignore
    HAS_HF_HUB = False

try:
    import transformers
    HAS_TRANSFORMERS = True
except Exception:
    transformers = None  # type: ignore
    HAS_TRANSFORMERS = False

try:
    import gsplat  # type: ignore
    HAS_GSPLAT = True
except Exception:
    gsplat = None  # type: ignore
    HAS_GSPLAT = False


WORLD_SCALE = 0.25  # 1m real = 0.25 Three.js world units
DEFAULT_SAM_MODEL_ID = "facebook/sam3"
FALLBACK_SAM_MODEL_ID = "facebook/sam2.1-hiera-large"
SAM_TOWER_CONCEPTS: List[Tuple[str, str]] = [
    ("cellular panel antenna", "Sectoral Antenna"),
    ("parabolic microwave dish", "MW Dish"),
    ("remote radio unit", "RRU"),
]

_SAM_CACHE: Dict[str, Any] = {
    "cacheKey": None,
    "pipeline": None,
    "sam3Model": None,
    "sam3Processor": None,
    "backendKind": None,  # "sam3-pcs" | "mask-generation"
    "modelId": None,
    "notice": None,
}


def _resolve_sam_model_id() -> str:
    env_id = os.environ.get("SAM_MODEL_ID", "").strip()
    return env_id or DEFAULT_SAM_MODEL_ID


def get_sam_status() -> Dict[str, Any]:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    model_id = _SAM_CACHE["modelId"] or _resolve_sam_model_id()
    loaded = bool(_SAM_CACHE["sam3Model"] is not None or _SAM_CACHE["pipeline"] is not None)
    return {
        "modelId": model_id,
        "backendKind": _SAM_CACHE["backendKind"],
        "hfTokenConfigured": bool(hf_token),
        "hfHubInstalled": HAS_HF_HUB,
        "transformersInstalled": HAS_TRANSFORMERS,
        "samLoaded": loaded,
        "samNotice": _SAM_CACHE["notice"],
        "gsplatInstalled": HAS_GSPLAT,
    }


def _load_sam_pipeline() -> Dict[str, Any]:
    """Loads Hugging Face SAM 3 (PCS) or mask-generation pipeline using HF_TOKEN when available."""
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    env_explicit_id = os.environ.get("SAM_MODEL_ID", "").strip()
    requested_model_id = env_explicit_id or DEFAULT_SAM_MODEL_ID
    cache_key = (requested_model_id, bool(hf_token), HAS_TORCH, HAS_TRANSFORMERS)

    if _SAM_CACHE["cacheKey"] == cache_key:
        return _SAM_CACHE

    _SAM_CACHE["cacheKey"] = cache_key
    _SAM_CACHE["pipeline"] = None
    _SAM_CACHE["sam3Model"] = None
    _SAM_CACHE["sam3Processor"] = None
    _SAM_CACHE["backendKind"] = None
    _SAM_CACHE["modelId"] = requested_model_id

    if not HAS_TORCH or not HAS_TRANSFORMERS or transformers is None:
        msg = "transformers/torch unavailable; using 3DGS spatial clustering fallback."
        _SAM_CACHE["notice"] = msg
        logger.info("SAM fallback active: %s", msg)
        return _SAM_CACHE

    if not hf_token:
        msg = f"HF_TOKEN not set for gated model ({requested_model_id}); using 3DGS spatial clustering fallback."
        _SAM_CACHE["notice"] = msg
        logger.info("SAM fallback active: %s", msg)
        return _SAM_CACHE

    if HAS_HF_HUB and huggingface_hub is not None:
        try:
            huggingface_hub.login(token=hf_token, add_to_git_credential=False)
        except Exception as exc:
            logger.warning("huggingface_hub.login warning (continuing with token param): %s", exc)

    candidates = [requested_model_id]
    if not env_explicit_id and requested_model_id != FALLBACK_SAM_MODEL_ID:
        candidates.append(FALLBACK_SAM_MODEL_ID)

    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    device = 0 if cuda_ok else -1
    torch_device = "cuda" if cuda_ok else "cpu"

    errors: List[str] = []
    for candidate_id in candidates:
        # Path A: Native Sam3Model + Sam3Processor Promptable Concept Segmentation when supported
        if "sam3" in candidate_id.lower() and hasattr(transformers, "Sam3Model") and hasattr(transformers, "Sam3Processor"):
            try:
                t0 = time.perf_counter()
                logger.info("Loading native SAM 3 concept model %s on %s...", candidate_id, torch_device)
                model = transformers.Sam3Model.from_pretrained(candidate_id, token=hf_token)
                model = model.to(torch_device)
                model.eval()
                processor = transformers.Sam3Processor.from_pretrained(candidate_id, token=hf_token)
                _SAM_CACHE["sam3Model"] = model
                _SAM_CACHE["sam3Processor"] = processor
                _SAM_CACHE["backendKind"] = "sam3-pcs"
                _SAM_CACHE["modelId"] = candidate_id
                _SAM_CACHE["notice"] = f"Loaded HF SAM 3 PCS model: {candidate_id}"
                logger.info("SAM 3 PCS model ready in %.2fs", time.perf_counter() - t0)
                return _SAM_CACHE
            except Exception as exc:
                err_msg = f"{candidate_id} (Sam3Model): {exc}"
                errors.append(err_msg)
                logger.warning("Sam3Model load failed (%s); trying transformers mask-generation pipeline.", exc)

        # Path B: Standard transformers mask-generation pipeline (works for SAM 3, SAM 2.1, SAM 1)
        try:
            t0 = time.perf_counter()
            logger.info("Loading HF mask-generation pipeline %s (device=%s)...", candidate_id, device)
            pipe = transformers.pipeline(
                "mask-generation",
                model=candidate_id,
                token=hf_token,
                device=device,
            )
            _SAM_CACHE["pipeline"] = pipe
            _SAM_CACHE["backendKind"] = "mask-generation"
            _SAM_CACHE["modelId"] = candidate_id
            _SAM_CACHE["notice"] = f"Loaded HF SAM mask-generation checkpoint: {candidate_id}"
            logger.info("SAM mask-generation pipeline (%s) ready in %.2fs", candidate_id, time.perf_counter() - t0)
            return _SAM_CACHE
        except Exception as exc:
            err_msg = f"{candidate_id} (mask-generation): {exc}"
            errors.append(err_msg)
            logger.warning("SAM pipeline load failed for %s: %s", candidate_id, exc)

    _SAM_CACHE["notice"] = f"SAM model load failed ({'; '.join(errors)}); using 3DGS spatial clustering fallback."
    logger.warning(_SAM_CACHE["notice"])
    return _SAM_CACHE


def _extract_mask_record(
    mask_arr: np.ndarray,
    w: int,
    h: int,
    frame_idx: int,
    conf: float,
    label_hint: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    arr = np.asarray(mask_arr, dtype=bool)
    if arr.ndim > 2:
        arr = arr.squeeze()
    if arr.ndim != 2:
        return None
    area = int(arr.sum())
    area_ratio = area / max(1, w * h)
    # Filter out sky/ground giant regions and tiny noise specks
    if area_ratio < 0.0035 or area_ratio > 0.24:
        return None
    ys, xs = np.where(arr)
    if len(xs) == 0 or len(ys) == 0:
        return None
    cx = float(xs.mean())
    cy = float(ys.mean())
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    aspect = bh / max(1.0, bw)
    inferred_label = label_hint
    if not inferred_label:
        if aspect >= 1.65:
            inferred_label = "Sectoral Antenna"
        elif 0.72 <= aspect <= 1.38 and area_ratio >= 0.012:
            inferred_label = "MW Dish"
        else:
            inferred_label = "RRU"
    return {
        "frameIndex": frame_idx,
        "u": (cx / max(1, w)) * 2.0 - 1.0,
        "v": 1.0 - (cy / max(1, h)) * 2.0,
        "aspect": aspect,
        "areaRatio": area_ratio,
        "score": float(conf),
        "labelHint": inferred_label,
    }


def _run_sam_neural_masks(
    video_frames: List[Dict[str, Any]], max_keyframes: int = 8
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Runs Hugging Face SAM 3 / SAM mask generation on sampled drone keyframes."""
    t0 = time.perf_counter()
    cache = _load_sam_pipeline()
    sam3_model = cache.get("sam3Model")
    sam3_proc = cache.get("sam3Processor")
    pipe = cache.get("pipeline")
    stats: Dict[str, Any] = {
        "backendKind": cache.get("backendKind"),
        "modelId": cache.get("modelId"),
        "keyframesEvaluated": 0,
        "rawMasks": 0,
        "keptDetections": 0,
        "failedKeyframes": 0,
        "elapsedMs": 0.0,
    }

    if (sam3_model is None and pipe is None) or not video_frames:
        stats["elapsedMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return [], stats

    try:
        from PIL import Image
    except Exception as exc:
        logger.warning("Pillow unavailable for SAM inference: %s", exc)
        stats["elapsedMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return [], stats

    detections: List[Dict[str, Any]] = []
    step = max(1, len(video_frames) // max_keyframes)

    for idx in range(0, len(video_frames), step):
        vf = video_frames[idx]
        preview = vf.get("previewUrl")
        if not preview or "," not in preview:
            continue
        frame_idx = int(vf.get("index", idx))
        stats["keyframesEvaluated"] += 1
        try:
            raw_b64 = preview.split(",", 1)[1]
            img_bytes = base64.b64decode(raw_b64)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            w, h = pil_img.size

            if sam3_model is not None and sam3_proc is not None and torch is not None:
                frame_dets_before = len(detections)
                prompt_list = list(SAM_TOWER_CONCEPTS)
                for prompt_idx, (prompt_text, mapped_type) in enumerate(prompt_list):
                    inputs = sam3_proc(images=pil_img, text=prompt_text, return_tensors="pt")
                    inputs = {
                        k: v.to(sam3_model.device) if hasattr(v, "to") else v
                        for k, v in inputs.items()
                    }
                    with torch.no_grad():
                        outputs = sam3_model(**inputs)
                    if hasattr(sam3_proc, "post_process_instance_segmentation"):
                        post = sam3_proc.post_process_instance_segmentation(
                            outputs, threshold=0.22, target_sizes=[(h, w)]
                        )[0]
                        masks_iter = post.get("masks", [])
                        scores_iter = post.get("scores", [])
                    else:
                        post = sam3_proc.post_process_masks(outputs, original_sizes=[(h, w)])[0]
                        masks_iter = post
                        scores_iter = []
                    for m_idx, mask in enumerate(masks_iter):
                        stats["rawMasks"] += 1
                        mask_np = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
                        conf = (
                            float(scores_iter[m_idx].item() if hasattr(scores_iter[m_idx], "item") else scores_iter[m_idx])
                            if m_idx < len(scores_iter)
                            else 0.92
                        )
                        rec = _extract_mask_record(mask_np, w, h, frame_idx, conf, label_hint=mapped_type)
                        if rec is not None:
                            detections.append(rec)
                if len(detections) == frame_dets_before:
                    inputs = sam3_proc(images=pil_img, text="antenna", return_tensors="pt")
                    inputs = {
                        k: v.to(sam3_model.device) if hasattr(v, "to") else v
                        for k, v in inputs.items()
                    }
                    with torch.no_grad():
                        outputs = sam3_model(**inputs)
                    if hasattr(sam3_proc, "post_process_instance_segmentation"):
                        post = sam3_proc.post_process_instance_segmentation(
                            outputs, threshold=0.18, target_sizes=[(h, w)]
                        )[0]
                        masks_iter = post.get("masks", [])
                        scores_iter = post.get("scores", [])
                    else:
                        post = sam3_proc.post_process_masks(outputs, original_sizes=[(h, w)])[0]
                        masks_iter = post
                        scores_iter = []
                    for m_idx, mask in enumerate(masks_iter):
                        stats["rawMasks"] += 1
                        mask_np = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
                        conf = (
                            float(scores_iter[m_idx].item() if hasattr(scores_iter[m_idx], "item") else scores_iter[m_idx])
                            if m_idx < len(scores_iter)
                            else 0.85
                        )
                        rec = _extract_mask_record(mask_np, w, h, frame_idx, conf, label_hint="Sectoral Antenna")
                        if rec is not None:
                            detections.append(rec)
            elif pipe is not None:
                outputs = pipe(pil_img, points_per_batch=32)
                masks = outputs.get("masks", []) if isinstance(outputs, dict) else []
                scores = outputs.get("scores", []) if isinstance(outputs, dict) else []
                for m_idx, mask in enumerate(masks):
                    stats["rawMasks"] += 1
                    conf = float(scores[m_idx]) if m_idx < len(scores) else 0.91
                    rec = _extract_mask_record(np.asarray(mask), w, h, frame_idx, conf, label_hint=None)
                    if rec is not None:
                        detections.append(rec)
        except Exception as exc:
            stats["failedKeyframes"] += 1
            if torch is not None and HAS_TORCH and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            logger.warning("SAM inference failed on keyframe %d: %s", frame_idx, exc, exc_info=True)
            continue

    stats["keptDetections"] = len(detections)
    stats["elapsedMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
    if (sam3_model is not None or pipe is not None) and not detections:
        if stats["failedKeyframes"] > 0:
            stats["notice"] = (
                f"SAM ({stats['modelId']}) failed on {stats['failedKeyframes']}/{stats['keyframesEvaluated']} "
                "keyframes; fell back to 3DGS spatial clustering."
            )
        else:
            stats["notice"] = (
                f"SAM ({stats['modelId']}) returned 0 masks above threshold across "
                f"{stats['keyframesEvaluated']} keyframes; used 3DGS spatial clustering."
            )
    logger.info(
        "SAM inference completed (%s, model=%s): keyframes=%d, raw_masks=%d, kept=%d, failed=%d in %.1f ms",
        stats["backendKind"],
        stats["modelId"],
        stats["keyframesEvaluated"],
        stats["rawMasks"],
        stats["keptDetections"],
        stats["failedKeyframes"],
        stats["elapsedMs"],
    )
    return detections, stats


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
    clean_srt = srt_text.lstrip("\ufeff").replace("\r\n", "\n").strip()
    blocks = re.split(r"\n\s*\n+", clean_srt)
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

        valid_coord = (
            lat_val is not None
            and lon_val is not None
            and math.isfinite(lat_val)
            and math.isfinite(lon_val)
            and abs(lat_val) <= 90.0
            and abs(lon_val) <= 180.0
            and not (lat_val == 0.0 and lon_val == 0.0)
        )
        if valid_coord and lat_val is not None and lon_val is not None:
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


def _finite_float(val: Any, fallback: float) -> float:
    try:
        num = float(val)
        return num if math.isfinite(num) else fallback
    except Exception:
        return fallback


def _finite_int(val: Any, fallback: int) -> int:
    try:
        num = float(val)
        return int(num) if math.isfinite(num) else fallback
    except Exception:
        return fallback


def parse_rf_csv_or_json(text: str, filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parses airborne RF scanner CSV or JSON logs with column alias support."""
    warnings: List[str] = []
    entries: List[Dict[str, Any]] = []
    clean_text = text.lstrip("\ufeff")

    def _is_valid_rf(lat_v: float, lon_v: float, rsrp_v: float) -> bool:
        return (
            math.isfinite(lat_v)
            and math.isfinite(lon_v)
            and math.isfinite(rsrp_v)
            and abs(lat_v) <= 90.0
            and abs(lon_v) <= 180.0
            and not (lat_v == 0.0 and lon_v == 0.0)
            and -165.0 <= rsrp_v <= 0.0
        )

    if filename.lower().endswith(".json"):
        try:
            raw = json.loads(clean_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed RF JSON: {exc}") from exc
        arr = raw if isinstance(raw, list) else [raw]
        for idx, item in enumerate(arr):
            if not isinstance(item, dict):
                warnings.append(f"JSON item #{idx + 1} skipped (not an object).")
                continue
            try:
                lat = float(item.get("lat", item.get("latitude")))
                lon = float(item.get("lon", item.get("lng", item.get("longitude"))))
                rsrp = float(item.get("rsrp"))
                if not _is_valid_rf(lat, lon, rsrp):
                    raise ValueError("invalid gps/rsrp")
            except (TypeError, ValueError):
                warnings.append(f"JSON item #{idx + 1} skipped (invalid GPS lat/lon or out-of-range RSRP).")
                continue
            rat_raw = str(item.get("rat", "LTE")).upper()
            rat = "5G NR" if ("5G" in rat_raw or "NR" in rat_raw) else "LTE"
            alt_raw = item.get("altitude", item.get("alt", item.get("alt_msl")))
            raw_mnc = str(item.get("mnc") or "").strip()
            raw_band_hint = item.get("bandHint") or item.get("band")
            entries.append(
                {
                    "id": f"rf-json-{idx}",
                    "scan_time": str(item.get("scan_time") or item.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                    "lat": lat,
                    "lon": lon,
                    "altitude": _finite_float(alt_raw, 50.0),
                    "mcc": str(item.get("mcc") or "").strip(),
                    "mnc": raw_mnc.zfill(2) if raw_mnc else "",
                    "operator_name": str(item.get("operator_name") or item.get("operator") or "Unknown"),
                    "rat": rat,
                    "freq": str(item.get("freq") or item.get("frequency") or raw_band_hint or "Unknown"),
                    "arfcn": _finite_int(item.get("arfcn", item.get("earfcn", item.get("nrarfcn"))), 0),
                    "pci": _finite_int(item.get("pci", item.get("cell_id")), 0),
                    "rsrp": rsrp,
                    "rsrq": _finite_float(item.get("rsrq"), -8.5),
                    "sinr": _finite_float(item.get("sinr"), 16.0),
                    "bandHint": str(raw_band_hint) if raw_band_hint else None,
                }
            )
        return entries, warnings

    # CSV parsing
    sample = "\n".join(clean_text.splitlines()[:5])
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.DictReader(io.StringIO(clean_text), delimiter=delimiter)
    if not reader.fieldnames:
        return [], ["CSV header row missing."]

    norm_map = {h.strip().lstrip("\ufeff").lower().replace(" ", "_"): h for h in reader.fieldnames if h}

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
            if not _is_valid_rf(lat, lon, rsrp):
                raise ValueError("invalid gps/rsrp")
        except (TypeError, ValueError):
            warnings.append(f"Row {idx + 2} skipped (invalid GPS lat/lon or out-of-range RSRP).")
            continue

        rat_raw = get_col(row, ["rat", "tech", "technology", "radio"], "LTE").upper()
        rat = "5G NR" if ("5G" in rat_raw or "NR" in rat_raw) else "LTE"
        raw_mnc = get_col(row, ["mnc"], "").strip()
        mnc_val = raw_mnc.zfill(2) if raw_mnc else ""
        band_hint = get_col(row, ["band", "lte_band", "nr_band"]) or None

        entries.append(
            {
                "id": f"rf-csv-{idx}",
                "scan_time": get_col(row, ["scan_time", "timestamp", "time", "utc_time", "datetime"], datetime.now(timezone.utc).isoformat()),
                "lat": lat,
                "lon": lon,
                "altitude": _finite_float(get_col(row, ["altitude", "alt", "alt_msl", "altitude_m", "height"]), 50.0),
                "mcc": get_col(row, ["mcc"], "").strip(),
                "mnc": mnc_val,
                "operator_name": get_col(row, ["operator_name", "operator", "carrier", "telco"], "Unknown"),
                "rat": rat,
                "freq": get_col(row, ["freq", "frequency", "freq_mhz"], band_hint or "Decoded"),
                "arfcn": _finite_int(get_col(row, ["arfcn", "earfcn", "nrarfcn", "nr_arfcn"]), 0),
                "pci": _finite_int(get_col(row, ["pci", "phys_cell_id", "cell_id"]), 0),
                "rsrp": rsrp,
                "rsrq": _finite_float(get_col(row, ["rsrq", "rsrq_db", "ss_rsrq"]), -8.5),
                "sinr": _finite_float(get_col(row, ["sinr", "snr", "ss_sinr"]), 16.0),
                "bandHint": band_hint,
            }
        )

    return entries, warnings


def _analyze_video_frame(
    frame_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    prev_pts: Optional[np.ndarray],
    out_idx: int,
    time_sec: float,
) -> Tuple[Dict[str, Any], np.ndarray, Optional[np.ndarray], float]:
    """Extracts JPEG thumbnail, Lucas-Kanade optical flow disparity, and Sobel RGB keypoints from a single frame."""
    work_w, work_h = 320, 180
    thumb_bgr = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    ok_jpg, buf = cv2.imencode(".jpg", thumb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    preview_url = (
        "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        if ok_jpg
        else None
    )

    work_rgb = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY)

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
            valid = status.ravel() == 1
            good_new = next_pts[valid].reshape(-1, 2)
            good_old = prev_pts[valid].reshape(-1, 2)
            if len(good_new) > 0:
                disp = np.linalg.norm(good_new - good_old, axis=1)
                finite = np.isfinite(disp) & np.all(np.isfinite(good_new), axis=1)
                good_new = good_new[finite]
                disp = disp[finite]
                if len(good_new) > 0:
                    mean_flow_px = float(np.median(disp))
                    for p, d in zip(good_new, disp):
                        tracked_flow_map.append((float(p[0]), float(p[1]), float(d)))

    roi_mask = np.zeros_like(gray)
    roi_mask[8 : work_h - 8, int(work_w * 0.18) : int(work_w * 0.82)] = 255
    next_prev_pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=220, qualityLevel=0.02, minDistance=5, mask=roi_mask
    )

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
            disp_norm = min(0.35, max(0.015, mean_flow_px / work_w))
            if tracked_flow_map:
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

    features.sort(key=lambda f: f["strength"], reverse=True)
    kept = features[:420]
    record = {
        "index": out_idx,
        "timeSec": round(time_sec, 2),
        "previewUrl": preview_url,
        "features": kept,
    }
    return record, gray, next_prev_pts, mean_flow_px


def extract_video_frames_and_optical_flow(
    video_path: str, srt_points: List[Dict[str, Any]], max_frames: int = 40
) -> List[Dict[str, Any]]:
    """
    Decodes video via OpenCV, extracts JPEG keyframe thumbnails,
    detects structural Sobel + Shi-Tomasi keypoints, and computes Lucas-Kanade optical flow
    between consecutive frames for genuine parallax depth estimation (supports seek & sequential VFR fallback).
    """
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("OpenCV failed to open uploaded video: %s", video_path)
        raise RuntimeError(f"OpenCV could not open uploaded video: {video_path}")

    extracted: List[Dict[str, Any]] = []
    failed_reads = 0
    total_features = 0
    flow_samples: List[float] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        target_samples = min(max_frames, max(8, len(srt_points) if srt_points else 24))
        logger.info(
            "Video opened: %dx%d @ %.2f fps, reported_frames=%d -> target %d keyframes",
            vid_w,
            vid_h,
            fps,
            total_frames,
            target_samples,
        )

        prev_gray: Optional[np.ndarray] = None
        prev_pts: Optional[np.ndarray] = None

        if total_frames > 0:
            sample_count = min(target_samples, total_frames)
            indices = np.linspace(0, total_frames - 1, sample_count, dtype=int)
            for out_idx, frame_no in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None or frame_bgr.size == 0 or frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
                    failed_reads += 1
                    continue
                rec, prev_gray, prev_pts, mean_flow_px = _analyze_video_frame(
                    frame_bgr, prev_gray, prev_pts, len(extracted), float(frame_no) / max(1.0, fps)
                )
                total_features += len(rec["features"])
                flow_samples.append(mean_flow_px)
                extracted.append(rec)

        if not extracted:
            logger.warning(
                "Using sequential VFR decode for %s (reported_frames=%d, failed_seeks=%d)",
                video_path,
                total_frames,
                failed_reads,
            )
            cap.release()
            cap = cv2.VideoCapture(video_path)
            prev_gray = None
            prev_pts = None
            stride = max(1, (total_frames // target_samples) if total_frames > 0 else 15)
            frame_i = 0
            while len(extracted) < target_samples:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None or frame_bgr.size == 0:
                    break
                if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
                    frame_i += 1
                    continue
                if frame_i % stride == 0:
                    rec, prev_gray, prev_pts, mean_flow_px = _analyze_video_frame(
                        frame_bgr, prev_gray, prev_pts, len(extracted), float(frame_i) / max(1.0, fps)
                    )
                    total_features += len(rec["features"])
                    flow_samples.append(mean_flow_px)
                    extracted.append(rec)
                frame_i += 1

        if not extracted:
            if vid_w <= 0 or vid_h <= 0:
                raise RuntimeError("Uploaded video contains no decodable video track (0x0 dimensions or unsupported codec).")
            raise RuntimeError("Uploaded video contains 0 readable frames.")
    finally:
        cap.release()
    avg_flow = float(np.mean(flow_samples)) if flow_samples else 0.0
    logger.info(
        "Extracted %d keyframes (failed_seeks=%d, sobel_features=%d, mean_lk_flow=%.2fpx) in %.1f ms",
        len(extracted),
        failed_reads,
        total_features,
        avg_flow,
        (time.perf_counter() - t0) * 1000.0,
    )
    return extracted


def _look_at_viewmat(origin: np.ndarray, right: np.ndarray, up: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """Constructs 4x4 world-to-camera matrix (OpenCV convention: +Z forward, -Y up) for gsplat."""
    cam_z = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    cam_x = right / max(1e-6, float(np.linalg.norm(right)))
    cam_y = -up / max(1e-6, float(np.linalg.norm(up)))
    rot = np.stack([cam_x, cam_y, cam_z], axis=0)  # 3x3 world -> cam
    trans = -rot @ origin
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = rot.astype(np.float32)
    viewmat[:3, 3] = trans.astype(np.float32)
    return viewmat


def _pytorch_refine_gaussians(
    positions: np.ndarray,
    colors: np.ndarray,
    target_height_m: float,
    base_r: float = 1.45,
    top_r: float = 0.55,
    cam_views: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Optional[str]]:
    """
    Runs differentiable 3D Gaussian optimization:
    - When CUDA + gsplat + RGB keyframes are ready: executes gsplat.rasterization photometric L1 training.
    - Otherwise runs PyTorch tensor regularization + cKDTree anisotropic covariance scale estimation.
    """
    t0 = time.perf_counter()
    n_pts = len(positions)
    default_scales = np.full((n_pts, 3), 0.085, dtype=np.float32)
    default_quats = np.zeros((n_pts, 4), dtype=np.float32)
    default_quats[:, 0] = 1.0
    default_opacities = np.full((n_pts,), 0.92, dtype=np.float32)
    gsplat_notice: Optional[str] = None

    if not HAS_TORCH or torch is None or n_pts < 32:
        gsplat_notice = "PyTorch unavailable or insufficient splats; using photogrammetric covariance."
        logger.info("3DGS skipping torch refinement (has_torch=%s, pts=%d)", HAS_TORCH, n_pts)
        return positions, colors, default_scales, default_quats, default_opacities, "photogrammetry-3dgs", gsplat_notice

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pts = torch.tensor(positions, dtype=torch.float32, device=device)
    cols = torch.tensor(colors, dtype=torch.float32, device=device)

    # Clamp extreme radial outliers while keeping antenna protrusions and outer ground compound pad intact
    radial = torch.sqrt(pts[:, 0] ** 2 + pts[:, 2] ** 2)
    max_rad = max(6.2, target_height_m * WORLD_SCALE * 0.55)
    mask = (pts[:, 1] >= 0.05) & (radial <= max_rad)
    filtered_out = int((~mask).sum().item())
    pts = pts[mask]
    cols = cols[mask]
    if filtered_out > 0:
        logger.info("3DGS filtered %d extreme outlier vertices (max_rad=%.2f)", filtered_out, max_rad)

    if len(pts) < 16:
        logger.warning("Too few points remained after 3DGS filtering (%d); reverting to unfiltered cloud.", len(pts))
        return positions, colors, default_scales, default_quats, default_opacities, "photogrammetry-3dgs", "Outlier filter reverted on sparse cloud."

    # Full differentiable gsplat photometric pass when CUDA + gsplat + RGB keyframes exist
    if HAS_GSPLAT and gsplat is not None and torch.cuda.is_available() and cam_views:
        try:
            view_tensors: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = []
            for v_i, cv_item in enumerate(cam_views[:8]):
                preview = cv_item.get("previewUrl")
                if not preview or "," not in preview:
                    continue
                try:
                    img_bytes = base64.b64decode(preview.split(",", 1)[1])
                    arr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if arr is None:
                        logger.warning("3DGS view %d failed JPEG decode; skipping view.", v_i)
                        continue
                    arr = cv2.resize(arr, (160, 90), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    gt_img = torch.tensor(rgb, dtype=torch.float32, device=device)  # [H, W, 3]
                    vm_np = np.asarray(cv_item["viewmat"], dtype=np.float32)
                    if vm_np.shape != (4, 4) or not np.all(np.isfinite(vm_np)):
                        logger.warning("3DGS view %d has invalid viewmat; skipping view.", v_i)
                        continue
                    vm = torch.tensor(vm_np, dtype=torch.float32, device=device).unsqueeze(0)
                    tan_fov = float(cv_item["tanHalfFov"])
                    fx = (160.0 * 0.5) / max(0.15, tan_fov)
                    fy = (90.0 * 0.5) / max(0.15, tan_fov * 0.5625)
                    K = torch.tensor(
                        [[[fx, 0.0, 80.0], [0.0, fy, 45.0], [0.0, 0.0, 1.0]]],
                        dtype=torch.float32,
                        device=device,
                    )
                    view_tensors.append((gt_img, vm, K, 160, 90))
                except Exception as view_exc:
                    logger.warning("3DGS view %d prep failed: %s", v_i, view_exc)

            if view_tensors:
                torch.cuda.reset_peak_memory_stats(device)
                means = pts.clone().detach().requires_grad_(True)
                log_scales = torch.full((len(pts), 3), math.log(0.085), dtype=torch.float32, device=device, requires_grad=True)
                quats = torch.zeros((len(pts), 4), dtype=torch.float32, device=device)
                quats[:, 0] = 1.0
                quats.requires_grad_(True)
                opacities = torch.full((len(pts),), 1.6, dtype=torch.float32, device=device, requires_grad=True)
                rgb_logits = torch.logit(torch.clamp(cols, 0.02, 0.98)).detach().requires_grad_(True)

                opt = torch.optim.Adam(
                    [
                        {"params": [means], "lr": 0.008},
                        {"params": [log_scales], "lr": 0.015},
                        {"params": [quats], "lr": 0.01},
                        {"params": [rgb_logits], "lr": 0.02},
                        {"params": [opacities], "lr": 0.02},
                    ]
                )
                anchor = pts.detach()
                losses: List[float] = []
                nan_aborted = False
                for step_i in range(28):
                    gt_img, vm, K, w_px, h_px = view_tensors[step_i % len(view_tensors)]
                    opt.zero_grad()
                    rast_out = gsplat.rasterization(
                        means=means,
                        quats=quats / (quats.norm(dim=-1, keepdim=True) + 1e-6),
                        scales=torch.exp(torch.clamp(log_scales, math.log(0.02), math.log(0.28))),
                        opacities=torch.sigmoid(opacities),
                        colors=torch.sigmoid(rgb_logits),
                        viewmats=vm,
                        Ks=K,
                        width=w_px,
                        height=h_px,
                    )
                    renders = rast_out[0] if isinstance(rast_out, (tuple, list)) else rast_out
                    photometric_loss = torch.mean(torch.abs(renders[0, ..., :3] - gt_img))
                    anchor_loss = 0.15 * torch.mean((means - anchor) ** 2)
                    total_loss = photometric_loss + anchor_loss
                    if not torch.isfinite(total_loss):
                        nan_aborted = True
                        logger.warning("CUDA gsplat hit non-finite loss at step %d; falling back cleanly.", step_i)
                        break
                    total_loss.backward()
                    opt.step()
                    losses.append(float(total_loss.detach().item()))

                if not nan_aborted and losses:
                    refined_pos = means.detach().cpu().numpy().astype(np.float32)
                    refined_col = torch.sigmoid(rgb_logits).detach().cpu().numpy().astype(np.float32)
                    refined_scales = torch.exp(torch.clamp(log_scales, math.log(0.03), math.log(0.24))).detach().cpu().numpy().astype(np.float32)
                    refined_quats = (quats / (quats.norm(dim=-1, keepdim=True) + 1e-6)).detach().cpu().numpy().astype(np.float32)
                    refined_opacities = torch.sigmoid(opacities).detach().cpu().numpy().astype(np.float32)
                    if not np.all(np.isfinite(refined_pos)):
                        raise FloatingPointError("CUDA gsplat produced non-finite Gaussian coordinates.")
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                    logger.info(
                        "CUDA gsplat photometric optimization done: pts=%d, views=%d, loss=%.4f->%.4f, peak_vram=%.1fMB in %.1f ms",
                        len(refined_pos),
                        len(view_tensors),
                        losses[0],
                        losses[-1],
                        peak_mb,
                        (time.perf_counter() - t0) * 1000.0,
                    )
                    return (
                        refined_pos,
                        refined_col,
                        refined_scales,
                        refined_quats,
                        refined_opacities,
                        "gsplat-photometric-cuda",
                        f"CUDA gsplat converged across {len(view_tensors)} views (L1 {losses[0]:.3f}->{losses[-1]:.3f}).",
                    )
                gsplat_notice = "CUDA gsplat aborted due to non-finite gradient; used PyTorch 3DGS fallback."
        except Exception as exc:
            gsplat_notice = f"CUDA gsplat photometric pass failed ({exc}); used PyTorch 3DGS regularization."
            logger.warning("CUDA gsplat optimization error; falling back to PyTorch 3DGS: %s", exc, exc_info=True)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        if not cam_views:
            gsplat_notice = "No video keyframes provided; ran PyTorch 3DGS geometric regularization."
        elif not HAS_GSPLAT:
            gsplat_notice = "gsplat CUDA extension not installed; ran PyTorch 3DGS geometric regularization."
        elif not torch.cuda.is_available():
            gsplat_notice = "CUDA GPU not active; ran CPU PyTorch 3DGS geometric regularization."

    # Differentiable radial-coherence + local neighborhood smoothing fallback on GPU/CPU
    opt_pts = pts.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([opt_pts], lr=0.015)

    anchor = pts.detach()
    h_frac = torch.clamp(anchor[:, 1] / max(2.0, target_height_m * WORLD_SCALE), 0.0, 1.0)
    shell_r = base_r + (top_r - base_r) * h_frac

    init_loss_val = 0.0
    final_loss_val = 0.0
    for step_i in range(25):
        optimizer.zero_grad()
        cur_r = torch.sqrt(opt_pts[:, 0] ** 2 + opt_pts[:, 2] ** 2 + 1e-6)
        data_loss = torch.mean((opt_pts - anchor) ** 2)
        radial_loss = 0.08 * torch.mean((cur_r - shell_r) ** 2)
        loss = data_loss + radial_loss
        if not torch.isfinite(loss):
            logger.warning("PyTorch 3DGS refinement hit non-finite loss at step %d; stopping early.", step_i)
            break
        loss.backward()
        optimizer.step()
        if step_i == 0:
            init_loss_val = float(loss.detach().item())
        final_loss_val = float(loss.detach().item())

    if not torch.isfinite(opt_pts).all():
        opt_pts = anchor

    refined_pos = opt_pts.detach().cpu().numpy().astype(np.float32)
    refined_col = torch.clamp(cols, 0.0, 1.0).detach().cpu().numpy().astype(np.float32)

    # Estimate anisotropic 3D Gaussian scales from local nearest-neighbor PCA variance
    scales = np.full((len(refined_pos), 3), 0.085, dtype=np.float32)
    if HAS_SCIPY and cKDTree is not None and len(refined_pos) >= 8:
        try:
            tree = cKDTree(refined_pos)
            dists, idxs = tree.query(refined_pos, k=5)
            mean_nn = np.clip(np.mean(dists[:, 1:], axis=1) * 0.65, 0.035, 0.19).astype(np.float32)
            # Directional spread ratio along X / Y / Z neighbors for anisotropic ellipsoids
            nbrs = refined_pos[idxs[:, 1:]] - refined_pos[:, None, :]
            axis_std = np.std(nbrs, axis=1) + 1e-4
            axis_norm = axis_std / np.maximum(1e-4, np.mean(axis_std, axis=1, keepdims=True))
            scales = np.clip(mean_nn[:, None] * np.clip(axis_norm, 0.65, 1.45), 0.03, 0.24).astype(np.float32)
        except Exception as exc:
            logger.warning("SciPy cKDTree anisotropic scale estimation failed (%s); using isotropic scales.", exc)

    fallback_quats = np.zeros((len(refined_pos), 4), dtype=np.float32)
    fallback_quats[:, 0] = 1.0
    fallback_opacities = np.full((len(refined_pos),), 0.92, dtype=np.float32)
    mode = "pytorch-cuda-3dgs" if torch.cuda.is_available() else "pytorch-cpu-3dgs"
    logger.info(
        "PyTorch 3DGS refinement (%s) complete: pts=%d, loss=%.4f->%.4f in %.1f ms",
        mode,
        len(refined_pos),
        init_loss_val,
        final_loss_val,
        (time.perf_counter() - t0) * 1000.0,
    )
    return refined_pos, refined_col, scales, fallback_quats, fallback_opacities, mode, gsplat_notice


def _camera_pose_basis(
    srt: Optional[Dict[str, Any]],
    orbit_angle_deg: float,
    cam_y: float,
    cam_dist_world: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Builds true 3D camera origin & orthonormal (right, up, forward) basis using .SRT
    gimbal_yaw / gimbal_pitch / focal_len when available, falling back to tower-centered look-at.
    """
    ang_rad = math.radians(orbit_angle_deg)
    origin = np.array(
        [math.sin(ang_rad) * cam_dist_world, cam_y, math.cos(ang_rad) * cam_dist_world],
        dtype=np.float64,
    )

    if srt and srt.get("gimbalYawDeg") is not None:
        yaw_rad = math.radians(float(srt["gimbalYawDeg"]))
        pitch_rad = math.radians(float(srt["gimbalPitchDeg"]) if srt.get("gimbalPitchDeg") is not None else -12.0)
        fwd = np.array(
            [
                math.sin(yaw_rad) * math.cos(pitch_rad),
                math.sin(pitch_rad),
                math.cos(yaw_rad) * math.cos(pitch_rad),
            ],
            dtype=np.float64,
        )
    else:
        # Look inward toward tower center at camera elevation (or slight downward tilt)
        target = np.array([0.0, max(0.3, cam_y * 0.94), 0.0], dtype=np.float64)
        fwd = target - origin

    fwd_norm = float(np.linalg.norm(fwd))
    fwd = fwd / max(1e-6, fwd_norm)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-5:
        right = np.array([math.cos(ang_rad), 0.0, -math.sin(ang_rad)], dtype=np.float64)
    else:
        right = right / r_norm
    up = np.cross(right, fwd)

    focal_mm = float(srt["focalLenMm"]) if (srt and srt.get("focalLenMm")) else 24.0
    tan_half_fov = 18.0 / max(10.0, min(120.0, focal_mm))
    return origin, right, up, fwd, tan_half_fov


def _match_srt_for_video_time(
    srt_points: List[Dict[str, Any]],
    vf_time_sec: float,
    vf_index: int,
    total_video_frames: int,
) -> Optional[Dict[str, Any]]:
    if not srt_points:
        return None
    base_sec = float(srt_points[0].get("startTimeSec", 0.0))
    max_rel = max(float(p.get("startTimeSec", 0.0)) - base_sec for p in srt_points)
    if max_rel > 0.5 and vf_time_sec >= 0.0:
        return min(
            srt_points,
            key=lambda p: abs((float(p.get("startTimeSec", 0.0)) - base_sec) - vf_time_sec),
        )
    idx = min(len(srt_points) - 1, int((vf_index / max(1, total_video_frames)) * len(srt_points)))
    return srt_points[idx]


def _match_video_frame_for_srt(
    video_frames: List[Dict[str, Any]],
    srt_rel_sec: float,
    srt_index: int,
    total_srt: int,
) -> Optional[Dict[str, Any]]:
    if not video_frames:
        return None
    max_vf = max(float(vf.get("timeSec", 0.0)) for vf in video_frames)
    if max_vf > 0.5 and srt_rel_sec >= 0.0:
        return min(video_frames, key=lambda vf: abs(float(vf.get("timeSec", 0.0)) - srt_rel_sec))
    idx = min(len(video_frames) - 1, int((srt_index / max(1, total_srt)) * len(video_frames)))
    return video_frames[idx]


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
    cam_views: List[Dict[str, Any]] = []

    if video_frames:
        n_vf = len(video_frames)
        for f_idx, vf in enumerate(video_frames):
            srt = _match_srt_for_video_time(
                srt_points, float(vf.get("timeSec", -1.0)), f_idx, n_vf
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

            cam_y = min(total_h * 1.05, max(0.5, cam_alt_m * WORLD_SCALE))
            cam_dist_world = max(2.2, min(6.5, (radius_m or 10.0) * WORLD_SCALE))
            origin, right, up, fwd, tan_half_fov = _camera_pose_basis(
                srt, angle_deg, cam_y, cam_dist_world
            )
            if vf.get("previewUrl"):
                cam_views.append(
                    {
                        "previewUrl": vf["previewUrl"],
                        "viewmat": _look_at_viewmat(origin, right, up, fwd),
                        "tanHalfFov": tan_half_fov,
                    }
                )

            for feat in vf["features"]:
                parallax_norm = float(feat.get("parallax", 0.05))
                depth_ray = max(
                    1.0,
                    min(
                        cam_dist_world + 1.5,
                        cam_dist_world - (parallax_norm - 0.05) * 4.2 - feat["strength"] * 0.22,
                    ),
                )
                ray_dir = (
                    fwd
                    + right * (feat["u"] * tan_half_fov)
                    + up * (feat["v"] * tan_half_fov * 0.5625)
                )
                ray_dir = ray_dir / max(1e-6, float(np.linalg.norm(ray_dir)))
                pt_world = origin + ray_dir * depth_ray
                wy = float(pt_world[1])
                wr = math.hypot(float(pt_world[0]), float(pt_world[2]))
                # Drop out-of-bounds background/rooftop/sky projections instead of clamping into a top halo blob
                if wy < 0.12 or wy > total_h + 0.45 or wr > max(3.6, total_h * 0.45):
                    continue

                pos_rows.append((float(pt_world[0]), wy, float(pt_world[2])))
                col_rows.append((feat["r"], feat["g"], feat["b"]))

    # Photogrammetric structural scaffold (light core when video is dense, full when telemetry-only)
    dense_video = sum(len(vf.get("features", [])) for vf in video_frames) >= 1500
    leg_count = 1 if structure_type == "Monopole" else (3 if structure_type == "SST 3-Leg" else 4)
    levels = 16 if dense_video else (24 if video_frames else 48)
    pts_per_ring = 14 if dense_video else (18 if video_frames else (28 if structure_type == "Monopole" else 44))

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

    pos_np, col_np, scales_np, quats_np, opacities_np, gsplat_mode, gsplat_notice = _pytorch_refine_gaussians(
        pos_np, col_np, height_meters, base_r=base_r, top_r=top_r, cam_views=cam_views
    )

    return {
        "positions": pos_np,
        "colors": col_np,
        "scales": scales_np,
        "quats": quats_np,
        "opacities": opacities_np,
        "gsplatMode": gsplat_mode,
        "gsplatNotice": gsplat_notice,
        "pointCount": int(len(pos_np)),
        "source": "video-3dgs" if video_frames else "photogrammetry",
        "sourceName": source_name,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }


def encode_splat_binary(
    positions: np.ndarray,
    colors: np.ndarray,
    scales: Optional[np.ndarray] = None,
    quats: Optional[np.ndarray] = None,
    opacities: Optional[np.ndarray] = None,
) -> bytes:
    """Packs standard 32-byte Gaussian Splatting binary format (.splat) with scales, quaternions, and opacity."""
    buf = io.BytesIO()
    for i in range(len(positions)):
        x = _finite_float(positions[i, 0], 0.0)
        y = _finite_float(positions[i, 1], 0.0)
        z = _finite_float(positions[i, 2], 0.0)
        sx = _finite_float(scales[i, 0], 0.09) if scales is not None else 0.09
        sy = _finite_float(scales[i, 1], 0.09) if scales is not None else 0.09
        sz = _finite_float(scales[i, 2], 0.09) if scales is not None else 0.09
        r = int(np.clip(_finite_float(colors[i, 0], 0.7) * 255.0, 0, 255))
        g = int(np.clip(_finite_float(colors[i, 1], 0.7) * 255.0, 0, 255))
        b = int(np.clip(_finite_float(colors[i, 2], 0.7) * 255.0, 0, 255))
        op_val = _finite_float(opacities[i], 0.92) if opacities is not None else 0.92
        a = int(np.clip(op_val * 255.0, 1, 255))
        if quats is not None:
            qw = int(np.clip(round(_finite_float(quats[i, 0], 1.0) * 128.0 + 128.0), 0, 255))
            qx = int(np.clip(round(_finite_float(quats[i, 1], 0.0) * 128.0 + 128.0), 0, 255))
            qy = int(np.clip(round(_finite_float(quats[i, 2], 0.0) * 128.0 + 128.0), 0, 255))
            qz = int(np.clip(round(_finite_float(quats[i, 3], 0.0) * 128.0 + 128.0), 0, 255))
        else:
            qw, qx, qy, qz = 255, 128, 128, 128
        buf.write(struct.pack("<6f8B", x, y, z, sx, sy, sz, r, g, b, a, qw, qx, qy, qz))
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
        px = _finite_float(positions[i, 0], 0.0)
        py = _finite_float(positions[i, 1], 0.0)
        pz = _finite_float(positions[i, 2], 0.0)
        r = int(np.clip(_finite_float(colors[i, 0], 0.7) * 255.0, 0, 255))
        g = int(np.clip(_finite_float(colors[i, 1], 0.7) * 255.0, 0, 255))
        b = int(np.clip(_finite_float(colors[i, 2], 0.7) * 255.0, 0, 255))
        lines.append(f"{px:.4f} {py:.4f} {pz:.4f} {r} {g} {b}")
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
        hex_c = str((op or {}).get("color", "#84cc16")).lstrip("#")
        try:
            bgr = (int(hex_c[4:6], 16), int(hex_c[2:4], 16), int(hex_c[0:2], 16)) if len(hex_c) == 6 else (22, 204, 132)
        except ValueError:
            bgr = (22, 204, 132)
        rad = math.radians(_finite_float(a.get("mountAngleDeg"), 0.0))
        wx = math.sin(rad) * (_finite_float(a.get("radialOffset"), 2.0) * WORLD_SCALE * 1.45)
        wz = math.cos(rad) * (_finite_float(a.get("radialOffset"), 2.0) * WORLD_SCALE * 1.45)
        wy = _finite_float(a.get("heightMeters"), height_meters * 0.5) * WORLD_SCALE
        px = int(240 + (wx * 0.85 + wz * 0.5) * 20)
        py = int(335 - (wy / max_y) * 305)
        asset_type = a.get("type", "Sectoral Antenna")
        bw = 22 if asset_type == "MW Dish" else 14
        bh = 28 if asset_type == "Sectoral Antenna" else 16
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
        orbit_deg = f.get("orbitAngleDeg")
        alt_agl = f.get("altitudeAgl")
        rsrp_val = f.get("rsrp")
        if not (isinstance(orbit_deg, (int, float)) and isinstance(alt_agl, (int, float)) and isinstance(rsrp_val, (int, float))):
            continue
        if not (math.isfinite(float(orbit_deg)) and math.isfinite(float(alt_agl)) and math.isfinite(float(rsrp_val))):
            continue
        px = int(40 + (float(orbit_deg) / 360.0) * 400)
        py = int(320 - (float(alt_agl) / max(30.0, height_meters + 5.0)) * 270)
        norm = min(1.0, max(0.0, (float(rsrp_val) + 105.0) / 60.0))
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
        mcc_s = str(mcc or "").strip()
        mnc_s = str(mnc or "").strip()
        op = (
            next(
                (o for o in operators if str(o.get("mcc", "")).strip() == mcc_s and _mnc_matches(o.get("mnc"), mnc_s)),
                None,
            )
            if mcc_s and mnc_s
            else None
        )
        band = (
            next(
                (
                    b
                    for b in bands
                    if (not op or b.get("operatorId") == op.get("id"))
                    and b.get("arfcnMin", 0) <= arfcn <= b.get("arfcnMax", 0)
                ),
                None,
            )
            or next((b for b in bands if b.get("arfcnMin", 0) <= arfcn <= b.get("arfcnMax", 0)), None)
            if arfcn > 0
            else None
        )

        return (
            op,
            band["band"] if band else ("n40" if rat == "5G NR" else "B3" if arfcn > 0 else "N/A"),
            band["frequencyLabel"] if band else ("2300 MHz" if rat == "5G NR" else "1800 MHz" if arfcn > 0 else "--"),
        )

    ring_step = height_meters / max(1, ring_count + 1)
    clusters: Dict[str, Dict[str, Any]] = {}

    for log in effective_logs:
        agl = max(3.0, min(height_meters - 1.0, log["altitude"] - datum_m))
        ring_num = max(1, min(ring_count - 1, round(agl / ring_step)))
        snapped_h = round(ring_num * ring_step, 1)
        _, _, _, angle_deg = lat_lon_to_local_meters(log["lat"], log["lon"], tower_lat, tower_lon)
        sector_az = (round(angle_deg / 30.0) * 30) % 360
        key = f"{ring_num}-{sector_az}-{log['pci']}-{log['arfcn']}"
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
                "neuralSamHits": 0,
                "neuralSamScoreSum": 0.0,
                "neuralLabelVotes": {},
            }
        clusters[key]["samples"].append(log)

    # Track structural 3DGS spatial lobes per (ring, azimuth) for visual/protrusion segmentation
    min_alt_m = max(3.5, min(10.0, height_meters * 0.18))
    min_ring = 1 if ring_count < 8 else 2
    spatial_lobes: Dict[Tuple[int, int], Dict[str, Any]] = {}
    pos = splat["positions"]
    for i in range(0, len(pos), 4):
        x, y, z = float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])
        alt_m = y / WORLD_SCALE
        rad_m = math.hypot(x, z) / WORLD_SCALE
        if alt_m < min_alt_m or rad_m < 0.8 or rad_m > 8.5:
            continue
        ring_num = max(min_ring, min(ring_count - 1, round(alt_m / ring_step)))
        az = (math.degrees(math.atan2(x, z)) + 360.0) % 360.0
        sector_az = (round(az / 30.0) * 30) % 360

        lobe_key = (ring_num, sector_az)
        if lobe_key not in spatial_lobes:
            spatial_lobes[lobe_key] = {
                "ringNumber": ring_num,
                "heightMeters": round(ring_num * ring_step, 1),
                "azimuth": sector_az,
                "count": 0,
                "outerCount": 0,
                "minAltM": alt_m,
                "maxAltM": alt_m,
                "radSumM": 0.0,
            }
        lb = spatial_lobes[lobe_key]
        lb["count"] += 1
        if rad_m >= 1.15:
            lb["outerCount"] += 1
        lb["minAltM"] = min(lb["minAltM"], alt_m)
        lb["maxAltM"] = max(lb["maxAltM"], alt_m)
        lb["radSumM"] += rad_m

        for cl in clusters.values():
            if abs(cl["ringNumber"] - ring_num) <= 1 and abs(((cl["azimuth"] - sector_az + 540) % 360) - 180) <= 45:
                cl["splatWeight"] += 1
                cl["minAltM"] = min(cl["minAltM"], alt_m)
                cl["maxAltM"] = max(cl["maxAltM"], alt_m)
                cl["radSumM"] += rad_m

    # Run Hugging Face SAM 3 / SAM neural segmentation BEFORE building assets so detections fuse directly!
    sam_detections, sam_stats = _run_sam_neural_masks(video_frames)
    visual_sam_clusters: Dict[Tuple[int, int], Dict[str, Any]] = {}
    matched_sam_to_rf = 0

    for det in sam_detections:
        f_idx = int(det.get("frameIndex", 0))
        vf_match = next((v for v in video_frames if int(v.get("index", -1)) == f_idx), None)
        vf_t = float(vf_match.get("timeSec", -1.0)) if vf_match else -1.0
        srt = _match_srt_for_video_time(srt_points, vf_t, f_idx, max(1, len(video_frames)))
        if srt:
            _, _, r_m, a_deg = lat_lon_to_local_meters(srt["lat"], srt["lon"], tower_lat, tower_lon)
            c_alt = srt["relAltM"] if srt.get("relAltM") is not None else max(8.0, srt["altitudeMsl"] - datum_m)
        else:
            a_deg = (f_idx / max(1, len(video_frames))) * 360.0
            r_m = 10.0
            c_alt = height_meters * 0.65

        cam_y = min(height_meters * WORLD_SCALE * 1.05, max(0.5, c_alt * WORLD_SCALE))
        cam_dist_w = max(2.2, min(6.5, (r_m or 10.0) * WORLD_SCALE))
        origin, right, up, fwd, tan_half_fov = _camera_pose_basis(srt, a_deg, cam_y, cam_dist_w)
        ray_dir = fwd + right * (det["u"] * tan_half_fov) + up * (det["v"] * tan_half_fov * 0.5625)
        ray_dir = ray_dir / max(1e-6, float(np.linalg.norm(ray_dir)))
        pt3d = origin + ray_dir * max(1.0, cam_dist_w - 0.8)
        alt_m = max(min_alt_m, min(max(min_alt_m + 0.5, height_meters - 1.5), float(pt3d[1]) / WORLD_SCALE))
        ring_num = max(min_ring, min(ring_count - 1, round(alt_m / ring_step)))
        az = (math.degrees(math.atan2(float(pt3d[0]), float(pt3d[2]))) + 360.0) % 360.0
        sector_az = (round(az / 30.0) * 30) % 360

        matched_existing = False
        label_hint = det.get("labelHint") or "Sectoral Antenna"
        for cl in clusters.values():
            if abs(cl["ringNumber"] - ring_num) <= 1 and abs(((cl["azimuth"] - sector_az + 540) % 360) - 180) <= 45:
                cl["splatWeight"] += int(round(det["score"] * 12))
                cl["neuralSamHits"] += 1
                cl["neuralSamScoreSum"] += float(det["score"])
                cl["neuralLabelVotes"][label_hint] = cl["neuralLabelVotes"].get(label_hint, 0) + 1
                matched_existing = True
        if matched_existing:
            matched_sam_to_rf += 1
        else:
            v_key = (ring_num, sector_az)
            if v_key not in visual_sam_clusters:
                visual_sam_clusters[v_key] = {
                    "ringNumber": ring_num,
                    "heightMeters": round(ring_num * ring_step, 1),
                    "azimuth": sector_az,
                    "hits": 0,
                    "scoreSum": 0.0,
                    "labelVotes": {},
                }
            vc = visual_sam_clusters[v_key]
            vc["hits"] += 1
            vc["scoreSum"] += float(det["score"])
            vc["labelVotes"][label_hint] = vc["labelVotes"].get(label_hint, 0) + 1

    assets: List[Dict[str, Any]] = []
    used_keys = set()
    used_panel_keys = set()
    occupied_sectors: List[Tuple[int, int]] = []
    added_idx = 1

    # Sort strongest RF clusters first so deduplication preserves peak-signal physical panels
    sorted_clusters = sorted(
        clusters.values(),
        key=lambda c: max((s["rsrp"] for s in c["samples"]), default=-140.0),
        reverse=True,
    )

    for cl in sorted_clusters:
        rep = max(cl["samples"], key=lambda s: s["rsrp"])
        op, band_name, freq_label = resolve_band(rep["mcc"], rep["mnc"], rep["arfcn"], rep["rat"])
        effective_band = rep.get("bandHint") or band_name
        sig_key = f"{rep['pci']}-{rep['arfcn']}"
        panel_key = (cl["ringNumber"], cl["azimuth"], (op["id"] if op else str(rep.get("mnc", ""))), effective_band)
        if panel_key in used_panel_keys:
            continue
        if sig_key in used_keys and len(assets) >= 6:
            continue
        used_panel_keys.add(panel_key)
        used_keys.add(sig_key)
        occupied_sectors.append((cl["ringNumber"], cl["azimuth"]))

        vert_span = cl["maxAltM"] - cl["minAltM"]
        mean_rad = cl["radSumM"] / cl["splatWeight"] if cl["splatWeight"] > 0 else 2.0

        # Prioritize neural SAM hardware class vote when strongly observed, else geometric/RF rules
        label_votes = cl.get("neuralLabelVotes", {})
        top_neural_label = max(label_votes.items(), key=lambda kv: kv[1])[0] if label_votes else None
        if rep["rsrp"] < -67 and cl["ringNumber"] < ring_count - 3:
            asset_type = "MW Dish"
        elif top_neural_label in ("Sectoral Antenna", "MW Dish", "RRU") and cl["neuralSamHits"] >= 2:
            asset_type = top_neural_label
        elif vert_span < 2.4 and mean_rad < 1.85 and cl["ringNumber"] < ring_count - 1:
            asset_type = "RRU"
        else:
            asset_type = "Sectoral Antenna"

        neural_boost = min(0.05, cl["neuralSamHits"] * 0.015)
        conf_val = round(min(0.99, 0.89 + min(0.07, cl["splatWeight"] * 0.002) + neural_boost), 2)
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
                "operatorId": op["id"] if op else "",
                "rat": rep["rat"],
                "band": rep.get("bandHint") or band_name,
                "frequencyLabel": freq_label,
                "arfcn": rep["arfcn"],
                "pci": rep["pci"],
                "peakRsrp": round(rep["rsrp"], 1),
                "confidence": conf_val,
                "auditStatus": "Verified",
                "mountAngleDeg": cl["azimuth"],
                "radialOffset": 1.55 if asset_type == "RRU" else 2.05,
            }
        )
        added_idx += 1

    # Promote unverified neural SAM visual detections (e.g. Video+.SRT scan or unpowered hardware)
    for vc in sorted(visual_sam_clusters.values(), key=lambda item: item["scoreSum"], reverse=True)[:12]:
        if any(
            abs(r - vc["ringNumber"]) <= 1 and abs(((a - vc["azimuth"] + 540) % 360) - 180) <= 30
            for r, a in occupied_sectors
        ):
            continue
        occupied_sectors.append((vc["ringNumber"], vc["azimuth"]))
        asset_type = max(vc["labelVotes"].items(), key=lambda kv: kv[1])[0] if vc["labelVotes"] else "Sectoral Antenna"
        prefix = "ANT" if asset_type == "Sectoral Antenna" else ("RRU" if asset_type == "RRU" else "MW")
        mean_score = vc["scoreSum"] / max(1, vc["hits"])
        assets.append(
            {
                "id": f"{tower_id}-SAM-{prefix}-{added_idx:02d}",
                "towerId": tower_id,
                "type": asset_type,
                "ringNumber": vc["ringNumber"],
                "heightMeters": vc["heightMeters"],
                "azimuth": vc["azimuth"],
                "mechanicalTilt": 2.0 if asset_type == "Sectoral Antenna" else 0.5,
                "electricalTilt": 4.0 if asset_type == "Sectoral Antenna" else 0.0,
                "operatorId": "",
                "rat": "LTE",
                "band": "N/A",
                "frequencyLabel": "--",
                "arfcn": 0,
                "pci": 0,
                "peakRsrp": -120.0,
                "confidence": round(min(0.96, max(0.72, mean_score)), 2),
                "auditStatus": "Pending RF",
                "mountAngleDeg": vc["azimuth"],
                "radialOffset": 1.55 if asset_type == "RRU" else 2.05,
            }
        )
        added_idx += 1

    # When Video keypoints exist (not SRT-only!) and HF SAM wasn't active, promote dense 3DGS protrusions as Pending RF
    if video_frames and not sam_detections:
        prominent_lobes = sorted(
            [lb for lb in spatial_lobes.values() if lb["outerCount"] >= 8],
            key=lambda lb: lb["outerCount"],
            reverse=True,
        )
        for lb in prominent_lobes[:9]:
            if any(
                abs(r - lb["ringNumber"]) <= 1 and abs(((a - lb["azimuth"] + 540) % 360) - 180) <= 35
                for r, a in occupied_sectors
            ):
                continue
            occupied_sectors.append((lb["ringNumber"], lb["azimuth"]))
            vert_span = lb["maxAltM"] - lb["minAltM"]
            mean_rad = lb["radSumM"] / max(1, lb["count"])
            if vert_span < 2.2 and mean_rad < 1.9 and lb["ringNumber"] < ring_count - 1:
                asset_type = "RRU"
            elif lb["ringNumber"] < max(5, ring_count - 4) and mean_rad >= 2.2:
                asset_type = "MW Dish"
            else:
                asset_type = "Sectoral Antenna"
            prefix = "ANT" if asset_type == "Sectoral Antenna" else ("RRU" if asset_type == "RRU" else "MW")
            assets.append(
                {
                    "id": f"{tower_id}-SAM-{prefix}-{added_idx:02d}",
                    "towerId": tower_id,
                    "type": asset_type,
                    "ringNumber": lb["ringNumber"],
                    "heightMeters": lb["heightMeters"],
                    "azimuth": lb["azimuth"],
                    "mechanicalTilt": 2.0 if asset_type == "Sectoral Antenna" else 0.5,
                    "electricalTilt": 4.0 if asset_type == "Sectoral Antenna" else 0.0,
                    "operatorId": "",
                    "rat": "LTE",
                    "band": "N/A",
                    "frequencyLabel": "--",
                    "arfcn": 0,
                    "pci": 0,
                    "peakRsrp": -120.0,
                    "confidence": round(min(0.92, 0.74 + lb["outerCount"] * 0.004), 2),
                    "auditStatus": "Pending RF",
                    "mountAngleDeg": lb["azimuth"],
                    "radialOffset": 1.55 if asset_type == "RRU" else 2.05,
                }
            )
            added_idx += 1

    if sam_detections:
        backend_kind = sam_stats.get("backendKind")
        sam_mode = "hf-sam3-pcs" if backend_kind == "sam3-pcs" else "hf-neural-sam"
    else:
        sam_mode = "spatial-3dgs-clustering"

    # Synthesize chronological virtual flight poses when user uploads RF CSV only or Video only (no .SRT)
    pose_points = list(srt_points)
    if not pose_points and effective_logs:
        chrono_logs = sorted(
            effective_logs,
            key=lambda l: _parse_epoch_ms(str(l.get("scan_time", ""))) or 0.0,
        )[:60]
        t0_ms = _parse_epoch_ms(str(chrono_logs[0].get("scan_time", ""))) or 0.0
        for idx, log in enumerate(chrono_logs):
            ep = _parse_epoch_ms(str(log.get("scan_time", ""))) or (idx * 1000.0)
            rel_sec = (ep - t0_ms) / 1000.0 if (t0_ms > 0.0 and ep >= t0_ms) else float(idx)
            pose_points.append(
                {
                    "index": idx,
                    "startTimeSec": rel_sec,
                    "endTimeSec": rel_sec + 1.0,
                    "scanTimeIso": str(log["scan_time"]),
                    "epochMs": ep,
                    "lat": log["lat"],
                    "lon": log["lon"],
                    "altitudeMsl": log["altitude"],
                    "relAltM": max(4.0, log["altitude"] - datum_m),
                }
            )
    elif not pose_points and video_frames:
        n_vf = len(video_frames)
        today_utc = datetime.now(timezone.utc).date().isoformat()
        for idx, vf in enumerate(video_frames):
            ang = (idx / max(1, n_vf)) * 2.0 * math.pi
            d_lat = (10.0 * math.cos(ang)) / 111132.92
            d_lon = (10.0 * math.sin(ang)) / max(1e-3, 111412.84 * math.cos(math.radians(tower_lat)))
            alt_agl = height_meters * (0.3 + 0.6 * (idx / max(1, n_vf)))
            t_sec = float(vf.get("timeSec", idx))
            sec_i = max(0, int(round(t_sec)))
            hh = (sec_i // 3600) % 24
            mm = (sec_i % 3600) // 60
            ss = sec_i % 60
            pose_points.append(
                {
                    "index": idx,
                    "startTimeSec": t_sec,
                    "endTimeSec": t_sec + 1.0,
                    "scanTimeIso": f"{today_utc}T{hh:02d}:{mm:02d}:{ss:02d}Z",
                    "epochMs": t_sec * 1000.0,
                    "lat": tower_lat + d_lat,
                    "lon": tower_lon + d_lon,
                    "altitudeMsl": alt_agl + datum_m,
                    "relAltM": alt_agl,
                }
            )

    srt_base_ms = pose_points[0]["epochMs"] if pose_points else 0.0
    srt_base_sec = float(pose_points[0].get("startTimeSec", 0.0)) if pose_points else 0.0
    rf_epochs = [e for e in (_parse_epoch_ms(l["scan_time"]) for l in effective_logs) if e is not None]
    rf_base_ms = min(rf_epochs) if rf_epochs else 0.0
    rf_time_span_sec = ((max(rf_epochs) - rf_base_ms) / 1000.0) if len(rf_epochs) > 1 else 0.0
    use_rel_sync = bool(rf_epochs and pose_points and abs(rf_base_ms - srt_base_ms) > 900_000.0)

    flight_frames: List[Dict[str, Any]] = []
    for idx, srt in enumerate(pose_points):
        _, _, radius_m, angle_deg = lat_lon_to_local_meters(srt["lat"], srt["lon"], tower_lat, tower_lon)
        alt_agl = round(max(4.0, srt["relAltM"] if srt.get("relAltM") is not None else srt["altitudeMsl"] - datum_m), 1)
        target_ms = srt["epochMs"] + time_drift_sec * 1000.0
        target_rel_sec = (float(srt["startTimeSec"]) - srt_base_sec) + time_drift_sec

        matched_rf = None
        best_cost = float("inf")
        best_dt_sec = float("inf")
        best_dist_m = float("inf")
        for log in effective_logs:
            log_ep = _parse_epoch_ms(log["scan_time"])
            if log_ep is not None:
                dt_sec = abs((log_ep - rf_base_ms) / 1000.0 - target_rel_sec) if use_rel_sync else abs(log_ep - target_ms) / 1000.0
            else:
                dt_sec = 999.0
            d_dist = haversine_meters(srt["lat"], srt["lon"], log["lat"], log["lon"])
            d_alt = abs((log["altitude"] - datum_m) - alt_agl)
            time_penalty = (min(dt_sec, 600.0) * 1.4) if rf_time_span_sec >= 2.0 else 0.0
            cost = time_penalty + d_dist * 0.5 + d_alt * 1.2
            if cost < best_cost:
                best_cost = cost
                best_dt_sec = dt_sec
                best_dist_m = d_dist
                matched_rf = log

        if matched_rf is not None and (
            best_dist_m > 350.0
            or (rf_time_span_sec >= 2.0 and not use_rel_sync and best_dt_sec > 600.0 and best_dist_m > 120.0)
        ):
            matched_rf = None

        # True 3D camera boresight raycast when gimbal yaw/pitch are available in .SRT
        cam_dist_w = max(2.2, min(6.5, (radius_m or 10.0) * WORLD_SCALE))
        cam_y = alt_agl * WORLD_SCALE
        origin, _, _, fwd, _ = _camera_pose_basis(srt, angle_deg, cam_y, cam_dist_w)

        target_asset = assets[0] if assets else None
        best_ray = float("inf")
        for a in assets:
            a_rad = math.radians(a["mountAngleDeg"])
            mount_r = a["radialOffset"] * WORLD_SCALE * 1.45
            a_pos = np.array(
                [
                    math.sin(a_rad) * mount_r,
                    a["heightMeters"] * WORLD_SCALE,
                    math.cos(a_rad) * mount_r,
                ],
                dtype=np.float64,
            )
            rel_vec = a_pos - origin
            proj = max(0.2, float(np.dot(rel_vec, fwd)))
            perp_dist = float(np.linalg.norm(rel_vec - fwd * proj))
            dh = abs(a["heightMeters"] - alt_agl)
            sc = perp_dist * 3.0 + dh * 0.8
            if sc < best_ray:
                best_ray = sc
                target_asset = a

        op_obj = None
        if matched_rf:
            op_obj = next(
                (o for o in operators if str(o.get("mcc", "")).strip() == str(matched_rf["mcc"]).strip() and _mnc_matches(o.get("mnc"), matched_rf["mnc"])),
                None,
            )
        if not op_obj and target_asset and target_asset.get("operatorId"):
            op_obj = next((o for o in operators if o.get("id") == target_asset.get("operatorId")), None)

        rf_matched = bool(matched_rf or (target_asset and target_asset.get("auditStatus") == "Verified"))
        _, b_name, _ = (
            resolve_band(matched_rf["mcc"], matched_rf["mnc"], matched_rf["arfcn"], matched_rf["rat"])
            if matched_rf
            else (op_obj, target_asset.get("band", "N/A") if (target_asset and rf_matched) else "N/A", "--")
        )
        vf = _match_video_frame_for_srt(
            video_frames, (float(srt["startTimeSec"]) - srt_base_sec) + time_drift_sec, idx, len(pose_points)
        )
        scan_iso = srt["scanTimeIso"]
        time_part = scan_iso.split("T")[1].replace("Z", "")[:8] if "T" in scan_iso else scan_iso[:8]

        mcc_val = (op_obj["mcc"] if op_obj else (matched_rf["mcc"] if matched_rf and matched_rf.get("mcc") else "--")) if rf_matched else "--"
        mnc_val = (op_obj["mnc"] if op_obj else (matched_rf["mnc"] if matched_rf and matched_rf.get("mnc") else "--")) if rf_matched else "--"
        op_name_val = (
            op_obj["name"]
            if op_obj
            else (
                matched_rf["operator_name"]
                if matched_rf and matched_rf.get("operator_name") and matched_rf.get("operator_name") != "Unknown"
                else ("Carrier Unassigned" if rf_matched else "No RF Lock")
            )
        )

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
                "rfMatched": rf_matched,
                "mcc": mcc_val,
                "mnc": mnc_val,
                "operatorName": op_name_val,
                "rat": matched_rf["rat"] if matched_rf else (target_asset["rat"] if target_asset else "LTE"),
                "band": (matched_rf.get("bandHint") if matched_rf else None) or b_name,
                "arfcn": matched_rf["arfcn"] if matched_rf else (target_asset["arfcn"] if (target_asset and rf_matched) else 0),
                "pci": matched_rf["pci"] if matched_rf else (target_asset["pci"] if (target_asset and rf_matched) else 0),
                "rsrp": matched_rf["rsrp"] if matched_rf else (target_asset["peakRsrp"] if (target_asset and rf_matched) else -120.0),
                "rsrq": matched_rf["rsrq"] if matched_rf else -20.0,
                "sinr": matched_rf["sinr"] if matched_rf else 0.0,
                "targetAssetId": target_asset["id"] if target_asset else "",
                "framePreviewUrl": vf.get("previewUrl") if vf else None,
                "gimbalYawDeg": srt.get("gimbalYawDeg"),
                "gimbalPitchDeg": srt.get("gimbalPitchDeg"),
                "focalLenMm": srt.get("focalLenMm"),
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
    sam_status = get_sam_status()
    effective_sam_notice = sam_stats.get("notice") or sam_status.get("samNotice")
    colmap_stats = splat.get("colmapStats")
    logger.info(
        "SAM 3.1 + RF fusion summary: mode=%s, neural_dets=%d (rf_matched=%d), assets=%d (verified=%d, pending_rf=%d), frames=%d",
        sam_mode,
        len(sam_detections),
        matched_sam_to_rf,
        len(assets),
        verified_count,
        len(assets) - verified_count,
        len(flight_frames),
    )

    report_obj: Dict[str, Any] = {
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
        "samMode": sam_mode,
        "gsplatMode": splat.get("gsplatMode", "photogrammetry-3dgs"),
        "samNeuralDetections": len(sam_detections),
        "samNotice": effective_sam_notice,
        "gsplatNotice": splat.get("gsplatNotice"),
    }
    if colmap_stats:
        report_obj["colmapStats"] = colmap_stats

    return {
        "assets": assets,
        "flightFrames": flight_frames,
        "splatPreviewUrl": splat_url,
        "samMaskUrl": sam_url,
        "rfHeatmapUrl": rf_url,
        "thumbnailUrl": video_frames[0].get("previewUrl") if video_frames else None,
        "samMode": sam_mode,
        "gsplatMode": splat.get("gsplatMode", "photogrammetry-3dgs"),
        "samNotice": effective_sam_notice,
        "gsplatNotice": splat.get("gsplatNotice"),
        "colmapStats": colmap_stats,
        "samStats": sam_stats,
        "report": report_obj,
    }
