"""
Aero Tower True 3D Gaussian Splatting Engine:
HD Sharp Keyframe Selection -> COLMAP Structure-from-Motion (SfM) ->
RTK/Umeyama Gravity & Tower-Axis Alignment -> gsplat CUDA Photometric Training (L1 + SSIM) ->
Cylinder-Masked Clean Tower .splat & Full .ply Export.

Designed for Google Colab GPUs (T4 / L4 / A100) with graceful fallback when
COLMAP or gsplat is unavailable.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from logging_utils import get_logger
except ImportError:  # pragma: no cover
    from colab_backend.logging_utils import get_logger

logger = get_logger("colmap_gsplat")

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except Exception:
    cKDTree = None  # type: ignore
    HAS_SCIPY = False

try:
    import gsplat  # type: ignore
    HAS_GSPLAT = True
except Exception:
    gsplat = None  # type: ignore
    HAS_GSPLAT = False

try:
    from gsplat.strategy import DefaultStrategy  # type: ignore
    HAS_GSPLAT_STRATEGY = True
except Exception:
    DefaultStrategy = None  # type: ignore
    HAS_GSPLAT_STRATEGY = False


def get_colmap_status() -> Dict[str, Any]:
    path = shutil.which("colmap")
    if not path:
        return {"installed": False, "path": None, "version": None}
    version = None
    try:
        env = os.environ.copy()
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        res = subprocess.run(
            [path, "help"],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )
        first_line = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
        if first_line:
            version = first_line[0][:80]
    except Exception:
        version = "installed"
    return {"installed": True, "path": path, "version": version or "installed"}


def get_gsplat_status() -> Dict[str, Any]:
    return {
        "installed": bool(HAS_GSPLAT),
        "version": getattr(gsplat, "__version__", None) if HAS_GSPLAT else None,
        "hasStrategy": bool(HAS_GSPLAT_STRATEGY),
    }


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(os.environ.get(name, str(default)).strip())))
    except Exception:
        return default


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    try:
        val = float(os.environ.get(name, str(default)).strip())
        return max(lo, min(hi, val)) if math.isfinite(val) else default
    except Exception:
        return default


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Converts COLMAP quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in qvec]
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 1e-8:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * z * w, 2.0 * x * z + 2.0 * y * w],
            [2.0 * x * y + 2.0 * z * w, 1.0 - 2.0 * x * x - 2.0 * z * z, 2.0 * y * z - 2.0 * x * w],
            [2.0 * x * z - 2.0 * y * w, 2.0 * y * z + 2.0 * x * w, 1.0 - 2.0 * x * x - 2.0 * y * y],
        ],
        dtype=np.float64,
    )


def _rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Converts 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


# COLMAP binary camera model IDs: (name, num_params)
_COLMAP_CAMERA_MODELS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
}


def parse_colmap_cameras_bin(path: str) -> Dict[int, Dict[str, Any]]:
    cameras: Dict[int, Dict[str, Any]] = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = _COLMAP_CAMERA_MODELS.get(model_id, ("UNKNOWN", 0))
            if num_params == 0:
                raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            cameras[cam_id] = {
                "id": cam_id,
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "params": list(params),
            }
    return cameras


def _read_c_string(f) -> str:
    chars = bytearray()
    while True:
        ch = f.read(1)
        if not ch or ch == b"\x00":
            break
        chars.extend(ch)
    return chars.decode("utf-8", errors="replace")


def parse_colmap_images_bin(path: str) -> Dict[int, Dict[str, Any]]:
    images: Dict[int, Dict[str, Any]] = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            header = struct.unpack("<idddddddi", f.read(64))
            img_id = int(header[0])
            qvec = np.array(header[1:5], dtype=np.float64)
            tvec = np.array(header[5:8], dtype=np.float64)
            cam_id = int(header[8])
            name = _read_c_string(f)
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            # Each point2D entry is (double x, double y, int64 point3D_id) = 24 bytes
            f.seek(num_pts2d * 24, os.SEEK_CUR)
            images[img_id] = {
                "id": img_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": cam_id,
                "name": name,
            }
    return images


def parse_colmap_points3d_bin(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz_list: List[Tuple[float, float, float]] = []
    rgb_list: List[Tuple[float, float, float]] = []
    err_list: List[float] = []
    with open(path, "rb") as f:
        num_pts = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_pts):
            data = struct.unpack("<QdddBBBd", f.read(43))
            _pt_id, x, y, z, r, g, b, err = data
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.seek(track_len * 8, os.SEEK_CUR)
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                xyz_list.append((x, y, z))
                rgb_list.append((r / 255.0, g / 255.0, b / 255.0))
                err_list.append(float(err))
    if not xyz_list:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float64),
        )
    return (
        np.asarray(xyz_list, dtype=np.float64),
        np.asarray(rgb_list, dtype=np.float32),
        np.asarray(err_list, dtype=np.float64),
    )


def camera_intrinsics_matrix(cam: Dict[str, Any]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Returns (3x3 K matrix, OpenCV distortion vector or None)."""
    model = cam["model"]
    p = cam["params"]
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = p[0], p[1], p[2]
        return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64), None
    if model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64), None
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p[0], p[1], p[2], p[3]
        return (
            np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64),
            np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64),
        )
    if model == "RADIAL":
        f, cx, cy, k1, k2 = p[0], p[1], p[2], p[3], p[4]
        return (
            np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64),
            np.array([k1, k2, 0.0, 0.0], dtype=np.float64),
        )
    if model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p[:8]
        return (
            np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64),
            np.array([k1, k2, p1, p2], dtype=np.float64),
        )
    w, h = float(cam["width"]), float(cam["height"])
    f = p[0] if p else max(w, h) * 0.8
    return np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64), None


def extract_colmap_keyframes(
    video_path: str,
    out_dir: str,
    *,
    max_frames: int = 96,
    target_width: int = 1280,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """
    Extracts sharp, evenly-distributed HD keyframes across the drone video for COLMAP SfM.
    Within each temporal bin, evaluates up to 3 candidate frames and retains the sharpest
    (highest Laplacian variance) to suppress motion blur.
    """
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video for COLMAP: {video_path}")

    frames: List[Dict[str, Any]] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        def _resize_keep_aspect(img: np.ndarray) -> np.ndarray:
            h, w = img.shape[:2]
            if w <= target_width:
                return img
            new_h = max(64, int(round(h * (target_width / float(w)))))
            # Keep dimensions even for clean pyramid/shader scaling
            new_w = target_width - (target_width % 2)
            new_h = new_h - (new_h % 2)
            return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        def _sharpness(img: np.ndarray) -> float:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if gray.shape[1] > 640:
                small = cv2.resize(gray, (640, max(64, int(gray.shape[0] * 640 / gray.shape[1]))))
            else:
                small = gray
            return float(cv2.Laplacian(small, cv2.CV_64F).var())

        if total_frames >= max_frames:
            bin_edges = np.linspace(0, total_frames - 1, max_frames + 1)
            for b_idx in range(max_frames):
                if is_cancelled and is_cancelled():
                    raise RuntimeError("Job cancelled during keyframe extraction.")
                lo = int(bin_edges[b_idx])
                hi = max(lo, int(bin_edges[b_idx + 1]) - 1)
                if hi - lo >= 4:
                    candidates = [lo, (lo + hi) // 2, hi]
                elif hi - lo >= 2:
                    candidates = [lo, hi]
                else:
                    candidates = [lo]

                best_img = None
                best_score = -1.0
                best_fno = lo
                for fno in candidates:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fno))
                    ok, bgr = cap.read()
                    if not ok or bgr is None or bgr.size == 0:
                        continue
                    sc = _sharpness(bgr)
                    if sc > best_score:
                        best_score = sc
                        best_img = bgr
                        best_fno = int(fno)

                if best_img is None:
                    continue
                resized = _resize_keep_aspect(best_img)
                fname = f"frame_{len(frames):05d}.jpg"
                fpath = os.path.join(out_dir, fname)
                cv2.imwrite(fpath, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                frames.append(
                    {
                        "name": fname,
                        "path": fpath,
                        "width": int(resized.shape[1]),
                        "height": int(resized.shape[0]),
                        "frameIndex": best_fno,
                        "timeSec": float(best_fno) / max(1.0, fps),
                        "sharpness": round(best_score, 2),
                    }
                )
        else:
            stride = max(1, (total_frames // max_frames) if total_frames > 0 else 10)
            fno = 0
            while len(frames) < max_frames:
                if is_cancelled and is_cancelled():
                    raise RuntimeError("Job cancelled during keyframe extraction.")
                ok, bgr = cap.read()
                if not ok or bgr is None or bgr.size == 0:
                    break
                if fno % stride == 0:
                    resized = _resize_keep_aspect(bgr)
                    sc = _sharpness(resized)
                    fname = f"frame_{len(frames):05d}.jpg"
                    fpath = os.path.join(out_dir, fname)
                    cv2.imwrite(fpath, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    frames.append(
                        {
                            "name": fname,
                            "path": fpath,
                            "width": int(resized.shape[1]),
                            "height": int(resized.shape[0]),
                            "frameIndex": fno,
                            "timeSec": float(fno) / max(1.0, fps),
                            "sharpness": round(sc, 2),
                        }
                    )
                fno += 1
    finally:
        cap.release()

    logger.info(
        "COLMAP keyframe extraction: %d sharp HD frames from %dx%d @ %.2ffps in %.1f ms",
        len(frames),
        vid_w,
        vid_h,
        fps,
        (time.perf_counter() - t0) * 1000.0,
    )
    return frames


def _run_colmap_cmd(
    args: List[str],
    *,
    timeout_sec: int = 300,
    label: str = "colmap",
    use_xvfb: bool = False,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.setdefault("OMP_NUM_THREADS", str(max(2, os.cpu_count() or 2)))
    exec_args = list(args)
    if use_xvfb and not env.get("DISPLAY") and shutil.which("xvfb-run"):
        exec_args = [shutil.which("xvfb-run") or "xvfb-run", "-a", *exec_args]
    t0 = time.perf_counter()
    logger.info("Running COLMAP %s: %s", label, " ".join(args[:8]))
    res = subprocess.run(
        exec_args,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env=env,
    )
    elapsed_s = time.perf_counter() - t0
    if res.returncode != 0:
        tail = ((res.stderr or "") + "\n" + (res.stdout or ""))[-900:]
        logger.warning("COLMAP %s failed (exit %d, %.1fs): %s", label, res.returncode, elapsed_s, tail)
    else:
        logger.info("COLMAP %s finished in %.1fs", label, elapsed_s)
    return res


def _select_best_sparse_model(sparse_dir: str) -> Optional[str]:
    if not os.path.isdir(sparse_dir):
        return None
    best_path = None
    best_score = -1
    for entry in sorted(os.listdir(sparse_dir)):
        sub = os.path.join(sparse_dir, entry)
        imgs_bin = os.path.join(sub, "images.bin")
        cams_bin = os.path.join(sub, "cameras.bin")
        pts_bin = os.path.join(sub, "points3D.bin")
        if not (os.path.isfile(imgs_bin) and os.path.isfile(cams_bin) and os.path.isfile(pts_bin)):
            continue
        try:
            with open(imgs_bin, "rb") as f:
                n_imgs = struct.unpack("<Q", f.read(8))[0]
            with open(pts_bin, "rb") as f:
                n_pts = struct.unpack("<Q", f.read(8))[0]
            score = int(n_imgs) * 1000 + int(n_pts)
            if score > best_score:
                best_score = score
                best_path = sub
        except Exception:
            continue
    return best_path


def run_colmap_sfm(
    image_dir: str,
    work_dir: str,
    *,
    num_images: int,
    max_image_size: int = 1600,
    is_cancelled: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Runs headless COLMAP SfM (feature_extractor -> matcher -> mapper) and parses binary output."""
    colmap_bin = shutil.which("colmap")
    if not colmap_bin:
        raise RuntimeError("COLMAP binary not found in PATH.")

    db_path = os.path.join(work_dir, "database.db")
    sparse_dir = os.path.join(work_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    has_cuda = bool(HAS_TORCH and torch is not None and torch.cuda.is_available())
    max_features = _env_int("COLMAP_MAX_FEATURES", 3072, 1024, 16384)
    seq_overlap = _env_int("COLMAP_OVERLAP", 6, 3, 20)
    quad_overlap = 1 if os.environ.get("COLMAP_QUADRATIC_OVERLAP", "0").strip() == "1" else 0

    if progress_cb:
        progress_cb(
            1,
            24,
            f"COLMAP: extracting SIFT ({max_features} feats, {max_image_size}px) across {num_images} frames...",
        )

    # Probe GPU SIFT only briefly (headless OpenGL/CUDA builds vary); fall back cleanly to fast CPU SIFT
    prefer_gpu = has_cuda and os.environ.get("COLMAP_USE_GPU", "1").strip() != "0"
    used_gpu_sift = False

    def _extract(use_gpu: bool) -> subprocess.CompletedProcess:
        cmd = [
            colmap_bin,
            "feature_extractor",
            "--database_path",
            db_path,
            "--image_path",
            image_dir,
            "--ImageReader.camera_model",
            "SIMPLE_RADIAL",
            "--ImageReader.single_camera",
            "1",
            "--SiftExtraction.use_gpu",
            "1" if use_gpu else "0",
            "--SiftExtraction.max_image_size",
            str(max_image_size),
            "--SiftExtraction.max_num_features",
            str(max_features),
        ]
        return _run_colmap_cmd(
            cmd,
            timeout_sec=75 if use_gpu else 300,
            label=f"feature_extractor(gpu={use_gpu})",
            use_xvfb=use_gpu,
        )

    fe_res: Optional[subprocess.CompletedProcess] = None
    if prefer_gpu:
        try:
            fe_res = _extract(True)
            if fe_res.returncode == 0:
                used_gpu_sift = True
        except subprocess.TimeoutExpired:
            logger.warning("COLMAP GPU feature_extractor timed out; falling back to CPU SIFT.")
            fe_res = None

    if fe_res is None or fe_res.returncode != 0:
        if os.path.exists(db_path):
            os.remove(db_path)
        if prefer_gpu:
            logger.info("Retrying COLMAP feature_extractor on CPU (headless fallback)...")
        fe_res = _extract(False)
    if fe_res.returncode != 0:
        raise RuntimeError(f"COLMAP feature_extractor failed (exit {fe_res.returncode}).")

    if is_cancelled and is_cancelled():
        raise RuntimeError("Job cancelled during COLMAP feature extraction.")

    # Use sequential_matcher for smooth orbit videos (>24 frames) — ~5x fewer pairs than exhaustive!
    use_exhaustive = num_images <= 24
    if progress_cb:
        mode_lbl = "exhaustive" if use_exhaustive else f"sequential (overlap={seq_overlap})"
        progress_cb(2, 34, f"COLMAP: running {mode_lbl} matching (gpu={used_gpu_sift})...")

    def _match(exhaustive: bool, use_gpu: bool) -> subprocess.CompletedProcess:
        if exhaustive:
            cmd = [
                colmap_bin,
                "exhaustive_matcher",
                "--database_path",
                db_path,
                "--SiftMatching.use_gpu",
                "1" if use_gpu else "0",
                "--SiftMatching.max_num_matches",
                "4096",
                "--SiftMatching.guided_matching",
                "0",
            ]
        else:
            cmd = [
                colmap_bin,
                "sequential_matcher",
                "--database_path",
                db_path,
                "--SiftMatching.use_gpu",
                "1" if use_gpu else "0",
                "--SiftMatching.max_num_matches",
                "4096",
                "--SiftMatching.guided_matching",
                "0",
                "--SequentialMatching.overlap",
                str(seq_overlap),
                "--SequentialMatching.quadratic_overlap",
                str(quad_overlap),
            ]
        return _run_colmap_cmd(
            cmd,
            timeout_sec=120 if use_gpu else 360,
            label=f"matcher(exh={exhaustive},gpu={use_gpu})",
            use_xvfb=use_gpu,
        )

    mt_res: Optional[subprocess.CompletedProcess] = None
    try:
        mt_res = _match(use_exhaustive, used_gpu_sift)
    except subprocess.TimeoutExpired:
        if used_gpu_sift:
            logger.warning("COLMAP GPU matcher timed out; falling back to CPU matcher.")
            mt_res = None
        else:
            raise
    if mt_res is None or (mt_res.returncode != 0 and used_gpu_sift):
        logger.info("Retrying COLMAP matcher on CPU...")
        used_gpu_sift = False
        mt_res = _match(use_exhaustive, False)
    if mt_res.returncode != 0:
        raise RuntimeError(f"COLMAP matching failed (exit {mt_res.returncode}).")

    # Lightweight 360-degree orbit loop closure: match first 4 frames against last 4 frames (only 16 pairs!)
    if not use_exhaustive and num_images >= 16:
        try:
            img_names = sorted(
                fn for fn in os.listdir(image_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if len(img_names) >= 16:
                pair_list_path = os.path.join(work_dir, "loop_closure_pairs.txt")
                head = img_names[:4]
                tail = img_names[-4:]
                with open(pair_list_path, "w", encoding="utf-8") as pf:
                    for h_name in head:
                        for t_name in tail:
                            pf.write(f"{h_name} {t_name}\n")
                _run_colmap_cmd(
                    [
                        colmap_bin,
                        "matches_importer",
                        "--database_path",
                        db_path,
                        "--match_list_path",
                        pair_list_path,
                        "--match_type",
                        "pairs",
                        "--SiftMatching.use_gpu",
                        "1" if used_gpu_sift else "0",
                        "--SiftMatching.max_num_matches",
                        "4096",
                    ],
                    timeout_sec=90,
                    label="loop_closure_pairs",
                    use_xvfb=used_gpu_sift,
                )
        except Exception as lc_exc:
            logger.info("Optional loop-closure pair match skipped (%s).", lc_exc)

    if is_cancelled and is_cancelled():
        raise RuntimeError("Job cancelled during COLMAP matching.")

    if progress_cb:
        progress_cb(2, 44, "COLMAP: running sparse Bundle Adjustment & 3D triangulation...")

    map_res = _run_colmap_cmd(
        [
            colmap_bin,
            "mapper",
            "--database_path",
            db_path,
            "--image_path",
            image_dir,
            "--output_path",
            sparse_dir,
            "--Mapper.ba_refine_focal_length",
            "1",
            "--Mapper.ba_refine_principal_point",
            "0",
            "--Mapper.ba_refine_extra_params",
            "1",
            "--Mapper.ba_local_max_num_iterations",
            "15",
            "--Mapper.ba_global_max_num_iterations",
            "25",
            "--Mapper.ba_global_images_ratio",
            "1.2",
            "--Mapper.min_num_matches",
            "15",
            "--Mapper.multiple_models",
            "1",
        ],
        timeout_sec=420,
        label="mapper",
    )
    if map_res.returncode != 0:
        raise RuntimeError(f"COLMAP mapper failed (exit {map_res.returncode}).")

    best_model_dir = _select_best_sparse_model(sparse_dir)
    if not best_model_dir:
        raise RuntimeError("COLMAP mapper produced no valid sparse 3D model.")

    cameras = parse_colmap_cameras_bin(os.path.join(best_model_dir, "cameras.bin"))
    images = parse_colmap_images_bin(os.path.join(best_model_dir, "images.bin"))
    pts_xyz, pts_rgb, pts_err = parse_colmap_points3d_bin(os.path.join(best_model_dir, "points3D.bin"))

    # Filter extreme reprojection error outliers from sparse triangulation
    if len(pts_xyz) > 50 and len(pts_err) == len(pts_xyz):
        keep = pts_err <= max(2.5, float(np.percentile(pts_err, 95)))
        if int(keep.sum()) >= 50:
            pts_xyz = pts_xyz[keep]
            pts_rgb = pts_rgb[keep]

    logger.info(
        "COLMAP SfM complete: registered=%d/%d cameras, sparse_pts=%d (model=%s, sift_gpu=%s)",
        len(images),
        num_images,
        len(pts_xyz),
        os.path.basename(best_model_dir),
        used_gpu_sift,
    )
    if len(images) < 6 or len(pts_xyz) < 80:
        raise RuntimeError(
            f"COLMAP reconstruction too sparse (registered {len(images)}/{num_images} frames, {len(pts_xyz)} points)."
        )
    return {
        "cameras": cameras,
        "images": images,
        "points_xyz": pts_xyz,
        "points_rgb": pts_rgb,
        "model_dir": best_model_dir,
    }


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Computes similarity transform (scale, R, t) minimizing ||scale * R @ src_i + t - dst_i||^2.
    src, dst: (N, 3) arrays with N >= 3.
    """
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    xs = src - mu_src
    xd = dst - mu_dst
    var_src = float(np.mean(np.sum(xs * xs, axis=1)))
    if var_src < 1e-10:
        raise ValueError("Degenerate source point variance for Umeyama alignment.")
    cov = (xd.T @ xs) / float(len(src))
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float(np.sum(S * d) / var_src)
    if not math.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Degenerate similarity scale in Umeyama alignment.")
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t


def _triangulate_2d_axis(origins: np.ndarray, fwds: np.ndarray) -> np.ndarray:
    """
    Finds the 2D horizontal point (x, z) minimizing sum of squared distances to camera optical rays.
    """
    A = np.zeros((2, 2), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    for o, f in zip(origins, fwds):
        d = np.array([f[0], f[2]], dtype=np.float64)
        n = float(np.linalg.norm(d))
        if n < 1e-4:
            continue
        d /= n
        P = np.eye(2) - np.outer(d, d)
        A += P
        b += P @ np.array([o[0], o[2]], dtype=np.float64)
    if abs(float(np.linalg.det(A))) < 1e-6:
        return np.array([float(np.median(origins[:, 0])), float(np.median(origins[:, 2]))], dtype=np.float64)
    sol = np.linalg.solve(A, b)
    # Sanity bound: axis should stay close to camera orbit centroid
    centroid = np.median(origins[:, [0, 2]], axis=0)
    max_dist = float(np.median(np.linalg.norm(origins[:, [0, 2]] - centroid, axis=1))) * 1.5 + 1e-3
    if float(np.linalg.norm(sol - centroid)) > max_dist:
        return centroid
    return sol


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / max(1e-8, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-8, float(np.linalg.norm(v_to)))
    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-7:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree rotation around an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        u = np.cross(a, ortho)
        u /= max(1e-8, float(np.linalg.norm(u)))
        return 2.0 * np.outer(u, u) - np.eye(3, dtype=np.float64)
    K = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - dot) / max(1e-8, float(np.dot(cross, cross))))


def transform_point_and_viewmat(
    scale: float,
    R_align: np.ndarray,
    t_align: np.ndarray,
    pts_xyz: np.ndarray,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Applies p_new = scale * R_align @ p_old + t_align to points and returns exact equivalent
    world-to-camera (R_new, t_new) such that R_new @ p_new + t_new = scale * (R_wc @ p_old + t_wc).
    """
    pts_new = scale * (pts_xyz @ R_align.T) + t_align
    R_new = R_wc @ R_align.T
    t_new = scale * t_wc - R_new @ t_align
    return pts_new, R_new, t_new


def align_colmap_to_tower_frame(
    sfm: Dict[str, Any],
    keyframes: List[Dict[str, Any]],
    srt_points: List[Dict[str, Any]],
    *,
    tower_lat: float,
    tower_lon: float,
    height_meters: float,
    datum_m: float,
    world_scale: float = 0.25,
) -> Dict[str, Any]:
    """
    Transforms arbitrary COLMAP SfM coordinates into Aero Tower's metric Three.js world frame:
    +Y upright, tower axis centered at (0, 0), ground at y = 0, height scaled to world units.
    Uses Umeyama RTK GPS alignment when >= 6 SRT-matched cameras exist, else orbit-plane PCA.
    """
    images = sfm["images"]
    pts_xyz = sfm["points_xyz"]
    pts_rgb = sfm["points_rgb"]

    kf_by_name = {kf["name"]: kf for kf in keyframes}
    ordered_imgs = sorted(images.values(), key=lambda im: im["name"])

    cam_centers = []
    cam_fwds = []
    cam_Rs = []
    cam_ts = []
    srt_targets = []
    srt_matched_indices = []

    m_per_deg_lat = 111132.92
    m_per_deg_lon = 111412.84 * math.cos(math.radians(tower_lat))
    srt_base_sec = float(srt_points[0].get("startTimeSec", 0.0)) if srt_points else 0.0

    for idx, im in enumerate(ordered_imgs):
        R_wc = _qvec_to_rotmat(im["qvec"])
        t_wc = im["tvec"]
        C = -(R_wc.T @ t_wc)
        fwd = R_wc.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        cam_centers.append(C)
        cam_fwds.append(fwd)
        cam_Rs.append(R_wc)
        cam_ts.append(t_wc)

        kf = kf_by_name.get(im["name"])
        if srt_points and kf is not None:
            t_rel = float(kf.get("timeSec", -1.0))
            srt = min(
                srt_points,
                key=lambda p: abs((float(p.get("startTimeSec", 0.0)) - srt_base_sec) - t_rel),
            )
            dx = (srt["lon"] - tower_lon) * m_per_deg_lon
            dz = (srt["lat"] - tower_lat) * m_per_deg_lat
            dy = float(srt["relAltM"]) if srt.get("relAltM") is not None else max(4.0, float(srt["altitudeMsl"]) - datum_m)
            srt_targets.append((dx * world_scale, dy * world_scale, dz * world_scale))
            srt_matched_indices.append(idx)

    C_arr = np.asarray(cam_centers, dtype=np.float64)
    F_arr = np.asarray(cam_fwds, dtype=np.float64)
    align_mode = "orbit-pca"
    scale = 1.0
    R_align = np.eye(3, dtype=np.float64)
    t_align = np.zeros(3, dtype=np.float64)

    # 1. Try RTK/GPS Umeyama rigid+scale similarity transform
    used_umeyama = False
    if len(srt_matched_indices) >= 6:
        src_pts = C_arr[srt_matched_indices]
        dst_pts = np.asarray(srt_targets, dtype=np.float64)
        dst_spread = float(np.std(dst_pts, axis=0).max())
        if dst_spread > 0.35:
            try:
                u_scale, u_R, u_t = _umeyama_similarity(src_pts, dst_pts)
                pred = u_scale * (src_pts @ u_R.T) + u_t
                rmse = float(np.sqrt(np.mean(np.sum((pred - dst_pts) ** 2, axis=1))))
                # Sanity check: accept Umeyama when RMSE is reasonable relative to orbit radius
                if math.isfinite(rmse) and rmse <= max(1.5, dst_spread * 0.65):
                    scale, R_align, t_align = u_scale, u_R, u_t
                    align_mode = "umeyama-rtk"
                    used_umeyama = True
                    logger.info(
                        "COLMAP Umeyama RTK alignment accepted: scale=%.4f, rmse=%.3f wu (n=%d)",
                        scale,
                        rmse,
                        len(src_pts),
                    )
                else:
                    logger.info(
                        "COLMAP Umeyama RTK RMSE too high (%.3f vs spread %.3f); falling back to orbit-PCA.",
                        rmse,
                        dst_spread,
                    )
            except Exception as exc:
                logger.info("COLMAP Umeyama RTK alignment skipped (%s); falling back to orbit-PCA.", exc)

    # 2. Orbit-plane PCA fallback (guarantees +Y upright even without .SRT!)
    if not used_umeyama:
        centered_C = C_arr - C_arr.mean(axis=0)
        _, _, vt = np.linalg.svd(centered_C, full_matrices=False)
        up_vec = vt[-1].astype(np.float64)
        # Disambiguate up sign: cameras looking slightly downward have dot(mean_fwd, up) < 0
        mean_fwd = F_arr.mean(axis=0)
        if float(np.dot(mean_fwd, up_vec)) > 0.0:
            up_vec = -up_vec
        R_align = _rotation_between_vectors(up_vec, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        scale = 1.0
        t_align = np.zeros(3, dtype=np.float64)

    # Apply preliminary alignment to inspect upright tower geometry
    pts_rot = scale * (pts_xyz @ R_align.T) + t_align
    C_rot = np.array([scale * (R_align @ c) + t_align for c in C_arr], dtype=np.float64)
    F_rot = np.array([R_align @ f for f in F_arr], dtype=np.float64)

    # 3. Re-center XZ strictly on the triangulated camera look-at axis (so tower is at (0, 0)!)
    axis_xz = _triangulate_2d_axis(C_rot, F_rot)
    rad_from_axis = np.hypot(pts_rot[:, 0] - axis_xz[0], pts_rot[:, 2] - axis_xz[1])

    # Estimate tower height inside a core neighborhood around axis_xz
    cam_orbit_r = max(0.5, float(np.median(np.hypot(C_rot[:, 0] - axis_xz[0], C_rot[:, 2] - axis_xz[1]))))
    core_mask = rad_from_axis <= cam_orbit_r * 0.65
    if int(core_mask.sum()) >= 30:
        core_y = pts_rot[core_mask, 1]
    else:
        core_y = pts_rot[:, 1]

    y_lo = float(np.percentile(core_y, 2))
    y_hi = float(np.percentile(core_y, 98))
    cur_h = max(1e-4, y_hi - y_lo)
    target_h = max(2.0, height_meters * world_scale)

    extra_scale = 1.0
    if not used_umeyama:
        extra_scale = target_h / cur_h
    elif cur_h < target_h * 0.35 or cur_h > target_h * 2.2:
        # Correct only if RTK altitude had a large offset while preserving RTK orientation
        extra_scale = target_h / cur_h

    # Combine preliminary transform + axis centering + ground y=0 + optional scale refinement
    final_scale = scale * extra_scale
    pre_shift = np.array([-axis_xz[0], -y_lo, -axis_xz[1]], dtype=np.float64)
    final_t = extra_scale * (t_align + pre_shift)

    pts_aligned = final_scale * (pts_xyz @ R_align.T) + final_t
    view_records: List[Dict[str, Any]] = []
    for im, R_wc, t_wc in zip(ordered_imgs, cam_Rs, cam_ts):
        _, R_new, t_new = transform_point_and_viewmat(
            final_scale, R_align, final_t, pts_xyz[:1], R_wc, t_wc
        )
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3, :3] = R_new.astype(np.float32)
        viewmat[:3, 3] = t_new.astype(np.float32)
        kf = kf_by_name.get(im["name"])
        if kf is None:
            continue
        cam = sfm["cameras"][im["camera_id"]]
        K, dist = camera_intrinsics_matrix(cam)
        view_records.append(
            {
                "name": im["name"],
                "path": kf["path"],
                "viewmat": viewmat,
                "K": K.astype(np.float32),
                "dist": dist,
                "colmap_w": int(cam["width"]),
                "colmap_h": int(cam["height"]),
            }
        )

    return {
        "positions": pts_aligned.astype(np.float32),
        "colors": pts_rgb.astype(np.float32),
        "views": view_records,
        "alignmentMode": align_mode,
        "scale": float(final_scale),
        "targetHeightWorld": float(target_h),
    }


def _estimate_knn_scales(pts: np.ndarray, lo: float = 0.015, hi: float = 0.35) -> np.ndarray:
    n = len(pts)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if not HAS_SCIPY or cKDTree is None or n < 8:
        return np.full((n, 3), 0.065, dtype=np.float32)
    try:
        tree = cKDTree(pts)
        k = min(4, n)
        dists, _ = tree.query(pts, k=k)
        mean_d = np.mean(dists[:, 1:], axis=1)
        s = np.clip(mean_d * 0.75, lo, hi).astype(np.float32)
        return np.repeat(s[:, None], 3, axis=1)
    except Exception:
        return np.full((n, 3), 0.065, dtype=np.float32)


def _create_ssim_window(window_size: int = 11, channel: int = 3, device=None):
    sigma = 1.5
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = g[:, None] * g[None, :]
    return w2d.view(1, 1, window_size, window_size).repeat(channel, 1, 1, 1)


def _compute_ssim(img1, img2, window, window_size: int = 11):
    """Differentiable SSIM for [B, C, H, W] tensors in [0, 1]."""
    c = img1.size(1)
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=c)
    mu2 = F.conv2d(img2, window, padding=pad, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=c) - mu1_mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / (den + 1e-8)).mean()


def filter_tower_cylinder_gaussians(
    positions: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    *,
    height_meters: float,
    world_scale: float = 0.25,
    max_splats: int = 45000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Filters background rooftops/trees & sky halo blobs from the trained full-scene Gaussians
    so only the clean telecom tower + base compound remain in the Aero Tower viewer .splat.
    """
    if len(positions) == 0:
        return positions, colors, scales, quats, opacities

    total_h = max(2.0, height_meters * world_scale)
    max_rad = max(3.6, min(9.5, total_h * 0.48))
    rad = np.hypot(positions[:, 0], positions[:, 2])
    y = positions[:, 1]

    finite_mask = (
        np.all(np.isfinite(positions), axis=1)
        & np.all(np.isfinite(colors), axis=1)
        & np.all(np.isfinite(scales), axis=1)
        & np.isfinite(opacities)
    )
    # Keep tower shaft tightly + a slightly lower compound ring near the base (y < 1.2)
    rad_limit = np.where(y <= 1.2, max_rad * 1.15, max_rad)
    keep = finite_mask & (y >= 0.02) & (y <= total_h * 1.14) & (rad <= rad_limit) & (opacities >= 0.12)

    # Reject overly large smeared Gaussians (typically sky/background floaters)
    max_scale_dim = np.max(scales, axis=1)
    keep &= max_scale_dim <= 0.34

    if int(keep.sum()) < 64:
        # Relax slightly if tower height/scale differs significantly from user input
        keep = finite_mask & (y >= 0.0) & (rad <= max_rad * 1.8) & (opacities >= 0.06)
    if int(keep.sum()) < 16:
        keep = finite_mask

    pos = positions[keep]
    col = colors[keep]
    scl = scales[keep]
    qat = quats[keep]
    opa = opacities[keep]

    # Statistical kNN outlier rejection removes isolated floating halo puffs
    if HAS_SCIPY and cKDTree is not None and len(pos) > 200:
        try:
            tree = cKDTree(pos)
            dists, _ = tree.query(pos, k=8)
            mean_d = np.mean(dists[:, 1:], axis=1)
            thresh = float(np.median(mean_d) + 2.8 * np.std(mean_d))
            inliers = mean_d <= max(0.35, thresh)
            if int(inliers.sum()) >= 120:
                pos, col, scl, qat, opa = pos[inliers], col[inliers], scl[inliers], qat[inliers], opa[inliers]
        except Exception:
            pass

    # Keep highest-importance Gaussians within Aero Tower viewer's 48k budget (no blind striding!)
    if len(pos) > max_splats:
        mean_s = np.clip(np.mean(scl, axis=1), 0.01, 0.30)
        importance = opa * np.sqrt(mean_s)
        top_idx = np.argpartition(importance, -max_splats)[-max_splats:]
        pos, col, scl, qat, opa = pos[top_idx], col[top_idx], scl[top_idx], qat[top_idx], opa[top_idx]

    # Clamp scales & opacities to match TowerThreeViewport.tsx shader contract
    scl = np.clip(scl, 0.03, 0.26).astype(np.float32)
    opa = np.clip(opa, 0.10, 1.0).astype(np.float32)
    col = np.clip(col, 0.0, 1.0).astype(np.float32)
    return pos.astype(np.float32), col, scl, qat.astype(np.float32), opa


def _prepare_training_views(
    aligned_views: List[Dict[str, Any]],
    train_width: int,
) -> List[Dict[str, Any]]:
    prepared: List[Dict[str, Any]] = []
    for vr in aligned_views:
        img = cv2.imread(vr["path"], cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        h0, w0 = img.shape[:2]
        K = vr["K"].astype(np.float64).copy()
        dist = vr.get("dist")
        if dist is not None and np.any(np.abs(dist) > 1e-6):
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w0, h0), 0.0, (w0, h0))
            img = cv2.undistort(img, K, dist, None, new_K)
            K = new_K
        if w0 > train_width:
            scale_x = train_width / float(w0)
            new_h = max(64, int(round(h0 * scale_x)))
            new_w = train_width - (train_width % 2)
            new_h = new_h - (new_h % 2)
            sx = new_w / float(w0)
            sy = new_h / float(h0)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            K[0, 0] *= sx
            K[0, 2] *= sx
            K[1, 1] *= sy
            K[1, 2] *= sy
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        prepared.append(
            {
                "rgb_u8": rgb,  # kept in CPU RAM to keep T4 VRAM low
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "K": K.astype(np.float32),
                "viewmat": vr["viewmat"].astype(np.float32),
            }
        )
    return prepared


def train_gsplat_cuda(
    aligned: Dict[str, Any],
    *,
    height_meters: float,
    world_scale: float = 0.25,
    steps: Optional[int] = None,
    train_width: Optional[int] = None,
    max_gaussians: Optional[int] = None,
    export_max_splats: Optional[int] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Runs real multi-view photometric 3D Gaussian Splatting (L1 + SSIM + adaptive densification)
    via CUDA gsplat on undistorted HD COLMAP camera poses.
    """
    if not (HAS_GSPLAT and gsplat is not None and HAS_TORCH and torch is not None and torch.cuda.is_available()):
        raise RuntimeError("CUDA gsplat is unavailable.")

    t0 = time.perf_counter()
    device = torch.device("cuda")
    total_steps = steps if steps is not None else _env_int("GSPLAT_STEPS", 1000, 100, 6000)
    t_width = train_width if train_width is not None else _env_int("GSPLAT_TRAIN_WIDTH", 960, 320, 1600)
    cap_gaussians = max_gaussians if max_gaussians is not None else _env_int("GSPLAT_MAX_GAUSSIANS", 140000, 10000, 400000)
    max_export = export_max_splats if export_max_splats is not None else _env_int("GSPLAT_EXPORT_MAX_SPLATS", 45000, 8000, 48000)

    train_views = _prepare_training_views(aligned["views"], t_width)
    if len(train_views) < 4:
        raise RuntimeError(f"Insufficient valid undistorted views for gsplat ({len(train_views)}).")

    init_pos = aligned["positions"]
    init_col = np.clip(aligned["colors"], 0.02, 0.98)
    init_scales = _estimate_knn_scales(init_pos, lo=0.015, hi=0.30)

    torch.cuda.reset_peak_memory_stats(device)
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.tensor(init_pos, dtype=torch.float32, device=device)),
            "scales": torch.nn.Parameter(torch.log(torch.tensor(init_scales, dtype=torch.float32, device=device))),
            "quats": torch.nn.Parameter(
                torch.tensor(
                    np.column_stack([np.ones(len(init_pos)), np.zeros((len(init_pos), 3))]),
                    dtype=torch.float32,
                    device=device,
                )
            ),
            "opacities": torch.nn.Parameter(torch.full((len(init_pos),), -0.4, dtype=torch.float32, device=device)),
            "colors": torch.nn.Parameter(torch.logit(torch.tensor(init_col, dtype=torch.float32, device=device))),
        }
    )

    scene_scale = max(2.0, height_meters * world_scale)
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=0.0016 * scene_scale, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=0.005, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=0.001, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=0.05, eps=1e-15),
        "colors": torch.optim.Adam([params["colors"]], lr=0.008, eps=1e-15),
    }

    # Optional adaptive densification via gsplat.strategy.DefaultStrategy
    use_strategy = False
    strategy = None
    strategy_state = None
    if HAS_GSPLAT_STRATEGY and DefaultStrategy is not None:
        try:
            strategy = DefaultStrategy(
                verbose=False,
                prune_opa=0.02,
                grow_grad2d=0.0004,
                grow_scale3d=0.015,
                prune_scale3d=0.12,
                refine_start_iter=max(120, total_steps // 10),
                refine_stop_iter=int(total_steps * 0.72),
                reset_every=max(400, total_steps),
                refine_every=max(80, total_steps // 12),
            )
            strategy.check_sanity(params, optimizers)
            strategy_state = strategy.initialize_state(scene_scale=scene_scale)
            use_strategy = True
        except Exception as strat_exc:
            logger.info("DefaultStrategy unavailable (%s); continuing with fixed-topology photometric Adam.", strat_exc)
            use_strategy = False

    # Pre-upload lightweight camera matrices to GPU; stream RGB images one-by-one from CPU RAM
    gpu_cams = [
        (
            torch.tensor(v["viewmat"], dtype=torch.float32, device=device).unsqueeze(0),
            torch.tensor(v["K"], dtype=torch.float32, device=device).unsqueeze(0),
            v["width"],
            v["height"],
        )
        for v in train_views
    ]
    ssim_window = _create_ssim_window(11, 3, device=device)
    rng = np.random.default_rng(42)
    order: List[int] = []
    l1_history: List[float] = []
    bg_color = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32, device=device)

    logger.info(
        "Starting CUDA gsplat training: views=%d @ %dx%d, init_pts=%d, steps=%d, strategy=%s",
        len(train_views),
        train_views[0]["width"],
        train_views[0]["height"],
        len(init_pos),
        total_steps,
        use_strategy,
    )

    try:
        for step_i in range(total_steps):
            if is_cancelled and is_cancelled():
                raise RuntimeError("Job cancelled during CUDA gsplat optimization.")
            if not order:
                order = list(rng.permutation(len(train_views)))
            v_idx = order.pop()
            vm, K, w_px, h_px = gpu_cams[v_idx]
            gt_rgb = (
                torch.from_numpy(train_views[v_idx]["rgb_u8"]).to(device=device, dtype=torch.float32) / 255.0
            )  # [H, W, 3]

            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)

            quats_unit = params["quats"] / (params["quats"].norm(dim=-1, keepdim=True) + 1e-8)
            scales_pos = torch.exp(torch.clamp(params["scales"], math.log(0.008), math.log(0.65)))
            opas = torch.sigmoid(params["opacities"])
            cols = torch.sigmoid(params["colors"])

            # Slight random background helps keep tower silhouette sharp without eating sky pixels
            use_bg = bg_color if (step_i % 2 == 0) else torch.zeros((1, 3), dtype=torch.float32, device=device)

            rast_out = gsplat.rasterization(
                means=params["means"],
                quats=quats_unit,
                scales=scales_pos,
                opacities=opas,
                colors=cols,
                viewmats=vm,
                Ks=K,
                width=w_px,
                height=h_px,
                packed=False,
                backgrounds=use_bg,
            )
            if isinstance(rast_out, (tuple, list)):
                renders = rast_out[0]
                info = rast_out[2] if len(rast_out) >= 3 and isinstance(rast_out[2], dict) else {}
            else:
                renders = rast_out
                info = {}

            pred_rgb = renders[0, ..., :3]
            l1 = torch.mean(torch.abs(pred_rgb - gt_rgb))
            ssim_val = _compute_ssim(
                pred_rgb.permute(2, 0, 1).unsqueeze(0),
                gt_rgb.permute(2, 0, 1).unsqueeze(0),
                ssim_window,
            )
            loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)
            if not torch.isfinite(loss):
                logger.warning("gsplat hit non-finite loss at step %d; stopping cleanly.", step_i)
                break

            if use_strategy and strategy is not None and strategy_state is not None:
                try:
                    strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step_i, info=info)
                except Exception:
                    use_strategy = False

            loss.backward()

            for opt in optimizers.values():
                opt.step()

            if use_strategy and strategy is not None and strategy_state is not None and len(params["means"]) < cap_gaussians:
                try:
                    strategy.step_post_backward(
                        params=params,
                        optimizers=optimizers,
                        state=strategy_state,
                        step=step_i,
                        info=info,
                        packed=False,
                    )
                except Exception as strat_step_exc:
                    logger.info("Disabling DefaultStrategy mid-run (%s); continuing optimization.", strat_step_exc)
                    use_strategy = False

            # Mild lr decay on Gaussian positions for crisp fine lattice convergence
            if step_i in (int(total_steps * 0.4), int(total_steps * 0.7)):
                for pg in optimizers["means"].param_groups:
                    pg["lr"] *= 0.45

            l1_val = float(l1.detach().item())
            l1_history.append(l1_val)

            if progress_cb and (step_i == 0 or (step_i + 1) % max(40, total_steps // 10) == 0):
                pct = 48 + int(22 * ((step_i + 1) / total_steps))
                progress_cb(
                    3,
                    pct,
                    f"gsplat CUDA training {step_i + 1}/{total_steps} (pts={len(params['means']):,}, L1={l1_val:.4f})...",
                )

        with torch.no_grad():
            full_pos = params["means"].detach().cpu().numpy().astype(np.float32)
            full_col = torch.sigmoid(params["colors"]).detach().cpu().numpy().astype(np.float32)
            full_scl = torch.exp(torch.clamp(params["scales"], math.log(0.01), math.log(0.5))).detach().cpu().numpy().astype(np.float32)
            q_raw = params["quats"].detach()
            full_quat = (q_raw / (q_raw.norm(dim=-1, keepdim=True) + 1e-8)).cpu().numpy().astype(np.float32)
            full_opa = torch.sigmoid(params["opacities"]).detach().cpu().numpy().astype(np.float32)

        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    finally:
        torch.cuda.empty_cache()

    if not l1_history or len(full_pos) == 0:
        raise RuntimeError("CUDA gsplat training completed without usable Gaussians.")

    # Export clean cylinder-masked tower splats for Aero Tower 3D viewer
    tower_pos, tower_col, tower_scl, tower_quat, tower_opa = filter_tower_cylinder_gaussians(
        full_pos,
        full_col,
        full_scl,
        full_quat,
        full_opa,
        height_meters=height_meters,
        world_scale=world_scale,
        max_splats=max_export,
    )

    init_l1 = float(np.mean(l1_history[: min(20, len(l1_history))]))
    final_l1 = float(np.mean(l1_history[-min(25, len(l1_history)) :]))
    psnr_db = round(-20.0 * math.log10(max(1e-4, final_l1)), 2)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    logger.info(
        "CUDA gsplat complete: full=%d -> tower=%d splats, L1 %.4f->%.4f (est PSNR %.1f dB), peak_vram=%.1fMB in %.1fms",
        len(full_pos),
        len(tower_pos),
        init_l1,
        final_l1,
        psnr_db,
        peak_mb,
        elapsed_ms,
    )

    return {
        "positions": tower_pos,
        "colors": tower_col,
        "scales": tower_scl,
        "quats": tower_quat,
        "opacities": tower_opa,
        "fullPositions": full_pos,
        "fullColors": full_col,
        "metrics": {
            "initL1": round(init_l1, 4),
            "finalL1": round(final_l1, 4),
            "estPsnrDb": psnr_db,
            "trainSteps": total_steps,
            "trainedGaussians": int(len(full_pos)),
            "exportedSplats": int(len(tower_pos)),
            "trainViews": len(train_views),
            "trainResolution": f"{train_views[0]['width']}x{train_views[0]['height']}",
            "adaptiveDensification": use_strategy,
            "peakVramMb": round(peak_mb, 1),
            "elapsedMs": elapsed_ms,
        },
    }


def run_colmap_gsplat_pipeline(
    video_path: str,
    srt_points: List[Dict[str, Any]],
    *,
    tower_lat: float,
    tower_lon: float,
    height_meters: float,
    datum_m: float,
    source_name: str,
    world_scale: float = 0.25,
    is_cancelled: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Orchestrates full Option 2 reconstruction:
    1. Sharp HD keyframe extraction
    2. COLMAP SfM camera calibration & sparse triangulation
    3. Umeyama RTK / orbit-PCA upright tower alignment
    4. CUDA gsplat photometric optimization (L1 + SSIM + densification)
    5. Clean cylinder-masked tower .splat & full .ply export
    """
    colmap_info = get_colmap_status()
    if not colmap_info["installed"]:
        raise RuntimeError("COLMAP CLI is not installed.")

    max_kf = _env_int("COLMAP_MAX_FRAMES", 56, 20, 240)
    kf_width = _env_int("COLMAP_IMAGE_WIDTH", 960, 640, 1920)
    work_dir = tempfile.mkdtemp(prefix="aerotower_colmap_")
    images_dir = os.path.join(work_dir, "images")
    try:
        if progress_cb:
            progress_cb(0, 16, f"Extracting up to {max_kf} sharpest keyframes ({kf_width}px) for COLMAP...")
        keyframes = extract_colmap_keyframes(
            video_path,
            images_dir,
            max_frames=max_kf,
            target_width=kf_width,
            is_cancelled=is_cancelled,
        )
        if len(keyframes) < 8:
            raise RuntimeError(f"Video yielded too few HD keyframes for COLMAP ({len(keyframes)}).")

        sfm = run_colmap_sfm(
            images_dir,
            work_dir,
            num_images=len(keyframes),
            max_image_size=kf_width,
            is_cancelled=is_cancelled,
            progress_cb=progress_cb,
        )

        aligned = align_colmap_to_tower_frame(
            sfm,
            keyframes,
            srt_points,
            tower_lat=tower_lat,
            tower_lon=tower_lon,
            height_meters=height_meters,
            datum_m=datum_m,
            world_scale=world_scale,
        )

        # True CUDA gsplat photometric training when installed & GPU active
        if HAS_GSPLAT and HAS_TORCH and torch is not None and torch.cuda.is_available():
            trained = train_gsplat_cuda(
                aligned,
                height_meters=height_meters,
                world_scale=world_scale,
                is_cancelled=is_cancelled,
                progress_cb=progress_cb,
            )
            m = trained["metrics"]
            notice = (
                f"COLMAP+gsplat CUDA: {len(sfm['images'])}/{len(keyframes)} cams · "
                f"{m['trainedGaussians']:,}→{m['exportedSplats']:,} splats · "
                f"L1 {m['initL1']:.3f}→{m['finalL1']:.3f} (~{m['estPsnrDb']} dB) · "
                f"align={aligned['alignmentMode']}"
            )
            return {
                "positions": trained["positions"],
                "colors": trained["colors"],
                "scales": trained["scales"],
                "quats": trained["quats"],
                "opacities": trained["opacities"],
                "fullPositions": trained["fullPositions"],
                "fullColors": trained["fullColors"],
                "gsplatMode": "colmap-gsplat-cuda",
                "gsplatNotice": notice,
                "colmapStats": {
                    "registeredCameras": len(sfm["images"]),
                    "totalKeyframes": len(keyframes),
                    "sparsePoints": int(len(sfm["points_xyz"])),
                    "alignmentMode": aligned["alignmentMode"],
                    **m,
                },
                "pointCount": int(len(trained["positions"])),
                "source": "colmap-gsplat-3dgs",
                "sourceName": source_name,
            }

        # Honest intermediate mode: COLMAP succeeded cleanly even without gsplat wheel
        base_pos = aligned["positions"]
        base_col = np.clip(aligned["colors"], 0.0, 1.0)
        base_scl = _estimate_knn_scales(base_pos, lo=0.03, hi=0.22)
        base_quat = np.zeros((len(base_pos), 4), dtype=np.float32)
        base_quat[:, 0] = 1.0
        base_opa = np.full((len(base_pos),), 0.90, dtype=np.float32)
        tower_pos, tower_col, tower_scl, tower_quat, tower_opa = filter_tower_cylinder_gaussians(
            base_pos,
            base_col,
            base_scl,
            base_quat,
            base_opa,
            height_meters=height_meters,
            world_scale=world_scale,
            max_splats=45000,
        )
        notice = (
            f"COLMAP SfM only ({len(sfm['images'])}/{len(keyframes)} cams, "
            f"{len(tower_pos):,} tower pts, align={aligned['alignmentMode']}) — "
            "install gsplat CUDA for dense photorealistic splats."
        )
        return {
            "positions": tower_pos,
            "colors": tower_col,
            "scales": tower_scl,
            "quats": tower_quat,
            "opacities": tower_opa,
            "fullPositions": base_pos,
            "fullColors": base_col,
            "gsplatMode": "colmap-sfm-sparse",
            "gsplatNotice": notice,
            "colmapStats": {
                "registeredCameras": len(sfm["images"]),
                "totalKeyframes": len(keyframes),
                "sparsePoints": int(len(sfm["points_xyz"])),
                "exportedSplats": int(len(tower_pos)),
                "alignmentMode": aligned["alignmentMode"],
            },
            "pointCount": int(len(tower_pos)),
            "source": "colmap-sfm",
            "sourceName": source_name,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
