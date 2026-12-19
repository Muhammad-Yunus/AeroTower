"""
Aero Tower Colab Backend — Persistent SQL Database & RustFS (S3-Compatible) Storage Layer.
Supports PostgreSQL via discrete env vars (DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD,
DB_SSL, DB_SCHEMA) with automatic SQLite fallback when DB_HOST is unset.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from logging_utils import get_logger
except ImportError:  # pragma: no cover
    from colab_backend.logging_utils import get_logger

logger = get_logger("storage")

try:
    import boto3
    from botocore.client import Config as BotoConfig
    from botocore.exceptions import ClientError as BotoClientError
    HAS_BOTO3 = True
except Exception:
    boto3 = None  # type: ignore
    BotoConfig = None  # type: ignore
    BotoClientError = None  # type: ignore
    HAS_BOTO3 = False


def _is_s3_missing_bucket_error(exc: Exception) -> bool:
    """Returns True only when S3 explicitly reports the bucket does not exist."""
    if BotoClientError is not None and isinstance(exc, BotoClientError):
        resp = getattr(exc, "response", None) or {}
        code = str((resp.get("Error") or {}).get("Code") or "").strip()
        http_status = int((resp.get("ResponseMetadata") or {}).get("HTTPStatusCode") or 0)
        return code in {"404", "NoSuchBucket", "NotFound"} or http_status == 404
    code_attr = str(getattr(exc, "code", "") or "").strip()
    return code_attr in {"404", "NoSuchBucket", "NotFound"}

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    HAS_PSYCOPG2 = True
except Exception:
    psycopg2 = None  # type: ignore
    RealDictCursor = None  # type: ignore
    HAS_PSYCOPG2 = False


DATA_DIR = Path(os.environ.get("AEROTOWER_DATA_DIR", "./aerotower_data")).resolve()
CLOUDS_DIR = DATA_DIR / "clouds"
REPORTS_DIR = DATA_DIR / "reports"
DB_PATH = Path(os.environ.get("AEROTOWER_DB_PATH", str(DATA_DIR / "aerotower.db"))).resolve()

_SCHEMA_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _parse_pg_sslmode(raw: Optional[str]) -> str:
    val = (raw or "").strip().lower()
    if not val or val in {"false", "0", "off", "disable"}:
        return "disable"
    if val == "verify-full":
        return "verify-full"
    if val == "verify-ca":
        return "verify-ca"
    return "require"


def _sanitize_pg_schema(raw: Optional[str]) -> str:
    candidate = (raw or "public").strip()
    return candidate if _SCHEMA_IDENT_RE.match(candidate) else "public"


def _get_pg_config() -> Dict[str, Any]:
    host = os.environ.get("DB_HOST", "").strip()
    name = os.environ.get("DB_NAME", "").strip()
    user = os.environ.get("DB_USER", "").strip()
    password = os.environ.get("DB_PASSWORD", "")
    raw_port = os.environ.get("DB_PORT", "5432").strip()
    try:
        port = max(1, min(65535, int(raw_port or "5432")))
    except ValueError:
        port = 5432
    sslmode = _parse_pg_sslmode(os.environ.get("DB_SSL"))
    schema = _sanitize_pg_schema(os.environ.get("DB_SCHEMA"))
    return {
        "enabled": bool(host and name and user),
        "host": host,
        "port": port,
        "dbname": name,
        "user": user,
        "password": password,
        "sslmode": sslmode,
        "schema": schema,
    }


def is_postgres_enabled() -> bool:
    return bool(_get_pg_config()["enabled"])


def _convert_placeholders_to_pg(sql: str) -> str:
    out: List[str] = []
    in_single_quote = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            if in_single_quote and i + 1 < n and sql[i + 1] == "'":
                out.append("''")
                i += 2
                continue
            in_single_quote = not in_single_quote
            out.append(ch)
            i += 1
            continue
        if not in_single_quote and ch == "?":
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CLOUDS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


class _DbSession:
    """Thin dual-mode wrapper over psycopg2 (PostgreSQL) or sqlite3."""

    def __init__(self, as_dict: bool = False, connect_timeout: int = 10) -> None:
        cfg = _get_pg_config()
        self.engine = "postgresql" if cfg["enabled"] else "sqlite"
        self.towers_table = "colab_towers" if self.engine == "postgresql" else "towers"
        self.cfg = cfg
        self.as_dict = as_dict
        if self.engine == "postgresql":
            if not HAS_PSYCOPG2 or psycopg2 is None:
                raise RuntimeError(
                    "PostgreSQL is configured via DB_HOST/DB_NAME/DB_USER, "
                    "but psycopg2-binary is not installed."
                )
            schema = cfg["schema"]
            self.conn = psycopg2.connect(
                host=cfg["host"],
                port=cfg["port"],
                dbname=cfg["dbname"],
                user=cfg["user"],
                password=cfg["password"],
                sslmode=cfg["sslmode"],
                connect_timeout=max(1, int(connect_timeout)),
                options=f"-c search_path={schema},public",
            )
        else:
            self.conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
            if as_dict:
                self.conn.row_factory = sqlite3.Row

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> Any:
        if self.engine == "postgresql":
            cur = self.conn.cursor(cursor_factory=RealDictCursor if self.as_dict else None)
            cur.execute(_convert_placeholders_to_pg(sql), tuple(params) if params is not None else ())
            return cur
        return self.conn.execute(sql, tuple(params) if params is not None else ())

    def fetchall(self, sql: str, params: Optional[Sequence[Any]] = None) -> List[Any]:
        cur = self.execute(sql, params)
        rows = cur.fetchall()
        if self.engine == "postgresql":
            cur.close()
        return rows

    def fetchone(self, sql: str, params: Optional[Sequence[Any]] = None) -> Optional[Any]:
        cur = self.execute(sql, params)
        row = cur.fetchone()
        if self.engine == "postgresql":
            cur.close()
        return row

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _db_identity() -> Dict[str, Any]:
    cfg = _get_pg_config()
    if cfg["enabled"]:
        return {
            "dbEngine": "postgresql",
            "dbTarget": f"{cfg['host']}:{cfg['port']}/{cfg['dbname']} ({cfg['schema']})",
        }
    return {
        "dbEngine": "sqlite",
        "dbTarget": str(DB_PATH),
        "dbPath": str(DB_PATH),
    }


def _safe_json_loads(raw: Any, fallback: Any) -> Any:
    if not isinstance(raw, str) or not raw.strip():
        return fallback
    try:
        return json.loads(raw)
    except Exception as exc:
        logger.warning("Failed to decode persisted JSON column (%s); using fallback.", exc)
        return fallback


_DB_INIT_LOCK = threading.Lock()
_DB_INIT_DONE_KEYS: set[str] = set()
_DB_HEALTH_LOCK = threading.Lock()
_DB_HEALTH_CACHE: Dict[str, Any] = {"key": "", "ts": 0.0, "result": None}
_DB_HEALTH_INFLIGHT: Dict[str, threading.Event] = {}


def init_db(force: bool = False) -> Dict[str, Any]:
    """Initializes persistent PostgreSQL or SQLite tables once per target DB."""
    _ensure_dirs()
    ident = _db_identity()
    cache_key = f"{ident['dbEngine']}|{ident['dbTarget']}"
    if not force and cache_key in _DB_INIT_DONE_KEYS:
        return {"dbReady": True, **ident}

    with _DB_INIT_LOCK:
        if not force and cache_key in _DB_INIT_DONE_KEYS:
            return {"dbReady": True, **ident}
        session = _DbSession()
        float_type = "DOUBLE PRECISION" if session.engine == "postgresql" else "REAL"
        try:
            if session.engine == "postgresql":
                schema = session.cfg["schema"]
                if schema != "public":
                    session.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                    session.execute(f'SET search_path TO "{schema}", public')
            else:
                session.execute("PRAGMA journal_mode=WAL;")

            towers_tbl = session.towers_table
            session.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {towers_tbl} (
                    tower_id TEXT PRIMARY KEY,
                    tower_name TEXT NOT NULL,
                    lat {float_type} NOT NULL,
                    lon {float_type} NOT NULL,
                    height_meters {float_type} NOT NULL,
                    ring_count INTEGER NOT NULL,
                    structure_type TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Backward-compatible schema migrations for rich GIS tower persistence
            migrations: List[Tuple[str, str]] = [
                ("code", "TEXT DEFAULT ''"),
                ("region", "TEXT DEFAULT 'Field Scan'"),
                ("address", "TEXT DEFAULT ''"),
                ("ground_elevation_msl", f"{float_type} DEFAULT 6.0"),
                ("summary", "TEXT DEFAULT ''"),
                ("assets_json", "TEXT DEFAULT '[]'"),
            ]
            if session.engine == "postgresql":
                for col_name, col_def in migrations:
                    session.execute(f"ALTER TABLE {towers_tbl} ADD COLUMN IF NOT EXISTS {col_name} {col_def}")
            else:
                existing_cols = {
                    row[1] for row in session.fetchall(f"PRAGMA table_info({towers_tbl})")
                }
                for col_name, col_def in migrations:
                    if col_name not in existing_cols:
                        session.execute(f"ALTER TABLE {towers_tbl} ADD COLUMN {col_name} {col_def}")

            session.execute(
                """
                CREATE TABLE IF NOT EXISTS fusion_jobs (
                    job_id TEXT PRIMARY KEY,
                    tower_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    sam_mode TEXT NOT NULL,
                    gsplat_mode TEXT NOT NULL,
                    splat_point_count INTEGER NOT NULL,
                    local_splat_path TEXT,
                    local_ply_path TEXT,
                    rustfs_bucket TEXT,
                    rustfs_video_key TEXT,
                    rustfs_splat_key TEXT,
                    rustfs_ply_key TEXT,
                    rustfs_report_key TEXT,
                    report_json TEXT NOT NULL,
                    assets_json TEXT NOT NULL,
                    flight_frames_json TEXT NOT NULL,
                    previews_json TEXT NOT NULL
                )
                """
            )
            session.commit()
            _DB_INIT_DONE_KEYS.add(cache_key)
        finally:
            session.close()
    return {"dbReady": True, **ident}


def check_db_health(
    ttl_sec: float = 15.0,
    connect_timeout: int = 2,
    max_wait_sec: float = 2.0,
) -> Dict[str, Any]:
    """Fast, TTL-cached, wall-clock-bounded DB health probe for /health."""
    ident = _db_identity()
    cache_key = f"{ident['dbEngine']}|{ident['dbTarget']}"
    now = time.monotonic()
    with _DB_HEALTH_LOCK:
        cached = _DB_HEALTH_CACHE.get("result")
        if (
            cached is not None
            and _DB_HEALTH_CACHE.get("key") == cache_key
            and (now - float(_DB_HEALTH_CACHE.get("ts", 0.0))) < ttl_sec
        ):
            return dict(cached)
        if ident["dbEngine"] == "sqlite":
            # SQLite local file probe is fast; run directly so tests see fresh state
            pass
        else:
            event = _DB_HEALTH_INFLIGHT.get(cache_key)
            should_start = event is None
            if should_start:
                event = threading.Event()
                _DB_HEALTH_INFLIGHT[cache_key] = event

                def _probe_pg(ev: threading.Event = event) -> None:
                    try:
                        probe = _DbSession(connect_timeout=connect_timeout)
                        try:
                            probe.fetchone("SELECT 1")
                        finally:
                            probe.close()
                        res = init_db()
                    except Exception as exc:
                        logger.warning("Database health check failed (%s): %s", ident["dbEngine"], exc)
                        res = {"dbReady": False, **ident, "error": str(exc)}
                    with _DB_HEALTH_LOCK:
                        _DB_HEALTH_CACHE["key"] = cache_key
                        _DB_HEALTH_CACHE["ts"] = time.monotonic()
                        _DB_HEALTH_CACHE["result"] = res
                        if _DB_HEALTH_INFLIGHT.get(cache_key) is ev:
                            _DB_HEALTH_INFLIGHT.pop(cache_key, None)
                    ev.set()

                threading.Thread(target=_probe_pg, name="aerotower-db-health", daemon=True).start()

    if ident["dbEngine"] == "sqlite":
        try:
            result = init_db()
        except Exception as exc:
            logger.warning("Database health check failed (sqlite): %s", exc)
            result = {"dbReady": False, **ident, "error": str(exc)}
        with _DB_HEALTH_LOCK:
            _DB_HEALTH_CACHE["key"] = cache_key
            _DB_HEALTH_CACHE["ts"] = time.monotonic()
            _DB_HEALTH_CACHE["result"] = result
        return dict(result)

    assert event is not None
    finished = event.wait(timeout=max(0.1, float(max_wait_sec)))
    with _DB_HEALTH_LOCK:
        cached = _DB_HEALTH_CACHE.get("result")
        if finished and cached is not None and _DB_HEALTH_CACHE.get("key") == cache_key:
            return dict(cached)
    return {
        "dbReady": False,
        **ident,
        "error": f"Database health probe timed out after {max_wait_sec:.1f}s (check DB_HOST/DB_PORT firewall or DNS).",
    }


class RustFSClient:
    """S3-compatible object storage adapter targeting RustFS (or MinIO/AWS S3)."""

    def __init__(self) -> None:
        self.endpoint = os.environ.get("RUSTFS_ENDPOINT", "").strip()
        self.access_key = os.environ.get("RUSTFS_ACCESS_KEY", "").strip()
        self.secret_key = os.environ.get("RUSTFS_SECRET_KEY", "").strip()
        self.bucket = os.environ.get("RUSTFS_BUCKET", "aerotower-scans").strip() or "aerotower-scans"
        self.region = os.environ.get("RUSTFS_REGION", "us-east-1").strip() or "us-east-1"
        self._client = None
        self._health_client = None
        self._health_cache_ts = 0.0
        self._health_cache_result: Optional[Dict[str, Any]] = None
        self._health_lock = threading.Lock()
        self._health_inflight: Optional[threading.Event] = None
        self._last_error: Optional[str] = None

    @property
    def configured(self) -> bool:
        return bool(HAS_BOTO3 and self.endpoint and self.access_key and self.secret_key)

    def _get_client(self):
        if not self.configured:
            return None
        if self._client is None:
            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                region_name=self.region,
                config=BotoConfig(
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                    connect_timeout=10,
                    read_timeout=120,
                    retries={"max_attempts": 2},
                ),
            )
        return self._client

    def _get_health_client(self):
        if not self.configured:
            return None
        if self._health_client is None:
            self._health_client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                region_name=self.region,
                config=BotoConfig(
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                    connect_timeout=2,
                    read_timeout=2,
                    retries={"max_attempts": 1},
                ),
            )
        return self._health_client

    def check_health(self, ttl_sec: float = 30.0, max_wait_sec: float = 2.0) -> Dict[str, Any]:
        if not HAS_BOTO3:
            return {"configured": False, "connected": False, "reason": "boto3 not installed"}
        if not (self.endpoint and self.access_key and self.secret_key):
            return {
                "configured": False,
                "connected": False,
                "reason": "Set RUSTFS_ENDPOINT, RUSTFS_ACCESS_KEY, RUSTFS_SECRET_KEY env vars",
            }
        now = time.monotonic()
        with self._health_lock:
            if self._health_cache_result is not None and (now - self._health_cache_ts) < ttl_sec:
                return dict(self._health_cache_result)
            event = self._health_inflight
            should_start = event is None
            if should_start:
                event = threading.Event()
                self._health_inflight = event

                def _probe_rustfs(ev: threading.Event = event) -> None:
                    try:
                        client = self._get_health_client()
                        assert client is not None
                        try:
                            client.head_bucket(Bucket=self.bucket)
                        except Exception as head_exc:
                            if not _is_s3_missing_bucket_error(head_exc):
                                raise
                            logger.info(
                                "RustFS bucket %s missing (%s); attempting create_bucket.",
                                self.bucket,
                                head_exc,
                            )
                            client.create_bucket(Bucket=self.bucket)
                        self._last_error = None
                        res: Dict[str, Any] = {
                            "configured": True,
                            "connected": True,
                            "endpoint": self.endpoint,
                            "bucket": self.bucket,
                        }
                    except Exception as exc:
                        self._last_error = str(exc)
                        logger.warning("RustFS health check failed (%s): %s", self.endpoint, exc)
                        res = {
                            "configured": True,
                            "connected": False,
                            "endpoint": self.endpoint,
                            "bucket": self.bucket,
                            "reason": str(exc),
                        }
                    with self._health_lock:
                        self._health_cache_ts = time.monotonic()
                        self._health_cache_result = res
                        if self._health_inflight is ev:
                            self._health_inflight = None
                    ev.set()

                threading.Thread(target=_probe_rustfs, name="aerotower-rustfs-health", daemon=True).start()

        assert event is not None
        finished = event.wait(timeout=max(0.1, float(max_wait_sec)))
        with self._health_lock:
            if finished and self._health_cache_result is not None:
                return dict(self._health_cache_result)
        return {
            "configured": True,
            "connected": False,
            "endpoint": self.endpoint,
            "bucket": self.bucket,
            "reason": f"RustFS health probe timed out after {max_wait_sec:.1f}s (endpoint unreachable or slow).",
        }

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> Optional[str]:
        if not self.configured:
            return None
        try:
            client = self._get_client()
            assert client is not None
            try:
                client.head_bucket(Bucket=self.bucket)
            except Exception as head_exc:
                if not _is_s3_missing_bucket_error(head_exc):
                    raise
                client.create_bucket(Bucket=self.bucket)
            client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
            logger.info("Uploaded %d bytes to RustFS s3://%s/%s", len(data), self.bucket, key)
            return key
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("RustFS put_bytes failed for %s: %s", key, exc, exc_info=True)
            return None

    def put_file(self, key: str, file_path: str, content_type: str = "application/octet-stream") -> Optional[str]:
        if not self.configured or not file_path or not os.path.exists(file_path):
            return None
        try:
            client = self._get_client()
            assert client is not None
            try:
                client.head_bucket(Bucket=self.bucket)
            except Exception:
                client.create_bucket(Bucket=self.bucket)
            file_size = os.path.getsize(file_path)
            client.upload_file(
                file_path,
                self.bucket,
                key,
                ExtraArgs={"ContentType": content_type},
            )
            logger.info("Uploaded file (%d bytes) to RustFS s3://%s/%s", file_size, self.bucket, key)
            return key
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("RustFS put_file failed for %s (%s): %s", key, file_path, exc, exc_info=True)
            return None

    def get_bytes(self, key: str) -> Optional[bytes]:
        if not self.configured or not key:
            return None
        try:
            client = self._get_client()
            assert client is not None
            obj = client.get_object(Bucket=self.bucket, Key=key)
            return obj["Body"].read()
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("RustFS get_bytes failed for %s: %s", key, exc)
            return None

    def presign_get(self, key: str, expires_sec: int = 3600) -> Optional[str]:
        if not self.configured or not key:
            return None
        try:
            client = self._get_client()
            assert client is not None
            return client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=expires_sec,
            )
        except Exception as exc:
            logger.warning("RustFS presign_get failed for %s: %s", key, exc)
            return None


RUSTFS = RustFSClient()


def _guess_video_content_type(filename: Optional[str]) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".webm":
        return "video/webm"
    if ext == ".mkv":
        return "video/x-matroska"
    if ext == ".m4v":
        return "video/x-m4v"
    if ext == ".avi":
        return "video/x-msvideo"
    return "video/mp4"


def persist_fusion_job(
    *,
    job_id: str,
    tower_meta: Dict[str, Any],
    sam_mode: str,
    gsplat_mode: str,
    splat_bytes: bytes,
    ply_bytes: bytes,
    report: Dict[str, Any],
    assets: List[Dict[str, Any]],
    flight_frames: List[Dict[str, Any]],
    previews: Dict[str, Optional[str]],
    video_bytes: Optional[bytes] = None,
    video_path: Optional[str] = None,
    video_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves cloud binaries to disk + RustFS (if configured) and commits job metadata to SQLite DB."""
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()

    local_splat_path = CLOUDS_DIR / f"{job_id}.splat"
    local_ply_path = CLOUDS_DIR / f"{job_id}.ply"
    local_splat_path.write_bytes(splat_bytes)
    local_ply_path.write_bytes(ply_bytes)

    rustfs_video_key: Optional[str] = None
    rustfs_splat_key: Optional[str] = None
    rustfs_ply_key: Optional[str] = None
    rustfs_report_key: Optional[str] = None

    if RUSTFS.configured:
        safe_video_name = os.path.basename(video_filename or "drone.mp4") or "drone.mp4"
        video_content_type = _guess_video_content_type(safe_video_name)
        if video_path and os.path.exists(video_path):
            rustfs_video_key = RUSTFS.put_file(
                f"raw/{job_id}/{safe_video_name}",
                video_path,
                video_content_type,
            )
        elif video_bytes and video_filename:
            rustfs_video_key = RUSTFS.put_bytes(
                f"raw/{job_id}/{safe_video_name}",
                video_bytes,
                video_content_type,
            )
        rustfs_splat_key = RUSTFS.put_bytes(f"clouds/{job_id}/cloud.splat", splat_bytes, "application/octet-stream")
        rustfs_ply_key = RUSTFS.put_bytes(f"clouds/{job_id}/cloud.ply", ply_bytes, "text/plain")
        rustfs_report_key = RUSTFS.put_bytes(
            f"reports/{job_id}/audit.json",
            json.dumps({"report": report, "assets": assets}, indent=2).encode("utf-8"),
            "application/json",
        )

    # Strip large base64 framePreviewUrl before persisting flight_frames JSON to SQLite
    compact_frames = [
        {k: v for k, v in f.items() if k != "framePreviewUrl"}
        for f in flight_frames
    ]

    session = _DbSession()
    try:
        summary_text = tower_meta.get("summary") or (
            f"{tower_meta['structureType']} digital twin reconstructed with "
            f"{int(report.get('splatPointCount', 0)):,} 3DGS splats and {len(assets)} SAM assemblies."
        )
        towers_tbl = session.towers_table
        session.execute(
            f"""
            INSERT INTO {towers_tbl} (
                tower_id, tower_name, lat, lon, height_meters, ring_count, structure_type, updated_at,
                code, region, address, ground_elevation_msl, summary, assets_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tower_id) DO UPDATE SET
                tower_name=excluded.tower_name,
                lat=excluded.lat,
                lon=excluded.lon,
                height_meters=excluded.height_meters,
                ring_count=excluded.ring_count,
                structure_type=excluded.structure_type,
                updated_at=excluded.updated_at,
                code=CASE WHEN excluded.code != '' THEN excluded.code ELSE {towers_tbl}.code END,
                region=CASE WHEN excluded.region != '' THEN excluded.region ELSE {towers_tbl}.region END,
                address=CASE WHEN excluded.address != '' THEN excluded.address ELSE {towers_tbl}.address END,
                ground_elevation_msl=excluded.ground_elevation_msl,
                summary=CASE WHEN excluded.summary != '' THEN excluded.summary ELSE {towers_tbl}.summary END,
                assets_json=excluded.assets_json
            """,
            (
                tower_meta["towerId"],
                tower_meta["towerName"],
                float(tower_meta["lat"]),
                float(tower_meta["lon"]),
                float(tower_meta["heightMeters"]),
                int(tower_meta["ringCount"]),
                tower_meta["structureType"],
                now_iso,
                str(tower_meta.get("code") or ""),
                str(tower_meta.get("region") or "Field Scan"),
                str(tower_meta.get("address") or ""),
                float(tower_meta.get("groundElevationMsl") or 6.0),
                summary_text,
                json.dumps(assets),
            ),
        )
        session.execute(
            """
            INSERT INTO fusion_jobs (
                job_id, tower_id, created_at, sam_mode, gsplat_mode, splat_point_count,
                local_splat_path, local_ply_path,
                rustfs_bucket, rustfs_video_key, rustfs_splat_key, rustfs_ply_key, rustfs_report_key,
                report_json, assets_json, flight_frames_json, previews_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                tower_id=excluded.tower_id,
                created_at=excluded.created_at,
                sam_mode=excluded.sam_mode,
                gsplat_mode=excluded.gsplat_mode,
                splat_point_count=excluded.splat_point_count,
                local_splat_path=excluded.local_splat_path,
                local_ply_path=excluded.local_ply_path,
                rustfs_bucket=excluded.rustfs_bucket,
                rustfs_video_key=excluded.rustfs_video_key,
                rustfs_splat_key=excluded.rustfs_splat_key,
                rustfs_ply_key=excluded.rustfs_ply_key,
                rustfs_report_key=excluded.rustfs_report_key,
                report_json=excluded.report_json,
                assets_json=excluded.assets_json,
                flight_frames_json=excluded.flight_frames_json,
                previews_json=excluded.previews_json
            """,
            (
                job_id,
                tower_meta["towerId"],
                now_iso,
                sam_mode,
                gsplat_mode,
                int(report.get("splatPointCount", 0)),
                str(local_splat_path),
                str(local_ply_path),
                RUSTFS.bucket if RUSTFS.configured else None,
                rustfs_video_key,
                rustfs_splat_key,
                rustfs_ply_key,
                rustfs_report_key,
                json.dumps(report),
                json.dumps(assets),
                json.dumps(compact_frames),
                json.dumps(previews),
            ),
        )
        session.commit()
        logger.info(
            "Persisted fusion job %s (db=%s, tower=%s, splats=%d, assets=%d, sam=%s, 3dgs=%s)",
            job_id,
            session.engine,
            tower_meta["towerId"],
            int(report.get("splatPointCount", 0)),
            len(assets),
            sam_mode,
            gsplat_mode,
        )
    finally:
        session.close()

    return {
        **_db_identity(),
        "rustfs": {
            "enabled": bool(rustfs_splat_key or rustfs_ply_key),
            "bucket": RUSTFS.bucket if RUSTFS.configured else None,
            "videoKey": rustfs_video_key,
            "splatKey": rustfs_splat_key,
            "plyKey": rustfs_ply_key,
            "reportKey": rustfs_report_key,
            "splatPresignedUrl": RUSTFS.presign_get(rustfs_splat_key or "") if rustfs_splat_key else None,
            "plyPresignedUrl": RUSTFS.presign_get(rustfs_ply_key or "") if rustfs_ply_key else None,
        },
    }


def list_fusion_jobs(limit: int = 25) -> List[Dict[str, Any]]:
    init_db()
    session = _DbSession(as_dict=True)
    try:
        rows = session.fetchall(
            """
            SELECT job_id, tower_id, created_at, sam_mode, gsplat_mode, splat_point_count,
                   rustfs_bucket, rustfs_splat_key, rustfs_ply_key, report_json
            FROM fusion_jobs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        out = []
        for r in rows:
            out.append(
                {
                    "jobId": r["job_id"],
                    "towerId": r["tower_id"],
                    "createdAt": r["created_at"],
                    "samMode": r["sam_mode"],
                    "gsplatMode": r["gsplat_mode"],
                    "splatPointCount": r["splat_point_count"],
                    "rustfsBucket": r["rustfs_bucket"],
                    "rustfsSplatKey": r["rustfs_splat_key"],
                    "rustfsPlyKey": r["rustfs_ply_key"],
                    "report": _safe_json_loads(r["report_json"], {}),
                }
            )
        return out
    finally:
        session.close()


def get_fusion_job(job_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    session = _DbSession(as_dict=True)
    try:
        r = session.fetchone("SELECT * FROM fusion_jobs WHERE job_id = ?", (job_id,))
        if not r:
            return None
        return {
            "jobId": r["job_id"],
            "towerId": r["tower_id"],
            "createdAt": r["created_at"],
            "samMode": r["sam_mode"],
            "gsplatMode": r["gsplat_mode"],
            "splatPointCount": r["splat_point_count"],
            "localSplatPath": r["local_splat_path"],
            "localPlyPath": r["local_ply_path"],
            "rustfsBucket": r["rustfs_bucket"],
            "rustfsSplatKey": r["rustfs_splat_key"],
            "rustfsPlyKey": r["rustfs_ply_key"],
            "rustfsReportKey": r["rustfs_report_key"],
            "report": _safe_json_loads(r["report_json"], {}),
            "assets": _safe_json_loads(r["assets_json"], []),
            "flightFrames": _safe_json_loads(r["flight_frames_json"], []),
            "previews": _safe_json_loads(r["previews_json"], {}),
        }
    finally:
        session.close()


def load_cloud_bytes(job_id: str, kind: str) -> Optional[bytes]:
    """Loads .splat or .ply binary from local disk cache or RustFS bucket."""
    job = get_fusion_job(job_id)
    if not job:
        return None
    local_path = job["localSplatPath"] if kind == "splat" else job["localPlyPath"]
    if local_path and os.path.exists(local_path):
        return Path(local_path).read_bytes()
    key = job["rustfsSplatKey"] if kind == "splat" else job["rustfsPlyKey"]
    if key:
        return RUSTFS.get_bytes(key)
    return None


def upsert_tower_record(tower: Dict[str, Any]) -> Dict[str, Any]:
    """Upserts a tower site & its asset inventory into PostgreSQL or SQLite towers table."""
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    tower_id = str(tower.get("id") or tower.get("towerId") or "").strip()
    if not tower_id:
        raise ValueError("tower id is required")

    try:
        lat = float(tower.get("lat", -6.18))
        lon = float(tower.get("lon", 106.84))
    except (TypeError, ValueError) as exc:
        raise ValueError("tower lat and lon must be numeric") from exc
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("tower lat and lon must be finite coordinates")

    try:
        height_m = float(tower.get("heightMeters", 60.0))
        if not math.isfinite(height_m) or height_m <= 0:
            height_m = 60.0
    except (TypeError, ValueError):
        height_m = 60.0

    try:
        ring_cnt = max(4, int(tower.get("ringCount", 15)))
    except (TypeError, ValueError):
        ring_cnt = 15

    try:
        ground_msl = float(tower.get("groundElevationMsl", 6.0))
        if not math.isfinite(ground_msl):
            ground_msl = 6.0
    except (TypeError, ValueError):
        ground_msl = 6.0

    assets = tower.get("assets") if isinstance(tower.get("assets"), list) else []
    session = _DbSession()
    try:
        towers_tbl = session.towers_table
        session.execute(
            f"""
            INSERT INTO {towers_tbl} (
                tower_id, tower_name, lat, lon, height_meters, ring_count, structure_type, updated_at,
                code, region, address, ground_elevation_msl, summary, assets_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tower_id) DO UPDATE SET
                tower_name=excluded.tower_name,
                lat=excluded.lat,
                lon=excluded.lon,
                height_meters=excluded.height_meters,
                ring_count=excluded.ring_count,
                structure_type=excluded.structure_type,
                updated_at=excluded.updated_at,
                code=excluded.code,
                region=excluded.region,
                address=excluded.address,
                ground_elevation_msl=excluded.ground_elevation_msl,
                summary=excluded.summary,
                assets_json=excluded.assets_json
            """,
            (
                tower_id,
                str(tower.get("name") or tower.get("towerName") or tower_id),
                lat,
                lon,
                height_m,
                ring_cnt,
                str(tower.get("structureType") or "SST 4-Leg"),
                now_iso,
                str(tower.get("code") or tower_id.upper()[:10]),
                str(tower.get("region") or "Field Scan"),
                str(tower.get("address") or ""),
                ground_msl,
                str(tower.get("summary") or ""),
                json.dumps(assets),
            ),
        )
        session.commit()
    finally:
        session.close()
    return {"towerId": tower_id, "updatedAt": now_iso}


def delete_tower_record(tower_id: str) -> bool:
    init_db()
    session = _DbSession()
    try:
        cur = session.execute(f"DELETE FROM {session.towers_table} WHERE tower_id = ?", (tower_id,))
        deleted = cur.rowcount > 0
        if session.engine == "postgresql":
            cur.close()
        cur2 = session.execute("DELETE FROM fusion_jobs WHERE tower_id = ?", (tower_id,))
        if session.engine == "postgresql":
            cur2.close()
        session.commit()
        return deleted
    finally:
        session.close()


def list_towers_with_latest_jobs() -> List[Dict[str, Any]]:
    """Returns all towers stored in PostgreSQL/SQLite hydrated with their latest 3DGS/RF fusion job."""
    init_db()
    session = _DbSession(as_dict=True)
    db_label = "PostgreSQL" if session.engine == "postgresql" else "SQLite"
    try:
        tower_rows = session.fetchall(
            f"""
            SELECT * FROM {session.towers_table} ORDER BY updated_at DESC
            """
        )

        out: List[Dict[str, Any]] = []
        for tr in tower_rows:
            tid = tr["tower_id"]
            job_row = session.fetchone(
                """
                SELECT * FROM fusion_jobs
                WHERE tower_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (tid,),
            )

            tower_assets = _safe_json_loads(tr["assets_json"], [])
            if not isinstance(tower_assets, list):
                tower_assets = []
            flight_frames: List[Dict[str, Any]] = []
            previews: Dict[str, Any] = {}
            splat_point_count = 0
            job_id: Optional[str] = None
            sam_mode: Optional[str] = None
            gsplat_mode: Optional[str] = None
            last_audit_at = tr["updated_at"]

            if job_row:
                job_id = job_row["job_id"]
                sam_mode = job_row["sam_mode"]
                gsplat_mode = job_row["gsplat_mode"]
                splat_point_count = int(job_row["splat_point_count"] or 0)
                if not tower_assets:
                    loaded_assets = _safe_json_loads(job_row["assets_json"], [])
                    tower_assets = loaded_assets if isinstance(loaded_assets, list) else []
                loaded_frames = _safe_json_loads(job_row["flight_frames_json"], [])
                flight_frames = loaded_frames if isinstance(loaded_frames, list) else []
                loaded_previews = _safe_json_loads(job_row["previews_json"], {})
                previews = loaded_previews if isinstance(loaded_previews, dict) else {}
                last_audit_at = f"Colab DB Synced · {job_row['created_at'][:16].replace('T', ' ')} UTC"

            verified_count = sum(1 for a in tower_assets if a.get("auditStatus") == "Verified")
            rf_verified_pct = round((verified_count / len(tower_assets)) * 100) if tower_assets else 0
            opname_pct = 99 if splat_point_count >= 1200 else (88 if splat_point_count > 0 else 0)

            out.append(
                {
                    "id": tid,
                    "code": tr["code"] or tid.upper()[:12],
                    "name": tr["tower_name"],
                    "region": tr["region"] or "Field Scan",
                    "address": tr["address"] or f"GPS {tr['lat']:.5f}, {tr['lon']:.5f}",
                    "lat": float(tr["lat"]),
                    "lon": float(tr["lon"]),
                    "structureType": tr["structure_type"],
                    "heightMeters": float(tr["height_meters"]),
                    "ringCount": int(tr["ring_count"]),
                    "groundElevationMsl": float(tr["ground_elevation_msl"] or 6.0),
                    "lastAuditAt": last_audit_at,
                    "opnameProgress": opname_pct,
                    "rfVerifiedProgress": rf_verified_pct,
                    "summary": tr["summary"] or f"{tr['structure_type']} digital twin synced from {db_label} database.",
                    "splatPointCount": splat_point_count,
                    "assets": tower_assets,
                    "flightFrames": flight_frames,
                    "previews": previews,
                    "jobId": job_id,
                    "samMode": sam_mode,
                    "gsplatMode": gsplat_mode,
                    "downloadSplatPath": f"/api/jobs/{job_id}/cloud.splat" if job_id else None,
                    "downloadPlyPath": f"/api/jobs/{job_id}/cloud.ply" if job_id else None,
                }
            )
        return out
    finally:
        session.close()
