"""
Aero Tower Colab Backend — Structured Logging & Per-Job Diagnostic Ring Buffer.
Captures timestamped logs to console, rotating disk log file, and bounded per-job
ring buffers for live troubleshooting of 3DGS, gsplat CUDA, SAM 3.1, OpenCV, and RustFS.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
from collections import OrderedDict, deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

_JOB_ID_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "aerotower_job_id", default=None
)

_LOG_LOCK = threading.Lock()
_GLOBAL_LOG_BUFFER: Deque[Dict[str, Any]] = deque(maxlen=400)
_JOB_LOG_BUFFERS: "OrderedDict[str, Deque[Dict[str, Any]]]" = OrderedDict()
_MAX_TRACKED_JOBS = 40
_MAX_PER_JOB_LOGS = 180
_INITIALIZED = False
_LOG_FILE_PATH: Optional[str] = None


def set_log_job_id(job_id: Optional[str]) -> contextvars.Token[Optional[str]]:
    return _JOB_ID_CTX.set(job_id)


def reset_log_job_id(token: contextvars.Token[Optional[str]]) -> None:
    _JOB_ID_CTX.reset(token)


def get_current_log_job_id() -> Optional[str]:
    return _JOB_ID_CTX.get()


class _RingBufferHandler(logging.Handler):
    """Stores structured log entries in global & per-job in-memory ring buffers."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            job_id = getattr(record, "job_id", None) or _JOB_ID_CTX.get()
            msg = record.getMessage()
            if record.exc_info:
                formatter = self.formatter or logging.Formatter()
                exc_text = formatter.formatException(record.exc_info)
                if exc_text:
                    msg = f"{msg}\n{exc_text}"

            entry: Dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "module": record.module,
                "func": record.funcName,
                "line": record.lineno,
                "jobId": job_id,
                "message": msg,
            }
            with _LOG_LOCK:
                _GLOBAL_LOG_BUFFER.append(entry)
                if job_id:
                    buf = _JOB_LOG_BUFFERS.get(job_id)
                    if buf is None:
                        buf = deque(maxlen=_MAX_PER_JOB_LOGS)
                        _JOB_LOG_BUFFERS[job_id] = buf
                        while len(_JOB_LOG_BUFFERS) > _MAX_TRACKED_JOBS:
                            _JOB_LOG_BUFFERS.popitem(last=False)
                    buf.append(entry)
        except Exception:
            self.handleError(record)


class _JobContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "job_id", None):
            record.job_id = _JOB_ID_CTX.get() or "-"
        return True


def configure_logging(level_name: Optional[str] = None) -> logging.Logger:
    """Initializes the shared `aerotower` logger hierarchy once (idempotent)."""
    global _INITIALIZED, _LOG_FILE_PATH

    root_logger = logging.getLogger("aerotower")
    if _INITIALIZED:
        return root_logger

    resolved_level_name = (level_name or os.environ.get("AEROTOWER_LOG_LEVEL", "INFO")).upper().strip()
    level = getattr(logging, resolved_level_name, logging.INFO)
    root_logger.setLevel(level)
    root_logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | job=%(job_id)s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    job_filter = _JobContextFilter()

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(fmt)
    stream_handler.addFilter(job_filter)
    root_logger.addHandler(stream_handler)

    ring_handler = _RingBufferHandler()
    ring_handler.setLevel(level)
    ring_handler.setFormatter(fmt)
    ring_handler.addFilter(job_filter)
    root_logger.addHandler(ring_handler)

    data_dir = Path(os.environ.get("AEROTOWER_DATA_DIR", "./aerotower_data")).resolve()
    log_dir = data_dir / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "aerotower_colab.log"
        file_handler = RotatingFileHandler(
            str(log_path),
            maxBytes=4 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        file_handler.addFilter(job_filter)
        root_logger.addHandler(file_handler)
        _LOG_FILE_PATH = str(log_path)
    except Exception as exc:
        root_logger.warning("Could not attach rotating file log handler in %s: %s", log_dir, exc)

    _INITIALIZED = True
    return root_logger


def get_logger(name: str = "aerotower") -> logging.Logger:
    configure_logging()
    if name == "aerotower" or name.startswith("aerotower."):
        return logging.getLogger(name)
    return logging.getLogger(f"aerotower.{name}")


def get_recent_logs(job_id: Optional[str] = None, limit: int = 120) -> List[Dict[str, Any]]:
    bounded = max(1, min(400, int(limit)))
    with _LOG_LOCK:
        if job_id:
            buf = _JOB_LOG_BUFFERS.get(job_id)
            if not buf:
                return []
            items = list(buf)
        else:
            items = list(_GLOBAL_LOG_BUFFER)
    return items[-bounded:]


def get_log_file_path() -> Optional[str]:
    return _LOG_FILE_PATH
