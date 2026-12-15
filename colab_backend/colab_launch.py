"""
Google Colab Launcher for Aero Tower FastAPI GPU Backend.
Starts uvicorn on port 8000 and opens a public HTTPS tunnel via cloudflared (no account needed)
or pyngrok (if NGROK_AUTHTOKEN is set).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    local_bin = os.path.abspath("cloudflared")
    if not os.path.exists(local_bin):
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        print("Downloading cloudflared for HTTPS tunnel...")
        urllib.request.urlretrieve(url, local_bin)
        os.chmod(local_bin, 0o755)
    return local_bin


def _stream_output(proc: subprocess.Popen[str], prefix: str) -> None:
    if proc.stdout is None:
        return
    try:
        for line in proc.stdout:
            text = line.rstrip()
            if text:
                print(f"[{prefix}] {text}", flush=True)
    except Exception:
        pass


def _wait_for_health(proc: subprocess.Popen[str], port: int, timeout_sec: float = 20.0) -> bool:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    return proc.poll() is None


def _print_env_summary() -> None:
    hf_set = bool(os.environ.get("HF_TOKEN", "").strip())
    sam_id = os.environ.get("SAM_MODEL_ID", "facebook/sam2.1-hiera-large")
    rustfs_ep = os.environ.get("RUSTFS_ENDPOINT", "").strip()
    db_path = os.environ.get("AEROTOWER_DB_PATH", "./aerotower_data/aerotower.db")
    print("------------------------------------------------------------")
    print(f" HF_TOKEN configured:  {'YES' if hf_set else 'NO (spatial 3DGS fallback active)'}")
    print(f" SAM_MODEL_ID:         {sam_id}")
    print(f" RustFS S3 Endpoint:   {rustfs_ep if rustfs_ep else 'NOT SET (local disk + SQLite only)'}")
    print(f" SQLite Database Path: {db_path}")
    print("------------------------------------------------------------", flush=True)


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    _print_env_summary()

    # Start FastAPI server in background and drain logs in daemon thread to prevent PIPE deadlock
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", str(port)],
        cwd=backend_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    threading.Thread(target=_stream_output, args=(server_proc, "uvicorn"), daemon=True).start()

    if not _wait_for_health(server_proc, port):
        print("FastAPI server exited early before becoming ready.", file=sys.stderr)
        sys.exit(1)

    ngrok_token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if ngrok_token:
        try:
            from pyngrok import ngrok  # type: ignore

            ngrok.set_auth_token(ngrok_token)
            tunnel = ngrok.connect(port, "http")
            print(f"\n[Aero Tower Colab Backend LIVE via ngrok]: {tunnel.public_url}")
            print(f"Health Check: {tunnel.public_url}/health\n", flush=True)
            server_proc.wait()
            return
        except Exception as exc:
            print(f"pyngrok failed ({exc}), falling back to cloudflared...")

    cf_bin = ensure_cloudflared()
    cf_proc = subprocess.Popen(
        [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        cwd=backend_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    public_url = None
    assert cf_proc.stdout is not None
    try:
        for line in cf_proc.stdout:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and not public_url:
                public_url = m.group(0)
                print("\n============================================================")
                print(f" Aero Tower Colab GPU Backend LIVE: {public_url}")
                print(f" Health Endpoint:                   {public_url}/health")
                print(f" Swagger Docs:                      {public_url}/docs")
                print(f" Fusion Endpoint:                   {public_url}/api/fusion/process")
                print(f" Persistent Jobs API:               {public_url}/api/jobs")
                print("============================================================\n", flush=True)
            elif "ERR" in line or "failed" in line.lower():
                print(f"[cloudflared] {line.rstrip()}", flush=True)
    except KeyboardInterrupt:
        print("Shutting down Aero Tower Colab Backend...")
    finally:
        for proc in (cf_proc, server_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
