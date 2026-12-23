"""
utils/start_ui.py
-----------------
Terminal bilmeyen kullanıcılar için tek tık yerel web arayüzü başlatıcısı.

Rastgele bir API anahtarı üretir, sunucuyu yalnızca 127.0.0.1 üzerinde boş bir
portta başlatır ve varsayılan tarayıcıda arayüzü açar (anahtar URL'de yer almaz).
"""

import argparse
import os
import secrets
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

HOST = "127.0.0.1"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return int(s.getsockname()[1])


def _wait_ready(port: int, timeout_sec: float = 60.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://{HOST}:{port}/api/v1/health", timeout=2):
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SahaLens yerel web arayüzünü başlatır.")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma.")
    parser.add_argument("--port", type=int, default=0, help="Port (varsayılan: boş bir port).")
    parser.add_argument(
        "--pitch-keypoint-source", choices=["yolo_pose", "rfdetr"], default=None,
        help="Saha modeli: 'yolo_pose' (eski) veya 'rfdetr' (v7); verilmezse config ayarı geçerlidir.",
    )
    args = parser.parse_args(argv)

    os.environ["FOOTBALL_API_KEY"] = secrets.token_urlsafe(32)
    os.environ["FOOTBALL_LOCAL_UI"] = "1"
    if args.pitch_keypoint_source:
        os.environ["FOOTBALL_PITCH_KEYPOINT_SOURCE"] = args.pitch_keypoint_source
    os.environ.setdefault(
        "YOLO_CONFIG_DIR", os.path.join(os.path.expanduser("~"), ".cache", "ultralytics_cfg")
    )

    import uvicorn

    port = args.port or find_free_port()
    server = uvicorn.Server(
        uvicorn.Config("api.app:app", host=HOST, port=port, log_level="warning")
    )
    url = f"http://{HOST}:{port}/"

    def _announce() -> None:
        if _wait_ready(port):
            print(f"SahaLens hazır: {url}", flush=True)
            print("Kapatmak için bu pencerede Ctrl+C'ye basın.", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
        else:
            print("Sunucu zamanında başlamadı.", flush=True)

    threading.Thread(target=_announce, daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    print("SahaLens kapatıldı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
