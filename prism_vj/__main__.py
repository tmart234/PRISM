"""CLI entrypoint for PRISM VJ (`python -m prism_vj`, `prism-vj`, or `prism-vj --studio` on Mac)."""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from .config import load_config
from .server import create_app

MAC_CHROMIUM_APPS: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)


def _open_studio_window(url: str, *, prefer_app_window: bool = True) -> bool:
    """Open the PRISM Studio GUI (chromeless desktop window on macOS if Chromium/Chrome is installed)."""
    if prefer_app_window and sys.platform == "darwin":
        for binary in MAC_CHROMIUM_APPS:
            if os.path.isfile(binary):
                try:
                    subprocess.Popen(
                        [binary, f"--app={url}", "--window-size=1360,880"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return True
                except OSError:
                    continue
    return webbrowser.open(url)


def _launch_gui_when_ready(host: str, port: int, *, prefer_app_window: bool = True) -> None:
    """Wait briefly for Uvicorn to bind, then open the PRISM Studio GUI."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{connect_host}:{port}"
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.15)
    _open_studio_window(url, prefer_app_window=prefer_app_window)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="prism-vj",
        description="PRISM VJ v3 — Open-Source ELM Pixel Mapper, xLights Deck & Real-Time AI Lighting Console",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from config, 0.0.0.0; 127.0.0.1 in --studio)")
    parser.add_argument("--port", type=int, default=None, help="HTTP/WebSocket port (default 8080)")
    parser.add_argument("--config", type=Path, default=None, help="Path to rig YAML config")
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Mac/Desktop Studio mode: bind locally and open PRISM's visual layout, simulator & Radxa push GUI window",
    )
    parser.add_argument("--open", action="store_true", help="Automatically open the PRISM web GUI on launch")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open a browser window (even with --studio)")
    parser.add_argument("--browser", action="store_true", help="Open in a normal browser tab instead of desktop --app window")
    parser.add_argument("--no-osc", action="store_true", help="Disable built-in UDP OSC server")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg, _ = load_config(args.config)
    if args.host is not None:
        host = args.host
    elif args.studio:
        host = "127.0.0.1"
    else:
        host = cfg.host
    port = args.port or cfg.port

    should_open = (args.studio or args.open) and not args.no_open
    if should_open:
        connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
        logging.getLogger(__name__).info(
            "PRISM Desktop Studio launching GUI at http://%s:%d (Layout · 60 FPS Simulator · xLights · Push to Radxa)",
            connect_host,
            port,
        )
        t = threading.Thread(
            target=_launch_gui_when_ready,
            args=(host, port),
            kwargs={"prefer_app_window": not args.browser},
            daemon=True,
        )
        t.start()

    app = create_app(config_path=args.config, enable_osc=not args.no_osc)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level, ws="wsproto")


if __name__ == "__main__":
    main()
