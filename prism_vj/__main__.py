"""CLI entrypoint for PRISM VJ (`python -m prism_vj` or `prism-vj`)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from .config import load_config
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="prism-vj",
        description="PRISM VJ — Mobile IP-Streaming WLED & LedFx Visual Console",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from config, 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="HTTP/WebSocket port (default 8080)")
    parser.add_argument("--config", type=Path, default=None, help="Path to rig YAML config")
    parser.add_argument("--no-osc", action="store_true", help="Disable built-in UDP OSC server")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg, _ = load_config(args.config)
    host = args.host or cfg.host
    port = args.port or cfg.port
    app = create_app(config_path=args.config, enable_osc=not args.no_osc)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level, ws="wsproto")


if __name__ == "__main__":
    main()
