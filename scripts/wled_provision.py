#!/usr/bin/env python3
"""CLI helper to auto-discover WLED nodes (Dig2Go, Dig-Next-2, custom),
optimize them for low-jitter DDP streaming, save them to config/rig.yaml,
and optionally register them + push the VJ Scene Pack into LedFx.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prism_vj.config import HARDWARE_PROFILES, load_config, save_config
from prism_vj.ledfx import LedFxClient
from prism_vj.wled import WLEDClient


async def run(args: argparse.Namespace) -> int:
    cfg, cfg_path = load_config(args.config)
    wled = WLEDClient()

    print(f"Scanning network for WLED controllers (_wled._tcp.local., timeout={args.timeout}s)...")
    nodes = await wled.discover(timeout=args.timeout, extra_hosts=args.host or [])
    if not nodes:
        print("No WLED devices responded. Ensure your Dig2Go / Dig-Next-2 nodes are on the same 2.4 GHz network.")
        return 1

    print(f"Discovered {len(nodes)} WLED controller(s):")
    existing_by_host = {f.host: f for f in cfg.fixtures if not f.simulated}

    if args.replace_sim:
        cfg.fixtures = [f for f in cfg.fixtures if not f.simulated]

    for node in nodes:
        profile = HARDWARE_PROFILES.get(node.hardware_guess, {})
        max_ma = int(profile.get("max_ma", 3000)) if isinstance(profile.get("max_ma"), int) else None
        print(
            f"  - {node.name} @ {node.host} | {node.led_count} px | {node.hardware_guess} "
            f"| WLED {node.version} | RSSI {node.rssi}"
        )

        if args.optimize:
            ok_opt = await wled.optimize_streaming_config(node.host, max_ma=max_ma)
            ok_ddp = await wled.prepare_for_ddp(node.host)
            print(f"      DDP optimization (wifi.sleep=false, max_ma={max_ma}): {'OK' if (ok_opt or ok_ddp) else 'FAILED'}")

        if node.host not in existing_by_host:
            fx = wled.to_fixture_config(node, len(cfg.fixtures))
            cfg.fixtures.append(fx)
            existing_by_host[node.host] = fx

    saved_path = save_config(cfg, cfg_path)
    print(f"Saved {len(cfg.fixtures)} fixture(s) to {saved_path}")

    if args.sync_ledfx:
        ledfx = LedFxClient(base_url=args.ledfx_url or cfg.ledfx.base_url)
        info = await ledfx.get_info()
        if not info:
            print(f"LedFx not reachable at {ledfx.base_url}; skipping LedFx sync.")
        else:
            print(f"Connected to LedFx v{ledfx.version} at {ledfx.base_url}")
            sync_res = await ledfx.sync_fixtures(cfg.fixtures, refresh_rate=cfg.target_fps)
            print(f"  Synced to LedFx -> added: {sync_res['added']}, skipped: {sync_res['skipped']}")
            if args.push_scenes:
                pack_res = await ledfx.deploy_vj_scene_pack()
                print(f"  Deployed VJ Scene Pack -> {pack_res.get('deployed', [])}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover and provision WLED nodes for PRISM VJ + LedFx")
    parser.add_argument("--config", type=Path, default=None, help="Path to rig.yaml")
    parser.add_argument("--timeout", type=float, default=3.0, help="mDNS discovery timeout in seconds")
    parser.add_argument("--host", action="append", help="Additional WLED IP(s) to probe directly")
    parser.add_argument("--optimize", action="store_true", help="Disable WLED Wi-Fi sleep and set safe max current")
    parser.add_argument("--replace-sim", action="store_true", help="Remove simulated demo fixtures when real WLED nodes are found")
    parser.add_argument("--sync-ledfx", action="store_true", help="Register discovered fixtures into LedFx via REST API")
    parser.add_argument("--push-scenes", action="store_true", help="Deploy PRISM's 6 curated VJ scenes into LedFx")
    parser.add_argument("--ledfx-url", default=None, help="Override LedFx URL (default http://127.0.0.1:8888)")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
