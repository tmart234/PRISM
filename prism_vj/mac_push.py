"""Mac -> Radxa Zero 3W / Pi 5 direct deployment CLI & async helpers (`prism-push`).

Supports pushing directly from a Mac workstation to a headless Radxa Zero 3W:
1. Live running Mac Studio session (`--from-studio http://127.0.0.1:8080`)
2. Exported `.prism.json` show bundle (`--bundle stage.prism.json`)
3. xLights Show Directory (`--xlights-dir ~/Documents/xLightsShow` -> pushes `xlights_networks.xml`
   + `xlights_rgbeffects.xml` + optional `.fseq` sequence files!)
4. Individual `.fseq` sequence files (`--fseq drop.fseq --play`)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any

import httpx

from .bundle import push_show_bundle


def normalize_base_url(url: str) -> str:
    base = url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    return base


async def push_bundle_file(
    bundle_path: Path,
    target_url: str,
    *,
    convert_sim_to_live: bool = True,
    timeout: float = 20.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Load a `.prism.json` show bundle from disk and push it to a target Radxa/Pi."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    return await push_show_bundle(
        target_url,
        bundle,
        convert_sim_to_live=convert_sim_to_live,
        timeout=timeout,
        transport=transport,
    )


async def push_from_studio(
    studio_url: str,
    target_url: str,
    *,
    convert_sim_to_live: bool = True,
    include_backdrop: bool = True,
    include_media: bool = True,
    include_fseq: bool = True,
    timeout: float = 20.0,
    studio_transport: httpx.AsyncBaseTransport | None = None,
    target_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Export the live show from a Mac Studio PRISM instance and deploy it to the target Radxa."""
    s_base = normalize_base_url(studio_url)
    s_kwargs: dict[str, Any] = {"timeout": timeout}
    if studio_transport is not None:
        s_kwargs["transport"] = studio_transport

    async with httpx.AsyncClient(**s_kwargs) as client:
        resp = await client.get(
            f"{s_base}/api/show/export",
            params={
                "convert_sim_to_live": str(convert_sim_to_live).lower(),
                "include_backdrop": str(include_backdrop).lower(),
                "include_media": str(include_media).lower(),
                "include_fseq": str(include_fseq).lower(),
            },
        )
        resp.raise_for_status()
        bundle = resp.json()

    return await push_show_bundle(
        target_url,
        bundle,
        convert_sim_to_live=convert_sim_to_live,
        timeout=timeout,
        transport=target_transport,
    )


async def push_fseq_files(
    fseq_paths: list[Path],
    target_url: str,
    *,
    auto_play: bool = False,
    timeout: float = 30.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Upload one or more `.fseq` files directly to a PRISM engine (Radxa or local Mac Studio)."""
    base = normalize_base_url(target_url)
    kwargs: dict[str, Any] = {"timeout": timeout}
    if transport is not None:
        kwargs["transport"] = transport

    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(**kwargs) as client:
        for idx, fp in enumerate(fseq_paths):
            raw = fp.read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            play_this = auto_play and (idx == len(fseq_paths) - 1)
            resp = await client.post(
                f"{base}/api/xlights/sequences",
                json={
                    "name": fp.stem,
                    "data_b64": b64,
                    "auto_play": play_this,
                },
            )
            resp.raise_for_status()
            results.append(resp.json())
    return results


async def push_xlights_folder(
    xlights_dir: Path | None,
    target_url: str,
    *,
    rgbeffects_path: Path | None = None,
    networks_path: Path | None = None,
    fseq_paths: list[Path] | None = None,
    include_all_fseq: bool = False,
    replace_existing: bool = True,
    simulated: bool = False,
    auto_play: bool = False,
    timeout: float = 30.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Push an xLights layout (`xlights_rgbeffects.xml` + optional `xlights_networks.xml`) and `.fseq` files."""
    rgb_file = rgbeffects_path or (xlights_dir / "xlights_rgbeffects.xml" if xlights_dir else None)
    net_file = networks_path or (xlights_dir / "xlights_networks.xml" if xlights_dir else None)

    layout_res: dict[str, Any] | None = None
    if rgb_file is not None and rgb_file.is_file():
        rgb_xml = rgb_file.read_text(encoding="utf-8")
        net_xml = net_file.read_text(encoding="utf-8") if (net_file is not None and net_file.is_file()) else None

        base = normalize_base_url(target_url)
        kwargs: dict[str, Any] = {"timeout": timeout}
        if transport is not None:
            kwargs["transport"] = transport
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.post(
                f"{base}/api/xlights/import-layout",
                json={
                    "rgbeffects_xml": rgb_xml,
                    "networks_xml": net_xml,
                    "replace_existing": replace_existing,
                    "simulated": simulated,
                },
            )
            resp.raise_for_status()
            layout_res = resp.json()
    elif xlights_dir is not None and rgb_file is not None:
        raise FileNotFoundError(f"Could not find xlights_rgbeffects.xml at {rgb_file}")

    all_fseqs: list[Path] = list(fseq_paths or [])
    if include_all_fseq and xlights_dir is not None and xlights_dir.is_dir():
        for p in sorted(xlights_dir.glob("*.fseq")):
            if p not in all_fseqs:
                all_fseqs.append(p)

    fseq_results: list[dict[str, Any]] = []
    if all_fseqs:
        fseq_results = await push_fseq_files(
            all_fseqs,
            target_url,
            auto_play=auto_play,
            timeout=timeout,
            transport=transport,
        )

    if layout_res is None and not fseq_results:
        raise ValueError("Nothing to push: provide --xlights-dir, --rgbeffects, or --fseq")

    return {
        "status": "ok",
        "target_url": normalize_base_url(target_url),
        "layout": layout_res,
        "sequences": fseq_results,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prism-push",
        description="Push PRISM Show Bundles, Mac Studio sessions, or xLights layouts & .fseq sequences to Radxa Zero 3W / Pi 5",
    )
    p.add_argument(
        "--target",
        "-t",
        default="http://prism-vj.local:8080",
        help="Target Radxa/Pi PRISM URL (default: http://prism-vj.local:8080 or http://192.168.4.1:8080)",
    )
    p.add_argument(
        "--from-studio",
        metavar="URL",
        default=None,
        help="Pull current show from running local Mac Studio (e.g. http://127.0.0.1:8080) and push to --target",
    )
    p.add_argument("--bundle", type=Path, default=None, help="Path to exported .prism.json show bundle")
    p.add_argument(
        "--xlights-dir",
        type=Path,
        default=None,
        help="Path to xLights Show Directory containing xlights_rgbeffects.xml & xlights_networks.xml",
    )
    p.add_argument("--rgbeffects", type=Path, default=None, help="Explicit path to xlights_rgbeffects.xml")
    p.add_argument("--networks", type=Path, default=None, help="Explicit path to xlights_networks.xml")
    p.add_argument("--fseq", type=Path, action="append", default=[], help="Path to .fseq sequence file (repeatable)")
    p.add_argument("--all-fseq", action="store_true", help="Also push every *.fseq inside --xlights-dir")
    p.add_argument("--play", action="store_true", help="Immediately start playing the pushed .fseq sequence on target")
    p.add_argument("--merge", action="store_true", help="Merge xLights models into existing rig instead of replacing")
    p.add_argument(
        "--keep-sim",
        action="store_true",
        help="Keep simulated preview flag instead of converting controllers/props to live IP on target",
    )
    p.add_argument("--timeout", type=float, default=25.0, help="HTTP timeout in seconds (default 25)")
    return p


async def _run_cli(args: argparse.Namespace) -> dict[str, Any]:
    convert_live = not args.keep_sim

    if args.bundle:
        return await push_bundle_file(
            args.bundle,
            args.target,
            convert_sim_to_live=convert_live,
            timeout=args.timeout,
        )

    if args.from_studio:
        return await push_from_studio(
            args.from_studio,
            args.target,
            convert_sim_to_live=convert_live,
            timeout=args.timeout,
        )

    if args.xlights_dir or args.rgbeffects or args.fseq:
        return await push_xlights_folder(
            args.xlights_dir,
            args.target,
            rgbeffects_path=args.rgbeffects,
            networks_path=args.networks,
            fseq_paths=args.fseq,
            include_all_fseq=args.all_fseq,
            replace_existing=not args.merge,
            simulated=args.keep_sim,
            auto_play=args.play,
            timeout=args.timeout,
        )

    # Default ergonomic behavior: push from local Mac Studio at 127.0.0.1:8080!
    return await push_from_studio(
        "http://127.0.0.1:8080",
        args.target,
        convert_sim_to_live=convert_live,
        timeout=args.timeout,
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        res = asyncio.run(_run_cli(args))
    except Exception as exc:
        print(f"ERROR: Push to {args.target} failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
