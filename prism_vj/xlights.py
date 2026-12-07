"""Open-source xLights integration: XML Layout/Network Import & Export + Native FSEQ v1/v2 Player.

Enables seamless bidirectional interop with xLights (no FPP or proprietary plugins required):
- Import ``xlights_networks.xml`` (DDP, E1.31/sACN, Art-Net, Null — modern & legacy formats)
  and ``xlights_rgbeffects.xml`` (Single Line, Arches, Circle, Matrix, Poly Line, Tree, Star, Custom)
  into PRISM's 3D ELM stage and QuinLED controller patches.
- Export any PRISM rig back to valid ``xlights_networks.xml`` + ``xlights_rgbeffects.xml``.
- Parse and play xLights ``.fseq`` v1 & v2 sequence files (uncompressed, zlib, and optional zstd,
  including sparse channel ranges) natively inside PRISM's 60 FPS loop — previewing live on Mac
  and streaming directly to QuinLED/WLED controllers on Radxa Zero 3W / Raspberry Pi 5, with
  optional ELM blend-mode crossfading against PRISM's real-time AI layers.
"""

from __future__ import annotations

import base64
import math
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from typing import Any
from xml.dom import minidom

import numpy as np

from .config import (
    BlendMode,
    ControllerConfig,
    FixtureConfig,
    FixtureRole,
    FixtureShape,
    HardwareKind,
    PixelFormat,
    ProtocolKind,
    infer_hardware_kind,
    pixel_format_bpp,
)
from .effects import blend_rgb
from .wled import slugify_id


def _infer_hardware(name: str, description: str, led_count: int) -> HardwareKind:
    return infer_hardware_kind(name, led_count=led_count, description=description, fallback_by_leds=True)


_bytes_per_pixel = pixel_format_bpp


def _float_attr(elem: ET.Element, key: str, default: float = 0.0) -> float:
    raw = elem.attrib.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_attr(elem: ET.Element, key: str, default: int = 0) -> int:
    raw = elem.attrib.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _parse_xlights_protocol(raw: str) -> tuple[ProtocolKind, bool]:
    """Map xLights Protocol/NetworkType string to `(prism_protocol, is_null)`."""
    low = (raw or "").strip().lower().replace(".", "").replace("-", "").replace(" ", "")
    if low == "null":
        return "ddp", True
    if low in ("e131", "sacn"):
        return "sacn", False
    if low in ("artnet", "artnet4"):
        return "artnet", False
    return "ddp", False


@dataclass
class XlightsControllerSpan:
    controller: ControllerConfig
    xlights_name: str
    xlights_id: str | None
    start_channel: int  # 1-indexed inclusive
    channel_count: int

    @property
    def end_channel(self) -> int:
        return self.start_channel + max(1, self.channel_count) - 1


@dataclass
class XlightsNetworkMap:
    controllers: list[ControllerConfig] = field(default_factory=list)
    spans: list[XlightsControllerSpan] = field(default_factory=list)
    # 1-indexed start channel lookup by lowercased controller name, prism id, or xLights numeric Id
    by_key: dict[str, XlightsControllerSpan] = field(default_factory=dict)
    # universe number -> (1-indexed start_channel, channel_count, span)
    by_universe: dict[int, tuple[int, int, XlightsControllerSpan]] = field(default_factory=dict)

    def find_by_channel(self, abs_channel: int) -> XlightsControllerSpan | None:
        for span in self.spans:
            if span.start_channel <= abs_channel <= span.end_channel:
                return span
        return None


def parse_xlights_networks(xml_text: str, *, simulated: bool = False) -> XlightsNetworkMap:
    """Parse ``xlights_networks.xml`` (modern ``<Controller>`` and legacy ``<network>`` formats)."""
    root = ET.fromstring(xml_text.strip())
    net_map = XlightsNetworkMap()
    running_ch = 1
    used_ids: set[str] = set()

    def _unique_ctrl_id(base_name: str, idx: int) -> str:
        cid = "ctrl-" + slugify_id(base_name, fallback=f"xlights-{idx}")
        if cid not in used_ids:
            used_ids.add(cid)
            return cid
        suffix = 2
        while f"{cid}-{suffix}" in used_ids:
            suffix += 1
        out = f"{cid}-{suffix}"
        used_ids.add(out)
        return out

    controller_elems = root.findall("Controller")
    if controller_elems:
        for idx, celem in enumerate(controller_elems, start=1):
            name = (celem.attrib.get("Name") or celem.attrib.get("Description") or f"Controller {idx}").strip()
            desc = (celem.attrib.get("Description") or "").strip()
            xl_id = celem.attrib.get("Id")
            active_state = (celem.attrib.get("ActiveState") or "Active").strip().lower()
            proto_raw = celem.attrib.get("Protocol") or ""
            ip = (celem.attrib.get("IP") or "").strip()

            net_children = celem.findall("network")
            if not proto_raw and net_children:
                proto_raw = net_children[0].attrib.get("NetworkType", "DDP")
            protocol, is_null = _parse_xlights_protocol(proto_raw)

            total_channels = 0
            universes: list[tuple[int, int, int]] = []  # (universe, start_ch, ch_count)
            multicast = False
            ctrl_start = running_ch

            if net_children:
                for ne in net_children:
                    net_ip = (ne.attrib.get("ComPort") or "").strip()
                    if net_ip.upper() == "MULTICAST":
                        multicast = True
                    elif not ip and net_ip:
                        ip = net_ip
                    ch_cnt = _int_attr(ne, "MaxChannels", 0) or _int_attr(ne, "Channels", 0)
                    if ch_cnt <= 0:
                        ch_cnt = 510 if protocol in ("sacn", "artnet") else 432
                    uni = _int_attr(ne, "BaudRate", 1)
                    universes.append((uni, running_ch, ch_cnt))
                    running_ch += ch_cnt
                    total_channels += ch_cnt
            else:
                ch_cnt = _int_attr(celem, "Channels", 0) or _int_attr(celem, "MaxChannels", 0) or 432
                total_channels = ch_cnt
                running_ch += ch_cnt

            if not ip or ip.upper() == "MULTICAST":
                if ip.upper() == "MULTICAST":
                    multicast = True
                ip = "127.0.0.1"

            led_count = max(1, min(16384, math.ceil(total_channels / 3)))
            start_universe = min((u[0] for u in universes), default=1)
            if protocol == "sacn":
                start_universe = max(1, start_universe)

            ctrl = ControllerConfig(
                id=_unique_ctrl_id(name, idx),
                name=name[:64],
                host=ip,
                protocol=protocol,
                hardware=_infer_hardware(name, desc, led_count),
                led_count=led_count,
                pixel_format="rgb",
                start_universe=max(0, start_universe),
                sacn_multicast=multicast,
                suppress_duplicates=celem.attrib.get("SuppressDuplicates", "0") == "1",
                enabled=active_state != "inactive",
                simulated=simulated or is_null,
            )
            span = XlightsControllerSpan(
                controller=ctrl,
                xlights_name=name,
                xlights_id=xl_id,
                start_channel=ctrl_start,
                channel_count=total_channels,
            )
            net_map.controllers.append(ctrl)
            net_map.spans.append(span)
            net_map.by_key[ctrl.id.lower()] = span
            net_map.by_key[name.lower()] = span
            if xl_id:
                net_map.by_key[str(xl_id).strip().lower()] = span
            for uni, u_start, u_cnt in universes:
                if uni not in net_map.by_universe:
                    net_map.by_universe[uni] = (u_start, u_cnt, span)
    else:
        # Legacy flat <Networks><network .../></Networks> format: group adjacent same-host entries
        grouped: list[dict[str, Any]] = []
        for idx, ne in enumerate(root.findall("network"), start=1):
            proto_raw = ne.attrib.get("NetworkType", "DDP")
            protocol, is_null = _parse_xlights_protocol(proto_raw)
            raw_host = (ne.attrib.get("ComPort") or "").strip()
            multicast = raw_host.upper() == "MULTICAST"
            host = "127.0.0.1" if (not raw_host or multicast) else raw_host
            ch_cnt = _int_attr(ne, "MaxChannels", 0) or _int_attr(ne, "Channels", 0) or (510 if protocol != "ddp" else 432)
            uni = _int_attr(ne, "BaudRate", 1)
            desc = (ne.attrib.get("Description") or "").strip()
            name = desc or f"{protocol.upper()} {host}"
            enabled = ne.attrib.get("Enabled", "Yes").strip().lower() not in ("no", "0", "false")

            if (
                grouped
                and grouped[-1]["host"] == host
                and grouped[-1]["protocol"] == protocol
                and grouped[-1]["is_null"] == is_null
                and protocol in ("sacn", "artnet")
            ):
                g = grouped[-1]
                g["universes"].append((uni, running_ch, ch_cnt))
                g["total_channels"] += ch_cnt
            else:
                grouped.append(
                    {
                        "idx": idx,
                        "name": name,
                        "desc": desc,
                        "host": host,
                        "protocol": protocol,
                        "is_null": is_null,
                        "multicast": multicast,
                        "enabled": enabled,
                        "start_channel": running_ch,
                        "total_channels": ch_cnt,
                        "universes": [(uni, running_ch, ch_cnt)],
                    }
                )
            running_ch += ch_cnt

        for g in grouped:
            led_count = max(1, min(16384, math.ceil(g["total_channels"] / 3)))
            start_uni = min((u[0] for u in g["universes"]), default=1)
            ctrl = ControllerConfig(
                id=_unique_ctrl_id(g["name"], g["idx"]),
                name=g["name"][:64],
                host=g["host"],
                protocol=g["protocol"],
                hardware=_infer_hardware(g["name"], g["desc"], led_count),
                led_count=led_count,
                pixel_format="rgb",
                start_universe=max(1 if g["protocol"] == "sacn" else 0, start_uni),
                sacn_multicast=g["multicast"],
                enabled=g["enabled"],
                simulated=simulated or g["is_null"],
            )
            span = XlightsControllerSpan(
                controller=ctrl,
                xlights_name=g["name"],
                xlights_id=str(g["idx"]),
                start_channel=g["start_channel"],
                channel_count=g["total_channels"],
            )
            net_map.controllers.append(ctrl)
            net_map.spans.append(span)
            net_map.by_key[ctrl.id.lower()] = span
            net_map.by_key[g["name"].lower()] = span
            net_map.by_key[str(g["idx"])] = span
            for uni, u_start, u_cnt in g["universes"]:
                if uni not in net_map.by_universe:
                    net_map.by_universe[uni] = (u_start, u_cnt, span)

    return net_map


def _parse_custom_model_points(custom_csv: str) -> list[tuple[float, float, float]]:
    """Decode xLights ``CustomModel`` CSV grid (``1,2,3;6,5,4``) into ordered `(x, y, z)` points."""
    if not custom_csv.strip():
        return []
    layers = custom_csv.split("|")
    node_coords: dict[int, tuple[float, float, float]] = {}
    max_r = 1
    max_c = 1
    num_layers = max(1, len(layers))
    for l_idx, layer_str in enumerate(layers):
        rows = layer_str.split(";")
        max_r = max(max_r, len(rows))
        for r_idx, row in enumerate(rows):
            cols = row.split(",")
            max_c = max(max_c, len(cols))
            for c_idx, cell in enumerate(cols):
                cell = cell.strip()
                if not cell:
                    continue
                try:
                    node_id = int(cell)
                except ValueError:
                    continue
                if node_id >= 1 and node_id not in node_coords:
                    node_coords[node_id] = (float(c_idx), float(-r_idx), float(l_idx))

    if not node_coords:
        return []
    max_node = max(node_coords.keys())
    cx = (max_c - 1) / 2.0
    cy = -(max_r - 1) / 2.0
    cz = (num_layers - 1) / 2.0
    span = max(1.0, float(max(max_c - 1, max_r - 1)))

    pts: list[tuple[float, float, float]] = []
    last_pt = (0.0, 0.0, 0.0)
    for nid in range(1, max_node + 1):
        if nid in node_coords:
            x, y, z = node_coords[nid]
            last_pt = ((x - cx) / span, (y - cy) / span, (z - cz) / max(1.0, span))
        pts.append(last_pt)
    return pts


def _parse_string_pixel_format(string_type: str) -> tuple[PixelFormat, int]:
    st = (string_type or "").lower()
    if "rgbw" in st or "wrgb" in st:
        return ("grbw" if "grbw" in st else "rgbw"), 4
    if "grb" in st:
        return "grb", 3
    if "bgr" in st:
        return "bgr", 3
    return "rgb", 3


def _infer_role(shape: FixtureShape, x: float, y: float) -> FixtureRole:
    if shape == "ring":
        return "halo"
    if shape == "arc" or y >= 0.42:
        return "overhead"
    if x <= -0.35:
        return "left"
    if x >= 0.35:
        return "right"
    return "center"


@dataclass
class _RawModelSpec:
    name: str
    display_as: str
    shape: FixtureShape
    led_count: int
    pixel_format: PixelFormat
    bpp: int
    start_channel_expr: str
    controller_hint: str
    wx: float
    wy: float
    wz: float
    sx: float
    sy: float
    sz: float
    rotate_z: float
    reverse: bool
    matrix_w: int = 0
    matrix_h: int = 0
    serpentine: bool = True
    world_points: list[tuple[float, float, float]] = field(default_factory=list)
    resolved_start_ch: int | None = None

    @property
    def total_channels(self) -> int:
        return max(1, self.led_count) * self.bpp


def _resolve_start_channel(
    expr: str,
    net_map: XlightsNetworkMap | None,
    resolved_models: dict[str, tuple[int, int]],  # lower(name) -> (start_ch, total_channels)
) -> int | None:
    s = (expr or "").strip()
    if not s:
        return None

    # Pure integer
    if s.isdigit():
        return max(1, int(s))

    # Controller-relative: !ControllerName:channel or !Id:channel
    if s.startswith("!"):
        body = s[1:]
        if ":" in body:
            cname, ch_str = body.rsplit(":", 1)
            ch = int(ch_str) if ch_str.strip().isdigit() else 1
        else:
            cname, ch = body, 1
        if net_map:
            span = net_map.by_key.get(cname.strip().lower())
            if span:
                return span.start_channel + max(0, ch - 1)
        return None

    # Universe-relative: #uni:ch or #ip:uni:ch
    if s.startswith("#"):
        parts = s[1:].split(":")
        try:
            if len(parts) == 2:
                uni, ch = int(parts[0]), int(parts[1])
            elif len(parts) >= 3:
                uni, ch = int(parts[-2]), int(parts[-1])
            else:
                return None
        except ValueError:
            return None
        if net_map and uni in net_map.by_universe:
            u_start, _, _ = net_map.by_universe[uni]
            return u_start + max(0, ch - 1)
        return max(1, (uni - 1) * 510 + ch)

    # Model-chained end: >ModelName:ch
    if s.startswith(">"):
        body = s[1:]
        if ":" in body:
            mname, ch_str = body.rsplit(":", 1)
            ch = int(ch_str) if ch_str.strip().isdigit() else 1
        else:
            mname, ch = body, 1
        ref = resolved_models.get(mname.strip().lower())
        if ref is not None:
            ref_start, ref_cnt = ref
            return ref_start + ref_cnt + max(0, ch - 1)
        return None

    # Model-chained start: <ModelName:ch
    if s.startswith("<"):
        body = s[1:]
        if ":" in body:
            mname, ch_str = body.rsplit(":", 1)
            ch = int(ch_str) if ch_str.strip().isdigit() else 1
        else:
            mname, ch = body, 1
        ref = resolved_models.get(mname.strip().lower())
        if ref is not None:
            ref_start, _ = ref
            return ref_start + max(0, ch - 1)
        return None

    # Fallback: extract first integer if formatted oddly
    m = re.search(r"\d+", s)
    return max(1, int(m.group(0))) if m else None


def parse_xlights_rgbeffects(
    xml_text: str,
    *,
    network_map: XlightsNetworkMap | None = None,
    simulated: bool = False,
) -> list[FixtureConfig]:
    """Parse ``xlights_rgbeffects.xml`` models into spatially normalized PRISM ``FixtureConfig`` objects."""
    root = ET.fromstring(xml_text.strip())
    models_node = root.find("models")
    model_elems = models_node.findall("model") if models_node is not None else root.findall(".//model")
    if not model_elems:
        return []

    raw_specs: list[_RawModelSpec] = []
    for idx, me in enumerate(model_elems, start=1):
        name = (me.attrib.get("name") or f"Model {idx}").strip()
        display_as = (me.attrib.get("DisplayAs") or "Single Line").strip()
        da_low = display_as.lower()
        p1 = max(1, _int_attr(me, "parm1", 1))
        p2 = max(1, _int_attr(me, "parm2", 50))
        p3 = max(1, _int_attr(me, "parm3", 1))
        pix_fmt, bpp = _parse_string_pixel_format(me.attrib.get("StringType", "RGB Nodes"))
        reverse = (me.attrib.get("Dir") or "L").strip().upper() == "R"
        start_expr = (me.attrib.get("StartChannel") or "").strip()
        ctrl_hint = (me.attrib.get("Controller") or "").strip()

        # Coordinates: prefer WorldPosX/Y/Z, fall back to X1/Y1/X2/Y2
        if "WorldPosX" in me.attrib or "WorldPosY" in me.attrib:
            wx = _float_attr(me, "WorldPosX", 0.0)
            wy = _float_attr(me, "WorldPosY", 0.0)
            wz = _float_attr(me, "WorldPosZ", 0.0)
            sx = abs(_float_attr(me, "ScaleX", 100.0)) or 100.0
            sy = abs(_float_attr(me, "ScaleY", 100.0)) or 100.0
            sz = abs(_float_attr(me, "ScaleZ", 1.0)) or 1.0
            rot_z = _float_attr(me, "RotateZ", 0.0)
        elif "X1" in me.attrib and "X2" in me.attrib:
            x1, y1 = _float_attr(me, "X1", 0.0), _float_attr(me, "Y1", 0.0)
            x2, y2 = _float_attr(me, "X2", 100.0), _float_attr(me, "Y2", 0.0)
            wx, wy, wz = (x1 + x2) / 2.0, (y1 + y2) / 2.0, 0.0
            sx = max(1.0, math.hypot(x2 - x1, y2 - y1))
            sy = sx * 0.25
            sz = 1.0
            rot_z = math.degrees(math.atan2(y2 - y1, x2 - x1))
        else:
            wx = (idx - 1) * 120.0
            wy = 0.0
            wz = 0.0
            sx, sy, sz = 100.0, 100.0, 1.0
            rot_z = 0.0

        shape: FixtureShape = "bar"
        led_count = p1 * p2
        mat_w, mat_h = 0, 0
        serp = True
        world_points: list[tuple[float, float, float]] = []

        if "poly line" in da_low or "polyline" in da_low:
            shape = "polyline"
            segs = [int(x) for x in (me.attrib.get("SegsList") or "").split(",") if x.strip().isdigit()]
            led_count = sum(segs) if segs else max(2, p2)
            pd_raw = [x.strip() for x in (me.attrib.get("PointData") or "").split(",") if x.strip()]
            floats: list[float] = []
            for tok in pd_raw:
                try:
                    floats.append(float(tok))
                except ValueError:
                    pass
            if len(floats) >= 6:
                for k in range(0, len(floats) - 2, 3):
                    px = wx + floats[k] * sx
                    py = wy + floats[k + 1] * sy
                    pz = wz + floats[k + 2] * sz
                    world_points.append((px, py, pz))
            if len(world_points) < 2:
                world_points = [(wx - sx * 0.5, wy, wz), (wx + sx * 0.5, wy, wz)]
        elif "matrix" in da_low:
            shape = "matrix"
            is_vert = "vert" in da_low
            if is_vert:
                mat_w = max(1, p1 * p3)
                mat_h = max(1, p2 // max(1, p3))
            else:
                mat_h = max(1, p1 * p3)
                mat_w = max(1, p2 // max(1, p3))
            led_count = max(1, mat_w * mat_h)
            serp = p3 >= 1
        elif "arch" in da_low:
            shape = "arc"
            led_count = max(1, p1 * p2)
        elif "circle" in da_low or "star" in da_low or "spinner" in da_low or "wreath" in da_low:
            shape = "ring"
            led_count = max(1, p1 * p2)
        elif "tree" in da_low:
            shape = "matrix" if p1 >= 3 else "column"
            if shape == "matrix":
                mat_w = max(1, p1 * p3)
                mat_h = max(1, p2 // max(1, p3))
                led_count = max(1, mat_w * mat_h)
            else:
                led_count = max(1, p1 * p2)
        elif "custom" in da_low:
            custom_csv = me.attrib.get("CustomModel") or ""
            rel_pts = _parse_custom_model_points(custom_csv)
            if rel_pts:
                shape = "custom"
                led_count = len(rel_pts)
                world_points = [(wx + rx * sx, wy + ry * sy, wz + rz * sz) for (rx, ry, rz) in rel_pts]
            else:
                shape = "bar"
                led_count = max(1, p1 * p2)
        else:
            # Single Line, Window Frame, Icicles, etc.
            if "X2" in me.attrib and "X1" in me.attrib and "WorldPosX" not in me.attrib:
                dx = _float_attr(me, "X2", 0.0) - _float_attr(me, "X1", 0.0)
                dy = _float_attr(me, "Y2", 0.0) - _float_attr(me, "Y1", 0.0)
                shape = "column" if abs(dy) > abs(dx) * 1.4 else "bar"
            else:
                # Angle close to +/- 90 deg -> vertical column
                norm_a = abs(((rot_z + 180.0) % 360.0) - 180.0)
                shape = "column" if (60.0 <= norm_a <= 120.0) else "bar"
            led_count = max(1, p1 * p2)

        raw_specs.append(
            _RawModelSpec(
                name=name,
                display_as=display_as,
                shape=shape,
                led_count=min(8192, led_count),
                pixel_format=pix_fmt,
                bpp=bpp,
                start_channel_expr=start_expr,
                controller_hint=ctrl_hint,
                wx=wx,
                wy=wy,
                wz=wz,
                sx=sx,
                sy=sy,
                sz=sz,
                rotate_z=rot_z,
                reverse=reverse,
                matrix_w=mat_w,
                matrix_h=mat_h,
                serpentine=serp,
                world_points=world_points,
            )
        )

    # Multi-pass StartChannel resolution so chained `>ModelName:1` works in any order
    resolved: dict[str, tuple[int, int]] = {}
    for _ in range(len(raw_specs) + 2):
        progress = False
        for spec in raw_specs:
            if spec.resolved_start_ch is not None:
                continue
            ch = _resolve_start_channel(spec.start_channel_expr, network_map, resolved)
            if ch is not None:
                spec.resolved_start_ch = ch
                resolved[spec.name.lower()] = (ch, spec.total_channels)
                progress = True
        if not progress:
            break

    # Sequential fallback for any unresolved models
    next_fallback_ch = 1
    if resolved:
        next_fallback_ch = max(s + c for s, c in resolved.values())
    for spec in raw_specs:
        if spec.resolved_start_ch is None:
            spec.resolved_start_ch = next_fallback_ch
            resolved[spec.name.lower()] = (spec.resolved_start_ch, spec.total_channels)
            next_fallback_ch += spec.total_channels

    # Compute uniform 3D scene bounding box across all models so layout aspect ratio is preserved
    all_x: list[float] = []
    all_y: list[float] = []
    all_z: list[float] = []
    for spec in raw_specs:
        if spec.world_points:
            for px, py, pz in spec.world_points:
                all_x.append(px)
                all_y.append(py)
                all_z.append(pz)
        else:
            half_x = spec.sx * 0.5
            half_y = spec.sy * 0.5
            all_x.extend([spec.wx - half_x, spec.wx + half_x])
            all_y.extend([spec.wy - half_y, spec.wy + half_y])
            all_z.append(spec.wz)

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    min_z, max_z = min(all_z), max(all_z)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    cz = (min_z + max_z) * 0.5
    half_extent = max((max_x - min_x) * 0.5, (max_y - min_y) * 0.5, 1.0)
    norm_scale = 0.95 / half_extent  # maps layout comfortably into [-0.95, 0.95]

    fixtures: list[FixtureConfig] = []
    used_fids: set[str] = set()

    for idx, spec in enumerate(raw_specs, start=1):
        fid = slugify_id(spec.name, fallback=f"xl-model-{idx}")
        if fid in used_fids:
            suf = 2
            while f"{fid}-{suf}" in used_fids:
                suf += 1
            fid = f"{fid}-{suf}"
        used_fids.add(fid)

        nx = float(np.clip((spec.wx - cx) * norm_scale, -2.2, 2.2))
        ny = float(np.clip((spec.wy - cy) * norm_scale, -2.2, 2.2))
        nz = float(np.clip((spec.wz - cz) * norm_scale, -2.2, 2.2)) if (max_z - min_z) > 1e-3 else 0.0
        nlen = float(np.clip(max(spec.sx, spec.sy) * norm_scale, 0.14, 2.4))

        norm_points: list[list[float]] = []
        if spec.world_points:
            for px, py, pz in spec.world_points:
                norm_points.append(
                    [
                        round(float(np.clip((px - cx) * norm_scale, -2.2, 2.2)), 4),
                        round(float(np.clip((py - cy) * norm_scale, -2.2, 2.2)), 4),
                        round(float(np.clip((pz - cz) * norm_scale, -2.2, 2.2)), 4) if (max_z - min_z) > 1e-3 else 0.0,
                    ]
                )
            # Re-center nx/ny to mean of points for UI drag handle clarity
            arr = np.asarray(norm_points, dtype=np.float32)
            nx = float(np.clip(np.mean(arr[:, 0]), -2.2, 2.2))
            ny = float(np.clip(np.mean(arr[:, 1]), -2.2, 2.2))
            nz = float(np.clip(np.mean(arr[:, 2]), -2.2, 2.2))

        # Match physical controller via explicit hint or channel range
        span: XlightsControllerSpan | None = None
        if network_map:
            if spec.controller_hint and spec.controller_hint.lower() not in ("use start channel", "auto"):
                span = network_map.by_key.get(spec.controller_hint.lower())
            if span is None and spec.resolved_start_ch is not None:
                span = network_map.find_by_channel(spec.resolved_start_ch)

        controller_id: str | None = None
        start_pixel = 0
        host = "127.0.0.1"
        port = 4048
        protocol: ProtocolKind = "ddp"
        hardware: HardwareKind = "custom"
        is_sim = simulated
        if span is not None:
            ctrl = span.controller
            controller_id = ctrl.id
            host = ctrl.host
            port = ctrl.effective_port()
            protocol = ctrl.protocol
            hardware = ctrl.hardware
            is_sim = simulated or ctrl.simulated
            if spec.resolved_start_ch is not None:
                ch_offset = max(0, spec.resolved_start_ch - span.start_channel)
                start_pixel = ch_offset // spec.bpp
                # Expand controller led_count if model exceeds declared MaxChannels
                needed_leds = start_pixel + spec.led_count
                if needed_leds > ctrl.led_count and needed_leds <= 16384:
                    ctrl.led_count = needed_leds

        role = _infer_role(spec.shape, nx, ny)
        angle_clamped = ((spec.rotate_z + 180.0) % 360.0) - 180.0
        if angle_clamped <= -180.0:
            angle_clamped = 180.0

        fixtures.append(
            FixtureConfig(
                id=fid,
                name=spec.name[:64],
                host=host,
                port=port,
                led_count=spec.led_count,
                hardware=hardware,
                shape=spec.shape,
                role=role,
                x=round(nx, 4),
                y=round(ny, 4),
                z=round(nz, 4),
                angle=round(angle_clamped, 2),
                length=round(nlen, 4),
                reverse=spec.reverse,
                enabled=True,
                simulated=is_sim,
                controller_id=controller_id,
                start_pixel=start_pixel,
                protocol=protocol,
                pixel_format=spec.pixel_format,
                zones=[role, "xlights"],
                points=norm_points,
                matrix_width=spec.matrix_w,
                matrix_height=spec.matrix_h,
                serpentine=spec.serpentine,
                xlights_start_channel=spec.resolved_start_ch,
            )
        )

    return fixtures


def compute_fixture_channel_starts(
    controllers: list[ControllerConfig],
    fixtures: list[FixtureConfig],
) -> dict[str, tuple[int, int]]:
    """Compute `(start_channel_1based, bytes_per_pixel)` for every fixture in a PRISM rig.

    Honors explicit ``fixture.xlights_start_channel`` when present; otherwise computes exact
    contiguous xLights channel offsets across controllers + ``fixture.start_pixel``.
    """
    ctrl_starts: dict[str, tuple[int, int]] = {}
    running_ch = 1
    for ctrl in controllers:
        bpp = _bytes_per_pixel(ctrl.pixel_format)
        ctrl_starts[ctrl.id] = (running_ch, bpp)
        running_ch += max(1, ctrl.led_count) * bpp

    result: dict[str, tuple[int, int]] = {}
    for fx in fixtures:
        bpp = _bytes_per_pixel(fx.pixel_format)
        if fx.xlights_start_channel is not None and fx.xlights_start_channel >= 1:
            result[fx.id] = (int(fx.xlights_start_channel), bpp)
        elif fx.controller_id and fx.controller_id in ctrl_starts:
            c_start, c_bpp = ctrl_starts[fx.controller_id]
            result[fx.id] = (c_start + max(0, fx.start_pixel) * c_bpp, c_bpp)
        else:
            result[fx.id] = (running_ch, bpp)
            running_ch += max(1, fx.led_count) * bpp
    return result


def _pretty_xml(elem: ET.Element) -> str:
    raw = ET.tostring(elem, encoding="utf-8")
    parsed = minidom.parseString(raw)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def export_xlights_networks_xml(
    controllers: list[ControllerConfig],
    fixtures: list[FixtureConfig],
) -> str:
    """Export PRISM controllers (or standalone fixtures) as a valid modern ``xlights_networks.xml``."""
    root = ET.Element("Networks", {"computer": "PRISM-VJ", "GlobalFPPProxy": ""})

    export_ctrls: list[ControllerConfig] = list(controllers)
    if not export_ctrls:
        # Synthesize controller entries from standalone fixtures grouped by host
        by_host: dict[str, list[FixtureConfig]] = {}
        for fx in fixtures:
            by_host.setdefault(fx.host, []).append(fx)
        for idx, (host, group) in enumerate(by_host.items(), start=1):
            total_leds = sum(f.led_count for f in group)
            first = group[0]
            export_ctrls.append(
                ControllerConfig(
                    id=f"ctrl-export-{idx}",
                    name=group[0].name if len(group) == 1 else f"PRISM Node {idx}",
                    host=host,
                    protocol=first.protocol,
                    hardware=first.hardware,
                    led_count=max(1, total_leds),
                    pixel_format=first.pixel_format,
                    start_universe=first.start_universe,
                    simulated=all(f.simulated for f in group),
                )
            )

    proto_map = {"ddp": "DDP", "sacn": "E131", "artnet": "ArtNet"}
    for idx, ctrl in enumerate(export_ctrls, start=1):
        bpp = _bytes_per_pixel(ctrl.pixel_format)
        total_ch = max(1, ctrl.led_count) * bpp
        xl_proto = proto_map.get(ctrl.protocol, "DDP")
        vendor = "WLED" if ctrl.hardware in ("dig2go", "dig-next-2", "dig-quad", "dig-octa", "dig-uno") else ""
        celem = ET.SubElement(
            root,
            "Controller",
            {
                "Id": str(idx),
                "Name": ctrl.name,
                "Description": f"Exported from PRISM VJ ({ctrl.hardware})",
                "Type": "Ethernet",
                "Vendor": vendor,
                "Model": ctrl.hardware if vendor else "",
                "ActiveState": "Active" if ctrl.enabled else "Inactive",
                "AutoLayout": "0",
                "AutoUpload": "0",
                "SuppressDuplicates": "1" if ctrl.suppress_duplicates else "0",
                "IP": ctrl.host,
                "Protocol": xl_proto,
            },
        )
        if ctrl.protocol == "ddp":
            ET.SubElement(
                celem,
                "network",
                {
                    "ComPort": ctrl.host,
                    "BaudRate": "1440",
                    "NetworkType": "DDP",
                    "MaxChannels": str(total_ch),
                    "KeepChannelNumbers": "0",
                },
            )
        else:
            uni_size = 510 if bpp == 3 else 512
            rem = total_ch
            uni = ctrl.start_universe
            while rem > 0:
                chunk = min(uni_size, rem)
                ET.SubElement(
                    celem,
                    "network",
                    {
                        "ComPort": "MULTICAST" if (ctrl.protocol == "sacn" and ctrl.sacn_multicast) else ctrl.host,
                        "BaudRate": str(uni),
                        "NetworkType": xl_proto,
                        "MaxChannels": str(chunk),
                    },
                )
                rem -= chunk
                uni += 1

    return _pretty_xml(root)


def export_xlights_rgbeffects_xml(
    controllers: list[ControllerConfig],
    fixtures: list[FixtureConfig],
) -> str:
    """Export PRISM mapped fixtures as a valid ``xlights_rgbeffects.xml`` layout file."""
    root = ET.Element("xrgb")
    models_elem = ET.SubElement(root, "models")
    ctrl_by_id = {c.id: c for c in controllers}
    ch_starts = compute_fixture_channel_starts(controllers, fixtures)

    scale_world = 400.0  # Maps PRISM [-1, 1] cleanly into xLights ~[-400, 400] layout units

    for fx in fixtures:
        start_ch, bpp = ch_starts[fx.id]
        string_type = "RGBW Nodes" if bpp == 4 else "RGB Nodes"
        ctrl_name = ctrl_by_id[fx.controller_id].name if (fx.controller_id and fx.controller_id in ctrl_by_id) else "Use Start Channel"
        wx = round(fx.x * scale_world, 2)
        wy = round(fx.y * scale_world, 2)
        wz = round(fx.z * scale_world, 2)
        slen = round(fx.length * scale_world, 2)

        attrs: dict[str, str] = {
            "name": fx.name,
            "StringType": string_type,
            "StartSide": "B",
            "Dir": "R" if fx.reverse else "L",
            "StartChannel": str(start_ch),
            "Controller": ctrl_name,
            "WorldPosX": str(wx),
            "WorldPosY": str(wy),
            "WorldPosZ": str(wz),
            "RotateX": "0.0",
            "RotateY": "0.0",
            "RotateZ": str(round(fx.angle, 2)),
            "ScaleX": str(slen),
            "ScaleY": str(round(slen * 0.35 if fx.shape in ("bar", "strip", "arc") else slen, 2)),
            "ScaleZ": "1.0",
        }

        if fx.shape == "arc":
            attrs["DisplayAs"] = "Arches"
            attrs["parm1"] = "1"
            attrs["parm2"] = str(fx.led_count)
            attrs["parm3"] = "1"
        elif fx.shape == "ring":
            attrs["DisplayAs"] = "Circle"
            attrs["parm1"] = "1"
            attrs["parm2"] = str(fx.led_count)
            attrs["parm3"] = "100"
        elif fx.shape == "matrix":
            mw = fx.matrix_width if fx.matrix_width > 0 else max(1, int(round(math.sqrt(fx.led_count))))
            mh = fx.matrix_height if fx.matrix_height > 0 else max(1, math.ceil(fx.led_count / mw))
            attrs["DisplayAs"] = "Horiz Matrix"
            attrs["parm1"] = str(mh)
            attrs["parm2"] = str(mw)
            attrs["parm3"] = "1"
        elif fx.shape in ("polyline", "custom") and len(fx.points) >= 2:
            attrs["DisplayAs"] = "Poly Line"
            attrs["parm1"] = "1"
            attrs["parm2"] = str(fx.led_count)
            attrs["parm3"] = "1"
            attrs["ScaleX"] = "1.0"
            attrs["ScaleY"] = "1.0"
            attrs["ScaleZ"] = "1.0"
            pt_vals: list[str] = []
            for p in fx.points:
                px = (float(p[0]) * scale_world) - wx
                py = (float(p[1]) * scale_world) - wy
                pz = ((float(p[2]) if len(p) > 2 else 0.0) * scale_world) - wz
                pt_vals.extend([f"{px:.2f}", f"{py:.2f}", f"{pz:.2f}"])
            attrs["PointData"] = ",".join(pt_vals)
        else:
            attrs["DisplayAs"] = "Single Line"
            attrs["parm1"] = "1"
            attrs["parm2"] = str(fx.led_count)
            attrs["parm3"] = "1"
            if fx.shape == "column" and abs(fx.angle) < 1.0:
                attrs["RotateZ"] = "90.0"

        ET.SubElement(models_elem, "model", attrs)

    return _pretty_xml(root)


# =============================================================================
# Native FSEQ v1 & v2 Parser, Builder & Real-Time 60 FPS Sequence Player
# =============================================================================


@dataclass
class FseqSequence:
    """In-memory decoded xLights ``.fseq`` (v1 or v2) sequence ready for 60 FPS playback."""

    id: str
    name: str
    version: str
    channel_count: int
    frame_count: int
    step_time_ms: int
    compression: str
    frames: np.ndarray  # shape (frame_count, stored_channels), dtype uint8
    sparse_ranges: list[tuple[int, int]] = field(default_factory=list)  # [(start_ch_0based, count)]
    raw_bytes: bytes = b""

    @property
    def duration_sec(self) -> float:
        return (self.frame_count * self.step_time_ms) / 1000.0

    @property
    def fps(self) -> float:
        return round(1000.0 / max(1, self.step_time_ms), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "channel_count": self.channel_count,
            "frame_count": self.frame_count,
            "step_time_ms": self.step_time_ms,
            "fps": self.fps,
            "duration_sec": round(self.duration_sec, 2),
            "compression": self.compression,
            "sparse": bool(self.sparse_ranges),
            "size_bytes": len(self.raw_bytes),
        }

    @classmethod
    def from_bytes(cls, seq_id: str, name: str, raw_bytes: bytes) -> FseqSequence:
        """Parse FSEQ v1 (uncompressed) or v2 (uncompressed, zlib, or zstd + sparse ranges)."""
        if len(raw_bytes) < 28:
            raise ValueError("FSEQ file too short (minimum 28-byte header required)")
        magic = raw_bytes[:4]
        if magic not in (b"PSEQ", b"FSEQ"):
            raise ValueError(f"Invalid FSEQ magic header: {magic!r} (expected b'PSEQ' or b'FSEQ')")

        data_offset = struct.unpack_from("<H", raw_bytes, 4)[0]
        minor = raw_bytes[6]
        major = raw_bytes[7]
        channel_count = struct.unpack_from("<I", raw_bytes, 10)[0]
        frame_count = struct.unpack_from("<I", raw_bytes, 14)[0]
        step_time_ms = max(1, raw_bytes[18])

        if channel_count == 0 or frame_count == 0:
            raise ValueError(f"Empty FSEQ sequence (channels={channel_count}, frames={frame_count})")

        # Guard against corrupted multi-GB files on 4 GB Radxa Zero 3W
        if channel_count * frame_count > 120_000_000:
            raise ValueError(
                f"FSEQ decoded payload ({channel_count * frame_count / 1e6:.1f} MB) exceeds 120 MB safety limit"
            )

        compression_name = "none"
        sparse_ranges: list[tuple[int, int]] = []

        if major == 1:
            expected_bytes = channel_count * frame_count
            payload = raw_bytes[data_offset : data_offset + expected_bytes]
            if len(payload) < expected_bytes:
                raise ValueError(f"Truncated FSEQ v1 data: expected {expected_bytes} bytes, got {len(payload)}")
            frames = np.frombuffer(payload, dtype=np.uint8).reshape((frame_count, channel_count)).copy()
        else:
            if len(raw_bytes) < 32:
                raise ValueError("FSEQ v2 header truncated (< 32 bytes)")
            b20 = raw_bytes[20]
            b21 = raw_bytes[21]
            comp_type = b20 & 0x0F
            comp_block_count = ((b20 >> 4) << 8) | b21
            sparse_count = raw_bytes[22]

            cursor = 32
            blocks: list[tuple[int, int]] = []
            for _ in range(comp_block_count):
                if cursor + 8 > len(raw_bytes):
                    break
                first_frame, block_len = struct.unpack_from("<II", raw_bytes, cursor)
                cursor += 8
                if block_len > 0:
                    blocks.append((first_frame, block_len))

            for _ in range(sparse_count):
                if cursor + 6 > len(raw_bytes):
                    break
                s0, s1, s2, c0, c1, c2 = raw_bytes[cursor : cursor + 6]
                start_ch = s0 | (s1 << 8) | (s2 << 16)
                cnt_ch = c0 | (c1 << 8) | (c2 << 16)
                cursor += 6
                if cnt_ch > 0:
                    sparse_ranges.append((start_ch, cnt_ch))

            stored_width = sum(c for _, c in sparse_ranges) if sparse_ranges else channel_count
            if stored_width <= 0:
                stored_width = channel_count

            if comp_type == 0:
                compression_name = "none"
                expected_bytes = stored_width * frame_count
                payload = raw_bytes[data_offset : data_offset + expected_bytes]
                if len(payload) < expected_bytes:
                    raise ValueError(f"Truncated FSEQ v2 data: expected {expected_bytes} bytes, got {len(payload)}")
                frames = np.frombuffer(payload, dtype=np.uint8).reshape((frame_count, stored_width)).copy()
            elif comp_type == 2:
                compression_name = "zlib"
                chunks: list[bytes] = []
                pos = data_offset
                if not blocks:
                    chunks.append(zlib.decompress(raw_bytes[pos:]))
                else:
                    for _, blen in blocks:
                        chunks.append(zlib.decompress(raw_bytes[pos : pos + blen]))
                        pos += blen
                decoded = b"".join(chunks)
                expected_bytes = stored_width * frame_count
                if len(decoded) < expected_bytes:
                    raise ValueError(
                        f"Decompressed FSEQ v2 zlib size {len(decoded)} < expected {expected_bytes}"
                    )
                frames = np.frombuffer(decoded[:expected_bytes], dtype=np.uint8).reshape((frame_count, stored_width)).copy()
            elif comp_type == 1:
                compression_name = "zstd"
                try:
                    import zstandard  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise ValueError(
                        "FSEQ file uses Zstd compression, but 'zstandard' is not installed. "
                        "Export from xLights as 'V2 Zlib' / 'V2 Uncompressed', or run: pip install zstandard"
                    ) from exc
                dctx = zstandard.ZstdDecompressor()
                chunks = []
                pos = data_offset
                if not blocks:
                    chunks.append(dctx.decompress(raw_bytes[pos:], max_output_size=stored_width * frame_count + 1024))
                else:
                    for idx_b, (first_f, blen) in enumerate(blocks):
                        next_f = blocks[idx_b + 1][0] if idx_b + 1 < len(blocks) else frame_count
                        est_out = max(1, (next_f - first_f)) * stored_width + 4096
                        chunks.append(dctx.decompress(raw_bytes[pos : pos + blen], max_output_size=est_out))
                        pos += blen
                decoded = b"".join(chunks)
                expected_bytes = stored_width * frame_count
                if len(decoded) < expected_bytes:
                    raise ValueError(
                        f"Decompressed FSEQ v2 zstd size {len(decoded)} < expected {expected_bytes}"
                    )
                frames = np.frombuffer(decoded[:expected_bytes], dtype=np.uint8).reshape((frame_count, stored_width)).copy()
            else:
                raise ValueError(f"Unsupported FSEQ v2 compression type: {comp_type}")

        return cls(
            id=seq_id,
            name=name,
            version=f"{major}.{minor}",
            channel_count=channel_count,
            frame_count=frame_count,
            step_time_ms=step_time_ms,
            compression=compression_name,
            frames=frames,
            sparse_ranges=sparse_ranges,
            raw_bytes=raw_bytes,
        )

    def sample_fixture_rgb(
        self,
        frame_idx: int,
        start_ch_0based: int,
        led_count: int,
        bytes_per_pixel: int = 3,
    ) -> np.ndarray:
        """Extract `(led_count, 3)` uint8 RGB values for a fixture from frame `frame_idx`."""
        idx = max(0, min(self.frame_count - 1, int(frame_idx)))
        row = self.frames[idx]
        need_ch = led_count * bytes_per_pixel
        out_ch = np.zeros(need_ch, dtype=np.uint8)

        if not self.sparse_ranges:
            if start_ch_0based < row.shape[0]:
                avail = min(need_ch, row.shape[0] - start_ch_0based)
                if avail > 0:
                    out_ch[:avail] = row[start_ch_0based : start_ch_0based + avail]
        else:
            # Map sparse channel intervals onto requested [start_ch_0based, start_ch_0based + need_ch)
            req_lo = start_ch_0based
            req_hi = start_ch_0based + need_ch
            row_offset = 0
            for s_start, s_cnt in self.sparse_ranges:
                s_hi = s_start + s_cnt
                ov_lo = max(req_lo, s_start)
                ov_hi = min(req_hi, s_hi)
                if ov_hi > ov_lo:
                    dst_lo = ov_lo - req_lo
                    src_lo = row_offset + (ov_lo - s_start)
                    length = ov_hi - ov_lo
                    out_ch[dst_lo : dst_lo + length] = row[src_lo : src_lo + length]
                row_offset += s_cnt

        pixels = out_ch.reshape((led_count, bytes_per_pixel))
        return pixels[:, :3].copy()


def build_fseq_v2_bytes(
    frames: np.ndarray,
    *,
    step_time_ms: int = 25,
    compress: str = "zlib",
    block_frames: int = 32,
) -> bytes:
    """Build a spec-compliant xLights FSEQ v2.0 binary file (uncompressed or zlib compressed)."""
    arr = np.ascontiguousarray(frames, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("frames must have shape (frame_count, channel_count)")
    frame_count, channel_count = arr.shape
    step_ms = max(1, min(255, int(step_time_ms)))

    comp_blocks_meta: list[tuple[int, int]] = []
    payload_parts: list[bytes] = []

    if compress == "zlib":
        comp_type = 2
        bf = max(1, int(block_frames))
        for start_f in range(0, frame_count, bf):
            raw_chunk = arr[start_f : start_f + bf].tobytes()
            comp = zlib.compress(raw_chunk, level=6)
            comp_blocks_meta.append((start_f, len(comp)))
            payload_parts.append(comp)
    elif compress == "none":
        comp_type = 0
        payload_parts.append(arr.tobytes())
    else:
        raise ValueError(f"Unsupported compress mode for writer: {compress!r} (use 'zlib' or 'none')")

    block_count = len(comp_blocks_meta)
    if block_count > 4095:
        raise ValueError("Too many compression blocks (> 4095); increase block_frames")

    b20 = (comp_type & 0x0F) | (((block_count >> 8) & 0x0F) << 4)
    b21 = block_count & 0xFF
    var_header_offset = 32
    data_offset = 32 + block_count * 8

    header = bytearray(32)
    header[0:4] = b"PSEQ"
    struct.pack_into("<H", header, 4, data_offset)
    header[6] = 0  # minor
    header[7] = 2  # major
    struct.pack_into("<H", header, 8, var_header_offset)
    struct.pack_into("<I", header, 10, channel_count)
    struct.pack_into("<I", header, 14, frame_count)
    header[18] = step_ms
    header[19] = 0
    header[20] = b20
    header[21] = b21
    header[22] = 0  # sparse_range_count
    header[23] = 0
    struct.pack_into("<Q", header, 24, 1)  # unique_id

    index_buf = bytearray()
    for first_f, blen in comp_blocks_meta:
        index_buf.extend(struct.pack("<II", first_f, blen))

    return bytes(header) + bytes(index_buf) + b"".join(payload_parts)


class FseqPlayer:
    """Real-time xLights ``.fseq`` sequence deck integrated into PRISM's 60 FPS render loop."""

    def __init__(self) -> None:
        self._sequences: dict[str, FseqSequence] = {}
        self.active_id: str | None = None
        self.engaged: bool = False
        self.playing: bool = False
        self.loop: bool = True
        self.speed: float = 1.0
        self.opacity: float = 1.0
        self.blend_mode: BlendMode = "normal"
        self.position_sec: float = 0.0
        self._ch_cache_key: tuple[Any, ...] | None = None
        self._ch_cache_map: dict[str, tuple[int, int]] = {}

    def list_sequences(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self._sequences.values()]

    def iter_sequences(self) -> list[FseqSequence]:
        return list(self._sequences.values())

    def get_active(self) -> FseqSequence | None:
        return self._sequences.get(self.active_id) if self.active_id else None

    def load_bytes(
        self,
        seq_id: str,
        name: str,
        raw_bytes: bytes,
        *,
        auto_select: bool = True,
    ) -> FseqSequence:
        seq = FseqSequence.from_bytes(seq_id, name, raw_bytes)
        self._sequences[seq.id] = seq
        if auto_select or self.active_id is None:
            self.active_id = seq.id
            self.position_sec = 0.0
        return seq

    def load_base64(
        self,
        seq_id: str,
        name: str,
        data_b64: str,
        *,
        auto_select: bool = True,
    ) -> FseqSequence:
        if "," in data_b64:
            data_b64 = data_b64.split(",", 1)[1]
        raw = base64.b64decode(data_b64)
        return self.load_bytes(seq_id, name, raw, auto_select=auto_select)

    def delete_sequence(self, seq_id: str) -> bool:
        if seq_id not in self._sequences:
            return False
        del self._sequences[seq_id]
        if self.active_id == seq_id:
            self.playing = False
            self.engaged = False
            self.position_sec = 0.0
            self.active_id = next(iter(self._sequences.keys()), None)
        return True

    def configure(
        self,
        *,
        action: str | None = None,
        sequence_id: str | None = None,
        loop: bool | None = None,
        speed: float | None = None,
        opacity: float | None = None,
        blend_mode: str | None = None,
        position_sec: float | None = None,
    ) -> dict[str, Any]:
        if sequence_id is not None:
            if sequence_id not in self._sequences:
                raise ValueError(f"Unknown FSEQ sequence: {sequence_id}")
            if self.active_id != sequence_id:
                self.active_id = sequence_id
                self.position_sec = 0.0

        if loop is not None:
            self.loop = bool(loop)
        if speed is not None:
            self.speed = float(np.clip(speed, 0.25, 2.5))
        if opacity is not None:
            self.opacity = float(np.clip(opacity, 0.0, 1.0))
        if blend_mode in ("normal", "add", "screen", "multiply", "max", "mask"):
            self.blend_mode = blend_mode  # type: ignore[assignment]

        seq = self.get_active()
        if position_sec is not None and seq is not None:
            self.position_sec = float(np.clip(position_sec, 0.0, max(0.0, seq.duration_sec)))
            self.engaged = True

        if action == "play":
            if seq is None:
                raise ValueError("No FSEQ sequence loaded")
            self.engaged = True
            self.playing = True
        elif action == "pause":
            self.playing = False
        elif action == "stop":
            self.playing = False
            self.engaged = False
            self.position_sec = 0.0

        return self.status()

    def step(self, dt: float) -> None:
        if not self.playing:
            return
        seq = self.get_active()
        if seq is None or seq.duration_sec <= 0:
            self.playing = False
            return
        self.position_sec += dt * self.speed
        if self.position_sec >= seq.duration_sec:
            if self.loop:
                self.position_sec %= seq.duration_sec
            else:
                self.position_sec = seq.duration_sec
                self.playing = False
                self.engaged = False

    def current_frame_index(self) -> int:
        seq = self.get_active()
        if seq is None:
            return 0
        idx = int((self.position_sec * 1000.0) / max(1, seq.step_time_ms))
        return max(0, min(seq.frame_count - 1, idx))

    def is_output_active(self) -> bool:
        return bool(self.engaged and self.get_active() is not None and self.opacity > 1e-3)

    def apply_to_frames(
        self,
        rendered_frames: dict[str, np.ndarray],
        controllers: list[ControllerConfig],
        fixtures: list[FixtureConfig],
        *,
        brightness: float = 1.0,
        blackout: bool = False,
    ) -> dict[str, np.ndarray]:
        """Overlay or replace live PRISM frames with the active ``.fseq`` sequence frame."""
        if not self.is_output_active():
            return rendered_frames
        seq = self.get_active()
        if seq is None:
            return rendered_frames

        frame_idx = self.current_frame_index()
        cache_key = (
            tuple((c.id, c.led_count, c.pixel_format) for c in controllers),
            tuple((f.id, f.controller_id, f.start_pixel, f.led_count, f.xlights_start_channel, f.pixel_format) for f in fixtures),
        )
        if cache_key != self._ch_cache_key:
            self._ch_cache_map = compute_fixture_channel_starts(controllers, fixtures)
            self._ch_cache_key = cache_key
        ch_starts = self._ch_cache_map

        out: dict[str, np.ndarray] = dict(rendered_frames)
        scale_bright = 0.0 if blackout else float(np.clip(brightness, 0.0, 1.0))
        direct_replace = self.blend_mode == "normal" and self.opacity >= 0.999

        for fx in fixtures:
            if not fx.enabled:
                continue
            start_1b, bpp = ch_starts[fx.id]
            fseq_rgb = seq.sample_fixture_rgb(frame_idx, start_1b - 1, fx.led_count, bytes_per_pixel=bpp)
            if blackout:
                fseq_u8 = np.zeros_like(fseq_rgb)
                if direct_replace or fx.id not in out:
                    out[fx.id] = fseq_u8
                else:
                    out[fx.id] = np.clip(
                        blend_rgb(out[fx.id].astype(np.float32), fseq_u8.astype(np.float32), self.blend_mode, self.opacity),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                continue

            if direct_replace and scale_bright >= 0.999:
                out[fx.id] = fseq_rgb
            elif direct_replace or fx.id not in out:
                out[fx.id] = np.clip(fseq_rgb.astype(np.float32) * scale_bright, 0.0, 255.0).astype(np.uint8)
            else:
                fseq_f = fseq_rgb.astype(np.float32) * scale_bright
                mixed = blend_rgb(out[fx.id].astype(np.float32), fseq_f, self.blend_mode, self.opacity)
                out[fx.id] = np.clip(mixed, 0.0, 255.0).astype(np.uint8)
        return out

    def status(self) -> dict[str, Any]:
        seq = self.get_active()
        return {
            "active_id": self.active_id,
            "active_name": seq.name if seq else None,
            "engaged": self.engaged,
            "playing": self.playing,
            "loop": self.loop,
            "speed": round(self.speed, 2),
            "opacity": round(self.opacity, 3),
            "blend_mode": self.blend_mode,
            "position_sec": round(self.position_sec, 3),
            "duration_sec": round(seq.duration_sec, 3) if seq else 0.0,
            "frame_index": self.current_frame_index() if seq else 0,
            "frame_count": seq.frame_count if seq else 0,
            "sequence_count": len(self._sequences),
        }
