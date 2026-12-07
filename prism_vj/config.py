"""Configuration models, hardware profiles, ELM patching, and YAML persistence for PRISM VJ v3."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

HardwareKind = Literal["dig2go", "dig-next-2", "dig-quad", "dig-uno", "dig-octa", "custom"]
FixtureShape = Literal["bar", "column", "arc", "ring", "strip", "polyline", "matrix", "custom"]
FixtureRole = Literal["center", "left", "right", "halo", "overhead", "accent"]
ProtocolKind = Literal["ddp", "sacn", "artnet"]
PixelFormat = Literal["rgb", "grb", "bgr", "rgbw", "grbw"]
BlendMode = Literal["normal", "add", "screen", "multiply", "max", "mask"]
LayerSourceType = Literal["program", "canvas", "media"]
AudioStemKind = Literal["full", "percussive", "harmonic", "sub", "bass", "mid", "high", "vocals"]
EngineMode = Literal["native", "ledfx", "hybrid"]
AudioSourceMode = Literal["demo", "live", "browser"]
AudioAIBackendKind = Literal["auto", "rknn", "onnx", "dsp"]

PROTOCOL_DEFAULT_PORTS: dict[ProtocolKind, int] = {
    "ddp": 4048,
    "sacn": 5568,
    "artnet": 6454,
}


def pixel_format_bpp(pixel_format: str) -> int:
    """Return wire bytes-per-pixel (4 for RGBW/GRBW, 3 for RGB/GRB/BGR)."""
    return 4 if pixel_format in ("rgbw", "grbw") else 3


def normalize_base_url(url: str) -> str:
    """Normalize a host/URL string to an ``http(s)://...`` base URL without trailing slash."""
    base = url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    return base


def infer_hardware_kind(
    name: str,
    led_count: int = 144,
    bus_count: int = 1,
    description: str = "",
    *,
    fallback_by_leds: bool = False,
) -> HardwareKind:
    """Heuristically identify QuinLED Dig2Go, Dig-Next-2, Dig-Quad, Dig-Octa, Dig-Uno, or custom WLED."""
    text = f"{name} {description}".lower()
    if "dig2go" in text or "dig-2go" in text or "dig_2go" in text or "dig-2-go" in text:
        return "dig2go"
    if "octa" in text or bus_count >= 8:
        return "dig-octa"
    if "next" in text or "dig-2-next" in text or "dignext" in text or "dig-next" in text:
        return "dig-next-2"
    if "quad" in text or bus_count >= 4:
        return "dig-quad"
    if "uno" in text:
        return "dig-uno"
    if bus_count == 2 and led_count >= 200:
        return "dig-next-2"
    if fallback_by_leds:
        if led_count <= 160:
            return "dig2go"
        if led_count <= 400:
            return "dig-next-2"
        if led_count <= 800:
            return "dig-quad"
        return "dig-octa" if led_count <= 2400 else "custom"
    return "custom"


HARDWARE_PROFILES: dict[str, dict[str, object]] = {
    "dig2go": {
        "label": "QuinLED Dig2Go",
        "voltage": "5V USB-C",
        "max_ma": 2500,
        "default_leds": 144,
        "channels": 1,
        "recommended_protocol": "ddp",
        "notes": "Portable USB-C ESP32 WLED node — ideal for booth bars, totems, backpacks",
    },
    "dig-next-2": {
        "label": "QuinLED Dig-Next-2",
        "voltage": "5-48V",
        "max_ma": 10000,
        "default_leds": 360,
        "channels": 2,
        "recommended_protocol": "ddp",
        "notes": "Dual-output level-shifted ESP32 WLED controller (5-48V, relays, fused outputs) for stage wings & arches",
    },
    "dig-quad": {
        "label": "QuinLED Dig-Quad",
        "voltage": "5-24V",
        "max_ma": 15000,
        "default_leds": 600,
        "channels": 4,
        "recommended_protocol": "ddp",
        "notes": "4-channel ESP32 WLED controller (optional Ethernet) for multi-fixture stage installs",
    },
    "dig-octa": {
        "label": "QuinLED Dig-Octa",
        "voltage": "5-48V",
        "max_ma": 30000,
        "default_leds": 1200,
        "channels": 8,
        "recommended_protocol": "ddp",
        "notes": "Modular 8-channel Brainboard + Powerboard system for large multi-zone & matrix rigs",
    },
    "dig-uno": {
        "label": "QuinLED Dig-Uno",
        "voltage": "5-24V",
        "max_ma": 10000,
        "default_leds": 300,
        "channels": 2,
        "recommended_protocol": "ddp",
        "notes": "Compact dual-pin ESP32 WLED controller",
    },
    "custom": {
        "label": "Custom WLED / eDMX Node",
        "voltage": "5-48V",
        "max_ma": 4000,
        "default_leds": 144,
        "channels": 1,
        "recommended_protocol": "ddp",
        "notes": "Any WLED ESP32 node (DDP/sACN/Art-Net) or pro eDMX pixel controller (ENTTEC/Advatek/Falcon)",
    },
}


class ControllerConfig(BaseModel):
    """Physical IP LED controller (e.g., QuinLED Dig2Go, Dig-Next-2, Dig-Quad, Dig-Octa, or eDMX node).

    Multiple spatial ``FixtureConfig`` props can patch onto pixel offsets of a single controller,
    compositing into one contiguous UDP stream with zero wasted Wi-Fi airtime.
    """

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=64)
    host: str = Field(..., min_length=1)
    port: int | None = Field(default=None, ge=1, le=65535)
    protocol: ProtocolKind = "ddp"
    hardware: HardwareKind = "custom"
    led_count: int = Field(default=300, ge=1, le=16384)
    pixel_format: PixelFormat = "rgb"
    start_universe: int = Field(default=1, ge=0, le=63999)
    ddp_destination_id: int = Field(default=1, ge=1, le=250)
    sacn_priority: int = Field(default=100, ge=0, le=200)
    sacn_multicast: bool = False
    color_balance: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    white_temp: float = Field(default=0.0, ge=-1.0, le=1.0)
    suppress_duplicates: bool = True
    enabled: bool = True
    simulated: bool = False

    def effective_port(self) -> int:
        return int(self.port) if self.port is not None else PROTOCOL_DEFAULT_PORTS[self.protocol]


class FixtureConfig(BaseModel):
    """A single spatially mapped LED prop/segment in the 2D/3D ELM stage.

    Can stream directly to its own ``host``/``port`` (standalone mode, backwards compatible with v2)
    OR patch onto a slice ``[start_pixel : start_pixel + led_count]`` of a shared ``ControllerConfig``
    via ``controller_id`` (ELM multi-output QuinLED mode).
    """

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=64)
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=4048, ge=1, le=65535)
    led_count: int = Field(default=144, ge=1, le=8192)
    hardware: HardwareKind = "custom"
    shape: FixtureShape = "bar"
    role: FixtureRole = "center"
    x: float = Field(default=0.0, ge=-2.5, le=2.5)
    y: float = Field(default=0.0, ge=-2.5, le=2.5)
    z: float = Field(default=0.0, ge=-2.5, le=2.5)
    angle: float = Field(default=0.0, ge=-180.0, le=180.0)
    pitch: float = Field(default=0.0, ge=-180.0, le=180.0)
    length: float = Field(default=0.85, ge=0.05, le=4.0)
    reverse: bool = False
    ddp_destination_id: int = Field(default=1, ge=1, le=250)
    enabled: bool = True
    simulated: bool = False

    # ELM v3 patching, 2D/3D geometry, pixel formats & zone routing
    controller_id: str | None = None
    start_pixel: int = Field(default=0, ge=0, le=16384)
    protocol: ProtocolKind = "ddp"
    pixel_format: PixelFormat = "rgb"
    start_universe: int = Field(default=1, ge=0, le=63999)
    sacn_priority: int = Field(default=100, ge=0, le=200)
    sacn_multicast: bool = False
    color_balance: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    white_temp: float = Field(default=0.0, ge=-1.0, le=1.0)
    suppress_duplicates: bool = True
    zones: list[str] = Field(default_factory=list)
    points: list[list[float]] = Field(default_factory=list)
    matrix_width: int = Field(default=0, ge=0, le=256)
    matrix_height: int = Field(default=0, ge=0, le=256)
    serpentine: bool = True
    xlights_start_channel: int | None = Field(default=None, ge=1)

    def effective_zones(self) -> tuple[str, ...]:
        """Normalized zone tags for this fixture (always includes ``all`` and its ``role``)."""
        seen: list[str] = ["all"]
        for tag in [self.role, *self.zones]:
            clean = str(tag).strip().lower()
            if clean and clean not in seen:
                seen.append(clean)
        if self.role in ("left", "right") and "wings" not in seen:
            seen.append("wings")
        return tuple(seen)


class LayerConfig(BaseModel):
    """One live compositing layer in the ELM multi-layer visual mixer."""

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=64)
    source_type: LayerSourceType = "program"
    program: str = "abyssal_aurora"
    canvas_shader: str = "shader_tunnel"
    media_id: str | None = None
    palette: str | None = None
    zones: list[str] = Field(default_factory=lambda: ["all"])
    blend_mode: BlendMode = "normal"
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    enabled: bool = True
    audio_stem: AudioStemKind = "full"
    speed_mult: float = Field(default=1.0, ge=0.1, le=3.0)
    reactivity_mult: float = Field(default=1.0, ge=0.0, le=2.0)


class LedFxConfig(BaseModel):
    """Optional connection settings for an external LedFx 2.x daemon (disabled by default in v3)."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:8888"
    auto_sync_wled: bool = False
    auto_push_scene_pack: bool = False


class AudioConfig(BaseModel):
    """Tier-1 Audio capture & DSP settings."""

    source: AudioSourceMode = "demo"
    device_index: int | None = None
    demo_preset: str = "deep_techno"
    sample_rate: int = 44100
    gain: float = Field(default=1.0, ge=0.1, le=4.0)
    noise_floor: float = Field(default=0.03, ge=0.0, le=0.5)
    bpm_override: float | None = Field(default=None, ge=60.0, le=200.0)
    per_band_agc: bool = True
    hpss_enabled: bool = True


class AudioAIConfig(BaseModel):
    """Tier-2 Real-time Music Context AI settings (RK3566 NPU RKNN / ONNX / DSP heuristic)."""

    enabled: bool = True
    backend: AudioAIBackendKind = "auto"
    models_dir: str = "models/audio_ai"
    hop_seconds: float = Field(default=0.45, ge=0.15, le=4.0)
    window_seconds: float = Field(default=2.5, ge=1.0, le=6.0)
    smoothing: float = Field(default=0.35, ge=0.05, le=0.95)
    vibe_steering: bool = True
    key_hue_shift: bool = False


class ShowControlConfig(BaseModel):
    """Phase-3 External show control & clock synchronization (Ableton Link / MIDI / DMX-In)."""

    link_enabled: bool = True
    link_carabiner_host: str = "127.0.0.1"
    link_carabiner_port: int = Field(default=17000, ge=1024, le=65535)
    midi_enabled: bool = True
    midi_port: str | None = None
    dmx_in_enabled: bool = False
    dmx_in_protocol: Literal["sacn", "artnet"] = "sacn"
    dmx_in_universe: int = Field(default=99, ge=0, le=63999)
    dmx_in_start_channel: int = Field(default=1, ge=1, le=500)


OscOutProfile = Literal["universal", "resolume", "elm", "qlcplus"]


class OscOutConfig(BaseModel):
    """Universal Real-Time AI OSC-Out bridge for Resolume, TouchDesigner, ELM, QLC+, etc."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=9000, ge=1024, le=65535)
    profile: OscOutProfile = "universal"
    rate_hz: float = Field(default=30.0, ge=1.0, le=60.0)
    send_instruments: bool = True
    send_audio_bands: bool = True
    send_events: bool = True


class OscConfig(BaseModel):
    """Built-in TouchOSC / OSC UDP server settings."""

    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1024, le=65535)


class HotspotConfig(BaseModel):
    """Metadata for the Radxa Zero 3W / Pi standalone AP."""

    ssid: str = "PRISM-VJ"
    gateway_ip: str = "192.168.4.1"
    channel: int = 6


class RigConfig(BaseModel):
    """Root configuration for the PRISM VJ v3 open-source ELM & AI VJ system."""

    name: str = "PRISM ELM + AI VJ Rig"
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    target_fps: int = Field(default=60, ge=15, le=90)
    engine_mode: EngineMode = "native"
    ledfx: LedFxConfig = Field(default_factory=LedFxConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    audio_ai: AudioAIConfig = Field(default_factory=AudioAIConfig)
    show_control: ShowControlConfig = Field(default_factory=ShowControlConfig)
    osc: OscConfig = Field(default_factory=OscConfig)
    osc_out: OscOutConfig = Field(default_factory=OscOutConfig)
    hotspot: HotspotConfig = Field(default_factory=HotspotConfig)
    controllers: list[ControllerConfig] = Field(default_factory=list)
    fixtures: list[FixtureConfig] = Field(default_factory=list)
    layers: list[LayerConfig] = Field(default_factory=list)
    stage_backdrop: str | None = None


def default_layers() -> list[LayerConfig]:
    """Return a clean 3-layer ELM compositor stack ready for manual or AI-steered mixing."""
    return [
        LayerConfig(
            id="layer-base",
            name="Base Stage Field",
            source_type="program",
            program="abyssal_aurora",
            zones=["all"],
            blend_mode="normal",
            opacity=1.0,
            enabled=True,
            audio_stem="full",
        ),
        LayerConfig(
            id="layer-harmonic",
            name="Vocal & Harmonic Halo",
            source_type="program",
            program="solar_corona",
            palette="biolume",
            zones=["halo", "center"],
            blend_mode="screen",
            opacity=0.0,
            enabled=True,
            audio_stem="vocals",
        ),
        LayerConfig(
            id="layer-percussive",
            name="Percussive Wing Accents",
            source_type="canvas",
            canvas_shader="shader_laser_fans",
            zones=["wings", "overhead"],
            blend_mode="add",
            opacity=0.0,
            enabled=True,
            audio_stem="percussive",
        ),
    ]


def default_demo_controllers() -> list[ControllerConfig]:
    """Return sample QuinLED physical controllers illustrating multi-output DDP patching."""
    return [
        ControllerConfig(
            id="ctrl-booth-dig2go",
            name="Booth Dig2Go",
            host="192.168.4.21",
            port=4048,
            protocol="ddp",
            hardware="dig2go",
            led_count=144,
            pixel_format="rgb",
            simulated=True,
        ),
        ControllerConfig(
            id="ctrl-wings-dignext2",
            name="Wings Dig-Next-2 (2ch)",
            host="192.168.4.22",
            port=4048,
            protocol="ddp",
            hardware="dig-next-2",
            led_count=360,
            pixel_format="rgb",
            simulated=True,
        ),
        ControllerConfig(
            id="ctrl-crown-dig2go",
            name="Crown & Arch Dig-Next-2",
            host="192.168.4.24",
            port=4048,
            protocol="ddp",
            hardware="dig-next-2",
            led_count=264,
            pixel_format="rgb",
            simulated=True,
        ),
    ]


def default_demo_fixtures() -> list[FixtureConfig]:
    """Return a balanced 5-fixture mobile VJ rig patched onto QuinLED controllers."""
    return [
        FixtureConfig(
            id="booth-dig2go",
            name="DJ Booth Bar",
            host="192.168.4.21",
            controller_id="ctrl-booth-dig2go",
            start_pixel=0,
            led_count=144,
            hardware="dig2go",
            shape="bar",
            role="center",
            zones=["center", "booth", "bass"],
            x=0.0,
            y=-0.44,
            z=0.18,
            angle=0.0,
            length=0.96,
            simulated=True,
        ),
        FixtureConfig(
            id="wing-left-dignext2",
            name="Left Wing",
            host="192.168.4.22",
            controller_id="ctrl-wings-dignext2",
            start_pixel=0,
            led_count=180,
            hardware="dig-next-2",
            shape="column",
            role="left",
            zones=["left", "wings"],
            x=-0.78,
            y=0.02,
            z=-0.08,
            angle=78.0,
            length=0.96,
            simulated=True,
        ),
        FixtureConfig(
            id="wing-right-dignext2",
            name="Right Wing",
            host="192.168.4.22",
            controller_id="ctrl-wings-dignext2",
            start_pixel=180,
            led_count=180,
            hardware="dig-next-2",
            shape="column",
            role="right",
            zones=["right", "wings"],
            x=0.78,
            y=0.02,
            z=-0.08,
            angle=-78.0,
            length=0.96,
            reverse=True,
            simulated=True,
        ),
        FixtureConfig(
            id="crown-halo",
            name="Center Halo",
            host="192.168.4.24",
            controller_id="ctrl-crown-dig2go",
            start_pixel=0,
            led_count=120,
            hardware="dig-next-2",
            shape="ring",
            role="halo",
            zones=["halo", "vocals"],
            x=0.0,
            y=0.08,
            z=-0.22,
            angle=0.0,
            length=0.42,
            simulated=True,
        ),
        FixtureConfig(
            id="arch-dig2go",
            name="Upper Arch",
            host="192.168.4.24",
            controller_id="ctrl-crown-dig2go",
            start_pixel=120,
            led_count=144,
            hardware="dig-next-2",
            shape="arc",
            role="overhead",
            zones=["overhead"],
            x=0.0,
            y=0.56,
            z=0.10,
            angle=0.0,
            length=1.06,
            simulated=True,
        ),
    ]


def default_config_path() -> Path:
    """Resolve the active rig.yaml config path inside the repo/working directory."""
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "config" / "rig.yaml"


def load_config(path: Path | str | None = None) -> tuple[RigConfig, Path]:
    """Load rig configuration from YAML, falling back to rig.example.yaml or built-in defaults."""
    target = Path(path) if path else default_config_path()
    if target.exists():
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        cfg = RigConfig.model_validate(raw)
        if not cfg.fixtures:
            cfg.fixtures = default_demo_fixtures()
            if not cfg.controllers:
                cfg.controllers = default_demo_controllers()
        if not cfg.layers:
            cfg.layers = default_layers()
        return cfg, target

    example = target.parent / "rig.example.yaml"
    if example.exists():
        raw = yaml.safe_load(example.read_text(encoding="utf-8")) or {}
        cfg = RigConfig.model_validate(raw)
        if not cfg.layers:
            cfg.layers = default_layers()
        return cfg, target

    cfg = RigConfig(
        controllers=default_demo_controllers(),
        fixtures=default_demo_fixtures(),
        layers=default_layers(),
    )
    return cfg, target


def save_config(cfg: RigConfig, path: Path | str | None = None) -> Path:
    """Persist rig configuration atomically to YAML."""
    target = Path(path) if path else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".yaml.tmp")
    data = cfg.model_dump(mode="json")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    tmp.replace(target)
    return target
