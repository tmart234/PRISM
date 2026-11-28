"""Configuration models, hardware profiles, and YAML persistence for PRISM VJ."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

HardwareKind = Literal["dig2go", "dig-next-2", "dig-quad", "dig-uno", "custom"]
FixtureShape = Literal["bar", "column", "arc", "ring", "strip"]
FixtureRole = Literal["center", "left", "right", "halo", "overhead", "accent"]
EngineMode = Literal["native", "ledfx", "hybrid"]
AudioSourceMode = Literal["demo", "live", "browser"]

HARDWARE_PROFILES: dict[str, dict[str, object]] = {
    "dig2go": {
        "label": "QuinLED Dig2Go",
        "voltage": "5V USB-C",
        "max_ma": 2500,
        "default_leds": 144,
        "channels": 1,
        "notes": "Portable USB-C ESP32 WLED node — ideal for booth bars, totems, backpacks",
    },
    "dig-next-2": {
        "label": "QuinLED Dig-Next-2",
        "voltage": "5-48V",
        "max_ma": 10000,
        "default_leds": 300,
        "channels": 2,
        "notes": "Dual-output level-shifted ESP32 WLED controller for stage wings, trusses & high-density strips",
    },
    "dig-quad": {
        "label": "QuinLED Dig-Quad",
        "voltage": "5-24V",
        "max_ma": 15000,
        "default_leds": 480,
        "channels": 4,
        "notes": "4-channel ESP32 WLED controller for multi-segment installations",
    },
    "dig-uno": {
        "label": "QuinLED Dig-Uno",
        "voltage": "5-24V",
        "max_ma": 10000,
        "default_leds": 300,
        "channels": 2,
        "notes": "Compact dual-pin ESP32 WLED controller",
    },
    "custom": {
        "label": "Custom WLED ESP32",
        "voltage": "5-24V",
        "max_ma": 4000,
        "default_leds": 120,
        "channels": 1,
        "notes": "Any WLED 0.14+ ESP32/ESP8266 node with DDP over UDP 4048",
    },
}


class FixtureConfig(BaseModel):
    """A single WLED IP-streaming LED fixture in the spatial stage."""

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=64)
    host: str = Field(..., min_length=1)
    port: int = Field(default=4048, ge=1, le=65535)
    led_count: int = Field(default=144, ge=1, le=2048)
    hardware: HardwareKind = "custom"
    shape: FixtureShape = "bar"
    role: FixtureRole = "center"
    x: float = Field(default=0.0, ge=-1.5, le=1.5)
    y: float = Field(default=0.0, ge=-1.5, le=1.5)
    angle: float = Field(default=0.0, ge=-180.0, le=180.0)
    length: float = Field(default=0.85, ge=0.1, le=2.0)
    reverse: bool = False
    ddp_destination_id: int = Field(default=1, ge=1, le=250)
    enabled: bool = True
    simulated: bool = False


class LedFxConfig(BaseModel):
    """Connection settings for the local/LAN LedFx instance."""

    enabled: bool = True
    base_url: str = "http://127.0.0.1:8888"
    auto_sync_wled: bool = False
    auto_push_scene_pack: bool = False


class AudioConfig(BaseModel):
    """Audio capture & DSP settings."""

    source: AudioSourceMode = "demo"
    device_index: int | None = None
    demo_preset: str = "deep_techno"
    sample_rate: int = 44100
    gain: float = Field(default=1.0, ge=0.1, le=4.0)
    noise_floor: float = Field(default=0.03, ge=0.0, le=0.5)
    bpm_override: float | None = Field(default=None, ge=60.0, le=200.0)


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
    """Root configuration for the PRISM VJ system."""

    name: str = "PRISM Mobile Rig"
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    target_fps: int = Field(default=60, ge=15, le=90)
    engine_mode: EngineMode = "native"
    ledfx: LedFxConfig = Field(default_factory=LedFxConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    osc: OscConfig = Field(default_factory=OscConfig)
    hotspot: HotspotConfig = Field(default_factory=HotspotConfig)
    fixtures: list[FixtureConfig] = Field(default_factory=list)


def default_demo_fixtures() -> list[FixtureConfig]:
    """Return a balanced 5-fixture mobile VJ rig ready for instant visual preview or real IP swap."""
    return [
        FixtureConfig(
            id="booth-dig2go",
            name="DJ Booth Bar",
            host="192.168.4.21",
            led_count=144,
            hardware="dig2go",
            shape="bar",
            role="center",
            x=0.0,
            y=-0.44,
            angle=0.0,
            length=0.96,
            simulated=True,
        ),
        FixtureConfig(
            id="wing-left-dignext2",
            name="Left Wing",
            host="192.168.4.22",
            led_count=180,
            hardware="dig-next-2",
            shape="column",
            role="left",
            x=-0.78,
            y=0.02,
            angle=78.0,
            length=0.96,
            simulated=True,
        ),
        FixtureConfig(
            id="wing-right-dignext2",
            name="Right Wing",
            host="192.168.4.23",
            led_count=180,
            hardware="dig-next-2",
            shape="column",
            role="right",
            x=0.78,
            y=0.02,
            angle=-78.0,
            length=0.96,
            reverse=True,
            simulated=True,
        ),
        FixtureConfig(
            id="crown-halo",
            name="Center Halo",
            host="192.168.4.24",
            led_count=120,
            hardware="custom",
            shape="ring",
            role="halo",
            x=0.0,
            y=0.08,
            angle=0.0,
            length=0.42,
            simulated=True,
        ),
        FixtureConfig(
            id="arch-dig2go",
            name="Upper Arch",
            host="192.168.4.25",
            led_count=144,
            hardware="dig2go",
            shape="arc",
            role="overhead",
            x=0.0,
            y=0.56,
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
        return cfg, target

    example = target.parent / "rig.example.yaml"
    if example.exists():
        raw = yaml.safe_load(example.read_text(encoding="utf-8")) or {}
        cfg = RigConfig.model_validate(raw)
        return cfg, target

    cfg = RigConfig(fixtures=default_demo_fixtures())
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
