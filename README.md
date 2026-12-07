# PRISM VJ — Mobile IP-Streaming WLED & LedFx Visual System

**PRISM VJ** is a complete ground-up revamp of this repository into a portable, phone-controlled mobile VJ lighting system built for a **Radxa Zero 3W** (or **Raspberry Pi 5 / any Linux SBC**) streaming over the IP layer to **WLED** controllers (**QuinLED Dig2Go**, **QuinLED Dig-Next-2**, **Dig-Quad**, and custom ESP32 nodes) with deep **LedFx 2.x** integration.

No brittle GPIO kernel-module hacks. Everything speaks clean **IP / UDP DDP (port 4048)**, **WLED JSON**, **LedFx REST**, **WebSockets**, and **OSC**.

---

## Architecture

```text
  [ Phone Browser PWA / TouchOSC ]
          │  Wi-Fi (Standalone 2.4GHz AP "PRISM-VJ" or Venue LAN)
          ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  RADXA ZERO 3W / PI 5  (PRISM VJ Core — Python / FastAPI / NumPy)  │
  │                                                                     │
  │  • Audio DSP (USB Mic / Line-In / Phone Mic WS / Club Groove Synth) │
  │    32-band FFT + AGC + Spectral Flux Beat/BPM + Phrase Bar Counter  │
  │  • Auto-VJ Musical Director (AMBIENT / GROOVE / BUILDUP / DROP)     │
  │  • 8 Spatial Multi-Fixture Generative Engines + 8 Cinema Palettes   │
  │  • Tactile FX Overlays (Drop Hit, Blinder, 1/16 Strobe, Freeze)     │
  │  • LedFx 2.x Orchestrator (Scenes, Virtuals, Oneshots, WLED Sync)   │
  │  • Built-in OSC UDP Server (port 8000 — TouchOSC compatible)        │
  └───────────────┬─────────────────────────────────────┬───────────────┘
                  │ DDP v1 (UDP 4048, RGB888, 480px/pkt)│ REST API (:8888)
                  ▼                                     ▼
   ┌─────────────────────────────────┐         ┌───────────────────┐
   │  WLED Nodes over 2.4 GHz IP     │◄──DDP───│   LedFx Daemon    │
   │  • QuinLED Dig2Go (USB-C 5V)    │         │  (Audio Effects,  │
   │  • QuinLED Dig-Next-2 (5–48V)   │         │   Virtuals,       │
   │  • Custom ESP32 Strips & Halos  │         │   Scenes & Presets│
   └─────────────────────────────────┘         └───────────────────┘
```

### Three Clean Engine Modes (Zero UDP 4048 Contention)

1. **`NATIVE`** — PRISM's NumPy-accelerated 60 FPS spatial engine renders unified light fields across every fixture's 2D stage coordinates and streams pure **DDP v1 packets (UDP 4048)** directly to each WLED node. LedFx virtuals are automatically paused so packets never collide.
2. **`LEDFX`** — LedFx owns DDP streaming to your WLED nodes, while PRISM acts as your phone-first performance deck + Auto-VJ conductor: triggering LedFx scenes on drops/breakdowns, firing `/api/virtuals_tools` oneshot flashes, and modulating live virtual brightness/speed/blur.
3. **`HYBRID`** — Runs PRISM's live spatial preview and native cues alongside LedFx scene & oneshot triggers.

---

## Quickstart (Test Locally Right Now — Zero Hardware Needed)

Out of the box, PRISM boots with a 5-fixture simulated mobile stage (**Dig2Go DJ Booth Bar**, twin **Dig-Next-2 Wings**, **Center Halo**, **Upper Arch**) driven by a built-in phrase-aware Club Groove Synthesizer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
prism-vj
```

Open **`http://localhost:8080`** (or `http://<radxa-ip>:8080` from your phone).

---

## Deploying on a Radxa Zero 3W or Raspberry Pi 5

### 0. Headless SD Card Setup (Radxa Zero 3W)

PRISM VJ and LedFx 2.x require **Python 3.11+**, so flash the official **Radxa OS Debian 12 Bookworm (`rsdk-b1` or newer)** image rather than the legacy Bullseye (`b6`) CLI build:

1. Flash `radxa-zero3_bookworm_kde_b1.output_512.img.xz` to your microSD card.
2. Mount partition 1 (the 16 MB FAT `/config` partition) and add these lines to `before.txt` right before `remove_packages`:
   ```text
   update_hostname prism-vj
   disable_service gdm3
   disable_service display-manager
   enable_service ssh
   connect_wi-fi YOUR_SSID YOUR_PASSWORD
   ```
   *(Note: Radxa's `before.txt` parser splits on spaces, so SSID/password cannot contain spaces. `before.txt` is automatically deleted after first boot.)*
3. Boot the board (first boot takes ~60–90s to expand the filesystem), SSH in as `radxa@prism-vj.local` (default password `radxa`), and lock in headless mode + optional USB-C OTG Ethernet:
   ```bash
   sudo systemctl set-default multi-user.target
   sudo systemctl enable --now radxa-ncm@fcc00000.usb.service
   ```

### 1. Install PRISM VJ + LedFx + Systemd Services

```bash
git clone https://github.com/tmart234/pi_5_ledfx.git
cd pi_5_ledfx
chmod +x scripts/install.sh scripts/setup_hotspot.sh scripts/wled_provision.py
./scripts/install.sh
```

> Running on a 1 GB RAM Radxa Zero 3W without LedFx? Pass `./scripts/install.sh --no-ledfx`.

### 2. Optional: Standalone 2.4 GHz Mobile Wi-Fi Hotspot

Take your rig anywhere (forest, warehouse, rooftop, festival camp) with no router:

```bash
./scripts/setup_hotspot.sh "PRISM-VJ" "prismLights2026"
```

- Explicitly uses **2.4 GHz (`band=bg`)** so **ESP32 WLED** boards (Dig2Go, Dig-Next-2, etc.) connect reliably.
- Disables Wi-Fi power-save to eliminate DDP packet jitter.
- Point your WLED controllers to `PRISM-VJ`, connect your phone, and open **`http://192.168.4.1:8080`**.

### 3. Auto-Discover & Optimize WLED Fixtures

From the phone UI (**RIG & AUDIO → AUTO-DISCOVER**) or via CLI:

```bash
.venv/bin/python scripts/wled_provision.py --optimize --replace-sim --sync-ledfx --push-scenes
```

This discovers `_wled._tcp.local.` devices, disables WLED Wi-Fi sleep, configures safe hardware power limits (`2500 mA` for USB-C Dig2Go, `10000 mA` for Dig-Next-2), updates `config/rig.yaml`, registers them in LedFx, and pushes PRISM's 6 curated VJ scenes into LedFx.

---

## Generative Programs & Cinema Palettes

| Program | Category | Visual Signature |
| :--- | :--- | :--- |
| **Abyssal Aurora** | Hypnotic | Domain-warped luminous ribbons breathing with sub-bass & high-band shimmer |
| **Plasma Cathedral** | Kinetic | Standing-wave harmonic interference with kick-launched radial shockwaves |
| **Kinetic Embers** | Organic | Rising particle-physics sparks ejected from stage floor on drum transients |
| **Prism Pendulum** | Hypnotic | BPM-locked coupled pendulum braids converging and refracting every 4 bars |
| **Sub Horizon** | Bass | Symmetrical molten bass core expanding outward through crystalline spectrum caustics |
| **Neural Pulse** | Kinetic | Synaptic wave packets racing sequentially across fixtures & firing on beats |
| **Velvet Strobe** | Club | Architectural sculpted beam sweeps & rhythmic beat shutters |
| **Solar Corona** | Drop | Rotating eclipse flares & turbulent arcs driven by spectral centroid |

All 8 palettes (**Solar Flare**, **Biolume**, **Infrared**, **Glacier**, **Acid Citrus**, **Dune Gold**, **Ultraviolet**, **Monolith**) crossfade smoothly with perceptual LED gamma correction.

---

## TouchOSC / OSC Control (UDP Port 8000)

PRISM includes a built-in async OSC server (no virtual MIDI kernel modules needed) supporting both modern `/prism/*` paths and legacy `/ledfx/*` paths:

- `/prism/brightness` `(0.0..1.0)` — Master intensity (also `/ledfx/master/brightness`)
- `/prism/speed` `(0.0..1.0)` — Motion speed (also `/ledfx/effect/speed`)
- `/prism/reactivity` `(0.0..1.0)` — Audio reactivity (also `/ledfx/bass/reactivity`)
- `/prism/trail` `(0.0..1.0)` — Liquid trail / blur (also `/ledfx/effect/blur`)
- `/prism/xy` `(x, y)` — Simultaneous speed & reactivity XY pad
- `/prism/program/<id>` — Switch generative program (e.g. `/prism/program/plasma_cathedral`)
- `/prism/palette/<id>` — Smooth-blend palette (e.g. `/prism/palette/biolume`)
- `/prism/fx/drop`, `/prism/fx/blinder`, `/prism/fx/strobe`, `/prism/fx/freeze`, `/prism/fx/blackout`
- `/prism/bpm/tap` — Manual Tap Tempo
- `/prism/auto_vj` `(0|1)` — Arm / disarm Auto-VJ Conductor

---

## Development & Tests

```bash
.venv/bin/pytest -v
```
