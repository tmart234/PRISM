# PRISM VJ v3 — Open-Source ELM Pixel Mapper & Real-Time AI Lighting Console

**PRISM VJ v3** is an open-source **ENTTEC LED Mapper (ELM)**-inspired pixel mapper and real-time **AI Music-Context VJ engine** engineered for the **Radxa Zero 3W (4 GB, Rockchip RK3566 NPU)** and **Raspberry Pi 5**, driving **QuinLED** (**Dig2Go**, **Dig-Next-2**, **Dig-Quad**, **Dig-Octa**) and pro eDMX rigs over **DDP**, **sACN (E1.31)**, **Art-Net 4**, and **LedFx 2.x**.

---

## Architecture

```text
  [ Phone / Desktop Web Console · TouchOSC · USB MIDI · Ableton/Pro DJ Link · DMX-In ]
                                       │
                                       ▼
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │  RADXA ZERO 3W (4GB RK3566 + 1 TOPS NPU) / RASPBERRY PI 5                   │
  │                                                                              │
  │  TIER-1 REFLEX DSP (60 Hz, <15 ms):                                          │
  │    Dual-Window FFT (4096/512) · Per-Band Mel AGC · Real-Time NumPy HPSS      │
  │    12-Bin Chromagram · Isolated Kick/Snare/Hat/Vocal Envelopes · PLL BPM     │
  │                                                                              │
  │  TIER-2 REAL-TIME MUSIC CONTEXT AI (2–4 Hz Async Worker):                    │
  │    Essentia discogs-effnet + Multi-Head Classifiers (RK3566 NPU RKNN / ONNX) │
  │    + Zero-Dependency DSP MIR Fallback → Genre · Vibe · Valence/Arousal ·     │
  │      8 Instrument Channels · Vocal Presence · Embedding Novelty Curve        │
  │                                                                              │
  │  TIER-3 SEMANTIC AI DIRECTOR + ELM MULTI-LAYER COMPOSITOR (60 FPS):          │
  │    N Live Layers (Normal/Add/Screen/Multiply/Max/Mask) · Zone Routing        │
  │    Audio-Stem Views · 8 3D Spatial Programs · 6 2D Shaders · GIF/Image Maps  │
  │    2D/3D Polylines & Serpentine Matrices · Pixel-Walk Locator ·              │
  │    Phone Camera Gray-Code Auto-Mapper                                        │
  │                                                                              │
  │  MULTI-PROTOCOL OUTPUT ROUTER (Multi-Output QuinLED Buffer Compositing):     │
  │    DDP v1 (RGB/RGBW) · sACN E1.31 (+Sync) · Art-Net 4 (+ArtSync) · LedFx     │
  └──────────────┬───────────────────────────────────────────┬───────────────────┘
                 │ DDP (4048) / sACN (5568) / Art-Net (6454) │ REST (:8888)
                 ▼                                           ▼
   ┌───────────────────────────────────────┐        ┌─────────────────┐
   │  QuinLED / WLED & Pro eDMX Nodes      │◄──DDP──│  LedFx Daemon   │
   │  • Dig2Go · Dig-Next-2 (2ch)          │        │  (Optional)     │
   │  • Dig-Quad (4ch) · Dig-Octa (8ch)    │        └─────────────────┘
   │  • ENTTEC / Advatek / Falcon eDMX     │
   └───────────────────────────────────────┘
```

---

## Key Capabilities

### Phase 1 — Open-Source ELM Pixel Mapping & Output
- **Decoupled Controllers vs. Mapped Props**: Patch multiple 2D/3D spatial shapes onto pixel offsets of a single **QuinLED Dig-Next-2**, **Dig-Quad**, or **Dig-Octa** — composited into **one** coherent UDP stream to slash 2.4 GHz Wi-Fi packet overhead.
- **Multi-Protocol Pro Output**: Native **DDP v1** (RGB888 & RGBW32), **ANSI E1.31 sACN** (unicast/multicast + E1.31 Sync), and **Art-Net 4** (ArtDmx + ArtSync), with per-controller **RGB/GRB/BGR/RGBW/GRBW** encoding, perceptual SK6812 white extraction, color-balance calibration, and duplicate-frame suppression.
- **2D / 3D Stage Geometry**: `bar`, `column`, `arc`, `ring`, `strip`, arbitrary 3D `polyline` vectors, serpentine 2D `matrix` grids, and `custom` per-LED maps — with interactive drag-mapping over an uploaded stage photo backdrop and a live physical **Pixel-Walk Locator**.
- **Multi-Layer Compositor**: Stack live layers with `Normal`, `Add`, `Screen`, `Multiply`, `Max`, and `Mask` blend modes, targeted to **Zones** (`all`, `wings`, `halo`, `center`, `overhead`, etc.) and routed to isolated **Audio Stems** (`full`, `percussive`, `harmonic`, `vocals`, `sub`, `bass`, `mid`, `high`).

### Phase 2 — Pro Audio DSP & Real-Time Vibe / Instrument / Genre AI
- **Tier-1 Reflex DSP**: 4096-pt + 512-pt dual-window FFT, per-band AGC (so heavy sub-bass kicks never crush vocals/highs), real-time NumPy **HPSS** (Harmonic-Percussive Separation), **12-bin Chromagram**, and 6 built-in musical groove presets for hardware-free testing.
- **Tier-2 Music Context AI (`prism_vj/audio_ai.py`)**: Runs asynchronously without jittering the 60 FPS LED loop. Auto-selects:
  1. **Radxa Zero 3W RK3566 NPU (`rknnlite`)** running FP16 `discogs-effnet-rk3566.rknn` (~20–40 ms, near-zero CPU).
  2. **ONNX Runtime CPU** running Essentia `discogs-effnet` + shared multi-head classifiers (`genre_discogs400`, `mtg_jamendo_instrument`, `mtg_jamendo_moodtheme`, `voice_instrumental`, `danceability`).
  3. **DSP MIR Heuristic Fallback** (zero external downloads needed — works immediately on first boot!).
- **Tier-3 Semantic AI Director (`prism_vj/conductor.py`)**: Steers palettes, program pools, embedding-novelty track transitions, and live vocal/percussive ELM layer opacities across zones.

### Phase 3 — Live Media, xLights Interop, Show Control & Mac → Radxa Sync
- **2D Procedural Shaders & Animated GIF/Image Mapping**: 6 built-in 2D stage shaders (`Hyper Tunnel`, `Laser Fans`, `Liquid Caustics`, `Cyber Matrix`, `Prism Mandala`, `Chrome Ripples`) plus Pillow image/GIF uploads bilinearly pixel-mapped onto every fixture.
- **Open-Source xLights Capability (Zero FPP Required)**:
  - Import **`xlights_rgbeffects.xml`** + **`xlights_networks.xml`** (DDP, E1.31/sACN, Art-Net; Single Line, Arches, Circle, Matrix, Poly Line, Tree, Star, Custom CSV models; `!Controller:ch`, `#Uni:ch`, and `>Model:ch` channel chaining) directly into PRISM's 3D ELM stage.
  - Export any PRISM stage back to valid **`xlights_networks.xml`** + **`xlights_rgbeffects.xml`**.
  - Native **`.fseq` v1 & v2 sequence player** (uncompressed, zlib, sparse ranges, and optional zstd) running inside PRISM's 60 FPS loop — preview live on Mac, stream straight to QuinLEDs on Radxa Zero 3W, and even **blend `.fseq` sequences with PRISM's live AI layers** (`Normal`, `Add`, `Screen`, `Max`, `Multiply`).
- **Mac Studio GUI & One-Click Push to Radxa**:
  - Launch **`prism-vj --studio`** on your Mac to open the full desktop GUI (visual drag-mapper, stage photo backdrop, 60 FPS simulator, xLights deck, and one-click **`PUSH TO RADXA`** button).
  - Or push straight from Terminal / an xLights show folder with **`prism-push`** (`.prism.json` bundles, live Mac Studio session, `xlights_rgbeffects.xml` + `xlights_networks.xml`, and `.fseq` files).
- **Universal AI OSC-Out Bridge (`prism_vj/osc_out.py`)**: Stream live Genre, Vibe, Valence/Arousal, 8 Instrument probabilities, HPSS, Chromagram Key, BPM, and Beat/Drop events to Resolume Arena, TouchDesigner, QLC+, or ENTTEC ELM.
- **Phone Camera Gray-Code Auto-Mapper**: Flashes structured-light binary Gray-code frames over DDP/sACN/Art-Net and decodes exact 2D LED coordinates for irregular sculptures or room installs.
- **Pro Show Control & Clock Lock**:
  - **Ableton Link / Pioneer Pro DJ Link** via Carabiner TCP (`:17000`) for ~1 ms beat/bar lock.
  - **USB MIDI Controllers** (`mido` / `python-rtmidi`) mapped out-of-the-box for APC Mini / Launchpad faders & pads.
  - **DMX / sACN / Art-Net Console Input** (12-channel PRISM DMX personality for venue lighting desks).
  - **TouchOSC / OSC UDP (:8000)** including `/prism/layer/*/opacity` and legacy `/ledfx/*` routes.

---

## Mac Studio Workflow (Layout, Test at 60 FPS & Push to Radxa)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"

# Opens the full PRISM Studio GUI on your Mac (chromeless app window if Chrome/Brave/Edge is installed)
prism-vj --studio
```

1. **Map & Test on Mac**: Drag props over a stage photo in the **`ELM STAGE`** tab, import an xLights layout (`xlights_rgbeffects.xml` + `xlights_networks.xml`), upload `.fseq` sequences or GIFs, and preview at 60 FPS with built-in club grooves (or toggle any QuinLED controller to Live IP to test real LEDs on your desk).
2. **Push to Radxa Zero 3W**:
   - **From the Mac GUI**: Open **`ELM STAGE → MAC ↔ RADXA SHOW BUNDLE SYNC`**, enter `http://prism-vj.local:8080` (or `http://192.168.4.1:8080`), keep *"Convert simulated preview props to Live IP"* checked, and click **`PUSH TO RADXA`**.
   - **From Mac Terminal (`prism-push`)**:
     ```bash
     # Push your active Mac Studio session → Radxa
     prism-push --from-studio http://127.0.0.1:8080 --target http://prism-vj.local:8080

     # Or push directly from an xLights Show Folder + play a .fseq sequence on Radxa
     prism-push --xlights-dir ~/Documents/xLightsShow --fseq ~/Documents/xLightsShow/drop.fseq --play --target http://prism-vj.local:8080
     ```

### Optional: Install Real-Time Neural Audio AI Models (`discogs-effnet`)

```bash
# Install ONNX Runtime (Pi 5 / Radxa CPU / Mac)
pip install -e ".[ai]"

# Download Essentia discogs-effnet + Genre/Instrument/Mood/Voice ONNX heads (~24 MB)
.venv/bin/python scripts/setup_audio_ai.py

# (Optional — on an x86-64 Linux PC with rknn-toolkit2) Compile for Radxa Zero 3W RK3566 NPU:
python3 scripts/setup_audio_ai.py --export-rknn --target rk3566
# Then copy models/audio_ai/discogs-effnet-rk3566.rknn onto your Radxa Zero 3W!
```

---

## Deploying on Radxa Zero 3W (4 GB) or Raspberry Pi 5

```bash
git clone https://github.com/tmart234/pi_5_ledfx.git
cd pi_5_ledfx
chmod +x scripts/install.sh scripts/setup_hotspot.sh scripts/wled_provision.py scripts/setup_audio_ai.py scripts/push_to_radxa.py
./scripts/install.sh          # Full install (+ optional --no-ledfx)
./scripts/setup_hotspot.sh    # Optional standalone 2.4 GHz AP "PRISM-VJ"
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```
