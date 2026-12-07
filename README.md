# PRISM VJ — Open-Source Spatial Pixel Mapper & Real-Time AI Lighting Console

> **Two questions that started this project:**
>
> 1. *Why should a lighting rig have to choose between a \$1,000 proprietary desktop pixel mapper that only knows how to flash on a bass threshold—or a tiny Wi-Fi LED script that blinks blindly with zero awareness of stage geometry, song genre, vocals, or drops?*
> 2. *What if you could lay out and simulate your entire 2D/3D LED stage on your Mac in five minutes, then push the whole show onto a \$25 pocket-sized **Radxa Zero 3W** that listens to the music like a real VJ, drives **QuinLED / WLED & pro eDMX** rigs at 60 FPS, plays **xLights** shows natively, and stays **100% open source**?*

**PRISM VJ** is an open-source, **ENTTEC LED Mapper (ELM)**-inspired spatial pixel mapper and **real-time AI music-context VJ engine** built for **Radxa Zero 3W (4 GB, RK3566 NPU)**, **Raspberry Pi 5**, and **macOS / Linux Studio workstations**—driving **QuinLED** (**Dig2Go**, **Dig-Next-2**, **Dig-Quad**, **Dig-Octa**), WLED, and pro eDMX hardware over **DDP**, **sACN (E1.31)**, and **Art-Net 4**.

---

## Why PRISM Exists

Most DIY and mobile LED rigs hit a wall fast:
- **Basic audio-reactive LED controllers** only see raw amplitude or simple FFT bars. A booming kick drum drowns out vocals, every strip runs the same 1D effect, and a hypnotic deep-techno groove gets treated the same as a euphoric vocal breakdown.
- **Commercial pixel mappers** (ENTTEC ELM, MadMapper, Resolume) have great 2D/3D spatial mapping and multi-layer compositing—but they are closed-source, expensive, tied to a laptop, and still lack real-time musical semantics.
- **Holiday / show-player stacks** (xLights + FPP) are fantastic for pre-sequenced timelines, but aren't built for live improvised club sets, real-time AI vibe steering, or blending live generative layers with `.fseq` cues.

**PRISM VJ fuses all three worlds into one lightweight, zero-bloat open-source runtime:**
1. **Map visually on your Mac** (over a photo of your stage, via drag-and-drop, camera Gray-code auto-mapping, or imported **xLights XML**).
2. **Test at 60 FPS without hardware** (6 built-in club music grooves, live `.fseq` preview, or live DDP/sACN to a QuinLED on your desk).
3. **Push to a pocket Radxa Zero 3W** in one click—then leave your laptop in your bag and run the gig from your phone, MIDI controller, TouchOSC, Ableton/CDJ Link, or completely hands-free under the **AI Lighting Director**.

| Capability | WLED Sound-Reactive | LedFx | xLights + FPP | ENTTEC ELM | **PRISM VJ** |
|---|:---:|:---:|:---:|:---:|:---:|
| 100% Open Source | ✅ | ✅ | ✅ | ❌ | **✅** |
| 2D/3D Spatial Stage Mapping & Multi-Layer Blend Modes | ❌ | Limited | Sequenced | ✅ | **✅** |
| Multi-Output QuinLED Compositing (DDP + sACN + Art-Net + RGBW) | On-chip | DDP/sACN | ✅ | ✅ | **✅** |
| Real-Time HPSS + Genre / Vibe / 8-Instrument AI (RK3566 NPU / ONNX) | ❌ | ❌ | ❌ | ❌ | **✅** |
| Native `.fseq` v1/v2 Playback + xLights XML Import/Export | ❌ | ❌ | ✅ | ❌ | **✅ (FPP-free + AI blend)** |
| Mac Studio GUI → 1-Click Headless Radxa Push | ❌ | ❌ | FPP Connect | ❌ | **✅ (`--studio` & `prism-push`)** |
| Universal Real-Time AI OSC-Out Bridge (Resolume / TD / QLC+ / ELM) | ❌ | ❌ | ❌ | ❌ | **✅** |

---

## Architecture

```text
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  MAC / LAPTOP STUDIO (`prism-vj --studio`)   ── 1-Click Push / CLI ──┐    │
  │  Drag-Map over Stage Photo · 60 FPS Simulator · xLights XML & .fseq  │    │
  └──────────────────────────────────────────────────────────────────────┼────┘
                                                                         ▼
  [ Phone / Tablet PWA · TouchOSC (UDP 8000) · USB MIDI · Ableton/CDJ Link · DMX-In ]
                                         │
                                         ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  RADXA ZERO 3W (4 GB RK3566 + 1 TOPS NPU) / RASPBERRY PI 5                │
  │                                                                            │
  │  TIER-1 REFLEX DSP (60 Hz, <1 ms):                                         │
  │    Zero-Alloc Circular Ring Buffers · Dual-Window FFT (4096 @ 30Hz +       │
  │    512 @ 60Hz) · Matrix Band Projection · Per-Band Mel AGC ·               │
  │    Real-Time NumPy HPSS (Percussive/Harmonic + Kick/Snare/Hat/Vocals) ·    │
  │    12-Bin Chromagram · Phase-Locked BPM + Ableton/Pro DJ Link Sync         │
  │                                                                            │
  │  TIER-2 REAL-TIME MUSIC CONTEXT AI (2–4 Hz Async Background Thread):       │
  │    Essentia discogs-effnet + Multi-Head Classifiers (RK3566 NPU RKNN or    │
  │    ONNX CPU) + Zero-Dependency DSP MIR Fallback                            │
  │    → Genre · Vibe · Valence/Arousal · 8 Instruments · Vocals · Novelty     │
  │                                                                            │
  │  TIER-3 SEMANTIC AI DIRECTOR + BATCHED ELM COMPOSITOR (60 FPS):            │
  │    Single-Pass Flat-Stage NumPy Renderer · Zone Sub-Batching ·             │
  │    10-Bit Gamma LUT · N Blend Layers (Normal/Add/Screen/Multiply/Max/Mask) │
  │    8 3D Spatial Programs · 6 2D Shaders · GIF/Image Maps ·                 │
  │    Native xLights .fseq v1/v2 Deck · Pixel-Walk Locator · Camera Auto-Map  │
  │                                                                            │
  │  MULTI-PROTOCOL OUTPUT ROUTER + UNIVERSAL AI OSC-OUT:                      │
  │    DDP v1 (RGB/RGBW) · sACN E1.31 (+Sync) · Art-Net 4 (+ArtSync)           │
  │    Duplicate Suppression (0.9s Keepalive) · AI OSC-Out (UDP 9000)          │
  └───────────────┬──────────────────────────────────────────┬─────────────────┘
                  │ DDP (4048) / sACN (5568) / Art-Net (6454)│ OSC-Out (9000)
                  ▼                                          ▼
    ┌───────────────────────────────────────┐    ┌─────────────────────────────┐
    │  QuinLED / WLED & Pro eDMX Nodes      │    │  Resolume · TouchDesigner   │
    │  • Dig2Go · Dig-Next-2 (2ch)          │    │  QLC+ · ENTTEC ELM · Custom │
    │  • Dig-Quad (4ch) · Dig-Octa (8ch)    │    │  (Real-Time AI Semantics!)  │
    │  • Any WLED / Falcon / Advatek Node   │    └─────────────────────────────┘
    └───────────────────────────────────────┘
```

---

## Core Capabilities

### 1. Spatial 2D/3D ELM Pixel Mapping & Pro Multi-Protocol Output
- **Decoupled Physical Controllers vs. Spatial Props**: Patch multiple 2D/3D props onto pixel offsets of a single **QuinLED Dig-Next-2**, **Dig-Quad**, or **Dig-Octa**. PRISM composites them into **one** coherent UDP stream per controller to keep 2.4 GHz Wi-Fi rock-solid.
- **Native DDP v1, sACN (E1.31), and Art-Net 4**: Per-controller **RGB / GRB / BGR / RGBW / GRBW** encoding, perceptual SK6812 white extraction (`W = min(R,G,B)` with white-temp tuning), color calibration, E1.31/ArtSync latching, and duplicate-frame suppression with 0.9 s WLED keepalive.
- **Rich Stage Geometry**: `bar`, `column`, `strip`, `arc`, `ring`, arbitrary 3D `polyline` vectors, serpentine 2D `matrix` grids, and exact per-LED `custom` maps—drag-mappable over a stage photo backdrop, with a live physical **Pixel-Walk Locator** and a **Phone Camera Gray-Code Auto-Mapper** for irregular sculptures.
- **Multi-Layer Compositor**: Stack live layers with `Normal`, `Add`, `Screen`, `Multiply`, `Max`, and `Mask` blend modes, targeted to **Zones** (`all`, `wings`, `halo`, `center`, `overhead`, custom tags) and driven by isolated **Audio Stems** (`full`, `percussive`, `harmonic`, `vocals`, `sub`, `bass`, `mid`, `high`).
- **2D Shaders & Animated GIFs**: 6 built-in 2D stage shaders (`Hyper Tunnel`, `Laser Fans`, `Liquid Caustics`, `Cyber Matrix`, `Prism Mandala`, `Chrome Ripples`) plus Pillow PNG/JPEG/animated GIF uploads sampled via cached bilinear weights onto every LED.

### 2. Real-Time Musical Intelligence (Not Just Amplitude)
- **Tier-1 Reflex DSP** (`prism_vj/audio.py`): Dual-window FFT (4096-pt for crisp sub/chroma + 512-pt for transient snap), Per-Band Mel AGC (heavy bass kicks never crush vocals or highs), real-time NumPy **HPSS** separating percussive hits from harmonic sustain, 12-bin chromagram key detection, and 6 built-in club grooves for hardware-free prototyping.
- **Tier-2 Music Context AI** (`prism_vj/audio_ai.py`): Runs asynchronously in a background thread so the 60 FPS LED loop never jitters. Auto-selects:
  1. **Radxa Zero 3W RK3566 NPU (`rknnlite`)** — FP16 `discogs-effnet-rk3566.rknn` (~20–40 ms, near-zero CPU).
  2. **ONNX Runtime CPU** — Essentia `discogs-effnet` + multi-head classifiers (`genre_discogs400`, `mtg_jamendo_instrument`, `mtg_jamendo_moodtheme`, `voice_instrumental`, `danceability`).
  3. **Zero-Dependency DSP MIR Fallback** — works out of the box on first boot with zero downloads.
- **Tier-3 Semantic AI Director** (`prism_vj/conductor.py`): Automatically evolves palettes and programs on phrase downbeats and embedding-novelty track transitions, triggers synchronized drop shockwaves, and continuously steers zone layers (blooming vocal halos during breakdowns while firing percussive wings on drops).

### 3. Open-Source xLights Interoperability (Zero FPP Needed)
- **Bidirectional XML Layouts**: Import `xlights_rgbeffects.xml` + `xlights_networks.xml` (DDP, E1.31/sACN, Art-Net; Single Line, Arches, Circle, Matrix, Poly Line, Tree, Star, Custom CSV grids; `!Controller:ch`, `#Uni:ch`, `>Model:ch` channel chaining) directly into PRISM—or export your PRISM stage back to valid xLights XML.
- **Native `.fseq` v1 & v2 Sequence Deck** (`prism_vj/xlights.py`): Plays uncompressed, multi-block `zlib`, sparse-range, and optional `zstd` `.fseq` files directly inside PRISM's 60 FPS loop. Preview them on your Mac, push them to your Radxa inside `.prism.json` bundles, and even **blend `.fseq` timelines with PRISM's live AI layers** (`Normal`, `Add`, `Screen`, `Max`, `Multiply`).

### 4. Universal AI OSC-Out Bridge & Pro Show Control
- **Universal AI OSC-Out** (`prism_vj/osc_out.py`): Broadcast PRISM's real-time Genre, Vibe, Valence/Arousal, 8 Instrument channels, HPSS, Key, BPM, and Beat/Drop impulses over zero-dependency OSC 1.0 UDP (`universal`, `resolume`, `qlcplus`, and `elm` profiles).
- **Zero-Dependency Control Inputs**: Built-in UDP OSC-In (`:8000`, zero external dependencies), Ableton Link / Pioneer Pro DJ Link via Carabiner (`:17000`), USB MIDI (`mido`, pre-mapped for APC Mini / Launchpad), 12-channel sACN/Art-Net DMX-In for venue lighting desks, and optional opt-in LedFx 2.x orchestration.

---

## Performance & Efficiency

PRISM is engineered in vectorized Python/NumPy so it stays trivial to install (`pip install -e .`) across Apple Silicon Macs, Radxa ARM64, and Raspberry Pi 5—no Rust toolchain or binary wheel matrix required—while holding locked **60 FPS** even on large rigs:
- **Single-pass flat-stage batching**: All fixtures render in one contiguous NumPy stage buffer, with zone sub-batching skipping untouched pixels completely.
- **Zero-allocation real-time audio callbacks**: Circular write-pointer ring buffers (`~0.005 ms`) prevent ALSA dropouts on SBCs.
- **10-bit precomputed Gamma + Brightness LUT** & **cached bilinear media weights**: Eliminates per-pixel `pow()` and coordinate recomputation.
- **Measured hot-loop timings** (Xeon 2.3 GHz VM; scales cleanly within 16.67 ms at 60 FPS on Radxa Zero 3W Cortex-A55):
  - Live Audio DSP (dual-window FFT + HPSS + chroma): **`0.63 ms`**
  - 768 px 3-layer ELM render (with 2D shader): **`1.52 ms`**
  - 4,096 px full-stage 3-layer ELM render (with 2D shader): **`2.17 ms`**
  - 4,096 px RGBW DDP output routing: **`0.23 ms`**
  - 4,096 px RGBW `.fseq` frame application: **`0.12 ms`**

---

## Quickstart

### A. Mac / Laptop Studio (Layout, 60 FPS Testing & Push to Radxa)

```bash
git clone https://github.com/tmart234/pi_5_ledfx.git
cd pi_5_ledfx
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"

# Launches PRISM locally and opens the Studio GUI window automatically
prism-vj --studio
```

1. **Map & Preview**: Open the **`ELM STAGE`** tab to upload a stage photo, drag-map props, import xLights XML, or load `.fseq` / GIF clips. Preview live at 60 FPS in **`PERFORM`** using the 6 built-in club grooves (or flip any controller to `GO LIVE IP` to test real QuinLED strips on your desk).
2. **Push to Radxa Zero 3W**:
   - **From the Mac GUI**: In **`ELM STAGE → MAC ↔ RADXA SHOW BUNDLE SYNC`**, enter `http://prism-vj.local:8080` (or `http://192.168.4.1:8080`), keep *"Convert simulated preview props to Live IP"* checked, and click **`PUSH TO RADXA`**.
   - **From Mac Terminal (`prism-push`)**:
     ```bash
     # Push your active Mac Studio session → Radxa
     prism-push --from-studio http://127.0.0.1:8080 --target http://prism-vj.local:8080

     # Push an exported .prism.json bundle → Radxa
     prism-push --bundle my-stage.prism.json --target http://prism-vj.local:8080

     # Push directly from an xLights Show Folder + auto-play a .fseq on Radxa
     prism-push --xlights-dir ~/Documents/xLightsShow \
       --fseq ~/Documents/xLightsShow/drop.fseq --play \
       --target http://prism-vj.local:8080
     ```

### B. Headless Gig Box on Radxa Zero 3W (4 GB) or Raspberry Pi 5

```bash
git clone https://github.com/tmart234/pi_5_ledfx.git
cd pi_5_ledfx
chmod +x scripts/*.sh scripts/*.py

./scripts/install.sh              # Lean native PRISM VJ v3 + systemd + mDNS
# Optional flags:
#   ./scripts/install.sh --with-ai     # + ONNX Runtime & Essentia discogs-effnet models
#   ./scripts/install.sh --with-ledfx  # + optional LedFx 2.x daemon (opt-in)

./scripts/setup_hotspot.sh        # Optional standalone 2.4 GHz AP ("PRISM-VJ" @ 192.168.4.1)
```

Then open **`http://prism-vj.local:8080`** (or **`http://192.168.4.1:8080`** on the mobile hotspot) from your phone, tablet, or laptop.

### C. Optional Neural Audio AI Weights (`discogs-effnet` & RK3566 NPU)

```bash
pip install -e ".[ai]"
.venv/bin/python scripts/setup_audio_ai.py

# Optional (on an x86-64 Linux PC with rknn-toolkit2): compile FP16 model for Radxa Zero 3W RK3566 NPU
python3 scripts/setup_audio_ai.py --export-rknn --target rk3566
# Copy models/audio_ai/discogs-effnet-rk3566.rknn onto your Radxa Zero 3W!
```

*(Need Zstd-compressed `.fseq` files from xLights? Run `pip install -e ".[xlights]"` or export as `V2 Zlib` / `V2 Uncompressed` in xLights for zero extra dependencies.)*

---

## Project Layout

```text
prism_vj/
├── engine.py         # 60 FPS async loop tying DSP, AI, ELM compositor, xLights & output together
├── effects.py        # Batched flat-stage ELM compositor, 8 3D programs, zone sub-batching & Gamma LUT
├── media.py          # 6 procedural 2D shaders + Pillow image/GIF playback with cached bilinear sampling
├── mapping.py        # 2D/3D shapes (polylines, serpentine matrices), Pixel Locator & Camera Gray-Code mapper
├── protocols.py      # Multi-output QuinLED compositing, RGBW extraction, sACN (E1.31) & Art-Net 4
├── ddp.py            # DDP v1 (RGB888 & RGBW32) packetizer + shared UdpSenderBase
├── audio.py          # Tier-1 Reflex DSP (circular ring buffers, dual FFT, Mel AGC, HPSS, chroma, synth)
├── audio_ai.py       # Tier-2 Async Music Context AI (RK3566 RKNN NPU / ONNX discogs-effnet / DSP MIR)
├── conductor.py      # Tier-3 Semantic AI Lighting Director (vibe pools, novelty cues, stem layer steering)
├── xlights.py        # xLights XML importer/exporter + native FSEQ v1/v2 (zlib/zstd/sparse) player
├── osc_out.py        # Zero-dependency OSC 1.0 codec + Universal AI OSC-Out Bridge
├── osc_server.py     # Zero-dependency async UDP OSC-In listener (:8000)
├── show_control.py   # Ableton/Pro DJ Link (Carabiner), USB MIDI & 12-ch DMX-In console control
├── bundle.py         # Portable `.prism.json` Mac ↔ Radxa show bundle export/import/push
├── mac_push.py       # `prism-push` CLI for deploying Studio sessions, bundles & xLights folders
├── server.py         # FastAPI REST + 30 Hz WebSocket server
├── web/              # 4-tab mobile/desktop PWA console (PERFORM, ELM STAGE, SCENES, RIG & AI)
├── wled.py           # WLED JSON API provisioning & mDNS auto-discovery
└── ledfx.py          # Optional opt-in LedFx 2.x REST bridge
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```
