/* PRISM VJ v3 — Open-Source ELM Spatial Stage Mapper, Layer Mixer & Real-Time AI VJ Deck */

(() => {
  "use strict";

  const app = {
    ws: null,
    reconnectTimer: null,
    snapshot: null,
    controllers: [],
    fixtures: [],
    geometries: {}, // fixture_id -> [[x, y, z], ...]
    zones: ["all"],
    layers: [],
    programs: [],
    canvasShaders: [],
    mediaClips: [],
    palettes: [],
    state: {
      program: "abyssal_aurora",
      palette: "solar_flare",
      brightness: 0.92,
      speed: 0.55,
      reactivity: 0.72,
      trail: 0.45,
      gamma: 1.9,
      hue_shift: 0.0,
      symmetry: true,
      auto_vj: true,
      auto_aggression: 0.55,
      blackout: false,
      freeze: false,
      strobe: false,
      blinder: false,
    },
    engineMode: "native",
    audio: {
      rms: 0,
      sub: 0,
      bass: 0,
      mid: 0,
      high: 0,
      percussive: 0,
      harmonic: 0,
      percussive_ratio: 0.5,
      beat: false,
      beat_pulse: 0,
      bpm: 128.0,
      phrase_bar: 1,
      key_name: "A",
      clock_source: "internal",
      spectrum: new Array(32).fill(0),
      source: "demo",
    },
    musicContext: {
      backend: "dsp_heuristic",
      inference_ms: 0,
      genre: "techno",
      raw_genre: "Deep Techno",
      vibe: "dark_hypnotic",
      valence: 0.38,
      arousal: 0.65,
      vocal_presence: 0.12,
      instruments: { drums: 0.7, bass: 0.8, synth: 0.5, vocals: 0.1, guitar: 0.1, piano: 0.1, brass: 0.1, strings: 0.1 },
      active_instruments: ["drums", "bass", "synth"],
      novelty: 0,
    },
    conductor: { energy_state: "GROOVE", last_cue_reason: "Tracking live set" },
    locator: { active: false, fixture_id: null, mode: "chase", pixel_index: 0 },
    xlights: {
      active_id: null,
      active_name: null,
      engaged: false,
      playing: false,
      loop: true,
      speed: 1.0,
      opacity: 1.0,
      blend_mode: "normal",
      position_sec: 0,
      duration_sec: 0,
      frame_index: 0,
      frame_count: 0,
      sequence_count: 0,
    },
    xlightsSequences: [],
    graySession: null,
    grayStream: null,
    pixels: {},
    xyTrail: [],
    xyDragging: false,
    mapEditMode: false,
    selectedFixtureId: null,
    dragFixtureId: null,
    backdropImg: null,
    phoneMicStream: null,
    phoneMicTimer: null,
    stageTransformCache: { cx: 0, cy: 0, scale: 100 },
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toastBanner");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), 2500);
  }

  function decodeBase64Bytes(b64) {
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return arr;
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function wsSend(payload) {
    if (app.ws && app.ws.readyState === WebSocket.OPEN) {
      app.ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  function sendControl(patch) {
    Object.assign(app.state, patch);
    if (patch.engine_mode) app.engineMode = patch.engine_mode;
    syncControlsUI();
    if (!wsSend({ type: "control", ...patch })) {
      api("/api/control", { method: "PATCH", body: JSON.stringify(patch) }).catch(() => {});
    }
  }

  // --- WebSocket Connection ---
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    app.ws = ws;

    ws.onopen = () => {
      $("wsStatusLed").classList.add("online");
      clearTimeout(app.reconnectTimer);
    };

    ws.onclose = () => {
      $("wsStatusLed").classList.remove("online");
      app.reconnectTimer = setTimeout(connectWS, 1500);
    };

    ws.onmessage = (evt) => {
      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch (_) {
        return;
      }
      if (msg.type === "hello" && msg.snapshot) {
        hydrateSnapshot(msg.snapshot);
      } else if (msg.type === "frame") {
        app.audio = msg.audio || app.audio;
        app.musicContext = msg.music_context || app.musicContext;
        app.conductor = msg.conductor || app.conductor;
        app.engineMode = msg.engine_mode || app.engineMode;
        if (msg.locator) app.locator = msg.locator;
        if (msg.xlights) {
          app.xlights = msg.xlights;
          syncXlightsLiveUI();
        }
        if (msg.state) {
          const keepSpeed = app.xyDragging ? app.state.speed : msg.state.speed;
          const keepReact = app.xyDragging ? app.state.reactivity : msg.state.reactivity;
          Object.assign(app.state, msg.state);
          app.state.speed = keepSpeed;
          app.state.reactivity = keepReact;
        }
        if (Array.isArray(msg.layers)) {
          for (const lf of msg.layers) {
            const target = app.layers.find((l) => l.id === lf.id);
            if (target) {
              target.opacity = lf.opacity;
              target.enabled = lf.enabled;
              const slider = document.querySelector(`[data-layer-opacity="${lf.id}"]`);
              const label = document.querySelector(`[data-layer-opacity-val="${lf.id}"]`);
              if (slider && document.activeElement !== slider) {
                slider.value = String(Math.round(lf.opacity * 100));
              }
              if (label) label.textContent = `${Math.round(lf.opacity * 100)}%`;
            }
          }
        }
        if (msg.pixels) {
          for (const [fid, b64] of Object.entries(msg.pixels)) {
            app.pixels[fid] = decodeBase64Bytes(b64);
          }
        }
        updateLiveHUD(msg.fps || 0);
      }
    };
  }

  // --- Full Snapshot Hydration ---
  function hydrateSnapshot(snap) {
    app.snapshot = snap;
    app.controllers = snap.controllers || [];
    app.fixtures = snap.fixtures || [];
    app.geometries = snap.geometries || {};
    app.zones = snap.zones || ["all"];
    app.layers = snap.layers || [];
    app.programs = snap.programs || [];
    app.canvasShaders = snap.canvas_shaders || [];
    app.mediaClips = snap.media_clips || [];
    app.palettes = snap.palettes || [];
    app.engineMode = snap.engine_mode || "native";
    if (snap.state) Object.assign(app.state, snap.state);
    if (snap.audio) app.audio = snap.audio;
    if (snap.music_context) app.musicContext = snap.music_context;
    if (snap.conductor) app.conductor = snap.conductor;
    if (snap.locator) app.locator = snap.locator;
    if (snap.xlights) app.xlights = snap.xlights;
    app.xlightsSequences = snap.xlights_sequences || [];
    app.graySession = snap.graycode || null;

    if (!app.selectedFixtureId && app.fixtures.length) {
      app.selectedFixtureId = app.fixtures[0].id;
    }

    loadBackdropImage(snap.stage_backdrop || null);

    renderProgramsUI();
    renderPalettesUI();
    renderLayersUI();
    renderMediaUI();
    renderMapInspectorUI();
    renderControllersUI();
    renderFixturesUI();
    renderLedFxUI(snap.ledfx);
    renderAudioUI(snap);
    renderShowControlUI(snap);
    renderGrayCodeUI();
    renderXlightsUI();
    syncControlsUI();
    updateLiveHUD(snap.fps || 0);
  }

  function loadBackdropImage(dataUrl) {
    if (!dataUrl) {
      app.backdropImg = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      app.backdropImg = img;
    };
    img.src = dataUrl;
  }

  async function refreshState() {
    try {
      const snap = await api("/api/state");
      hydrateSnapshot(snap);
    } catch (err) {
      showToast(`Refresh failed: ${err.message}`);
    }
  }

  // --- UI Synchronization ---
  function syncControlsUI() {
    const s = app.state;
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === app.engineMode);
    });
    $("btnAutoVj").setAttribute("aria-pressed", String(!!s.auto_vj));
    $("btnSymmetry").setAttribute("aria-pressed", String(!!s.symmetry));
    $("btnSymmetry").textContent = `SYMMETRY: ${s.symmetry ? "ON" : "OFF"}`;

    $("sliderBrightness").value = Math.round(s.brightness * 100);
    $("valBrightness").textContent = `${Math.round(s.brightness * 100)}%`;

    $("sliderSpeed").value = Math.round(s.speed * 100);
    $("valSpeed").textContent = `${Math.round(s.speed * 100)}%`;

    $("sliderReactivity").value = Math.round(s.reactivity * 100);
    $("valReactivity").textContent = `${Math.round(s.reactivity * 100)}%`;

    $("sliderTrail").value = Math.round(s.trail * 100);
    $("valTrail").textContent = `${Math.round(s.trail * 100)}%`;

    $("sliderGamma").value = Math.round(s.gamma * 10);
    $("valGamma").textContent = s.gamma.toFixed(1);

    $("sliderHueShift").value = Math.round(s.hue_shift || 0);
    $("valHueShift").textContent = `${Math.round(s.hue_shift || 0)}°`;

    $("sliderAggression").value = Math.round(s.auto_aggression * 100);
    $("valAggression").textContent = `${Math.round(s.auto_aggression * 100)}%`;

    $("xyReadout").textContent = `SPD ${Math.round(s.speed * 100)}% · RCT ${Math.round(s.reactivity * 100)}%`;

    $("padBlinder").classList.toggle("active", !!s.blinder);
    $("padStrobe").classList.toggle("active", !!s.strobe);
    $("padFreeze").classList.toggle("active", !!s.freeze);
    $("padBlackout").classList.toggle("active", !!s.blackout);

    document.querySelectorAll("[data-program-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.programId === s.program);
    });
    document.querySelectorAll("[data-palette-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.paletteId === s.palette);
    });
  }

  function updateLiveHUD(fps) {
    const progObj = app.programs.find((p) => p.id === app.state.program);
    $("hudProgram").textContent = progObj ? progObj.name : app.state.program;

    const ctx = app.musicContext || {};
    const vibeClean = String(ctx.vibe || "dark_hypnotic").replace(/_/g, " ").toUpperCase();
    const genreClean = String(ctx.genre || "techno").replace(/_/g, " ").toUpperCase();
    $("hudVibe").textContent = vibeClean.split(" ")[0];
    $("hudGenre").textContent = genreClean;
    $("hudKey").textContent = `KEY ${app.audio.key_name || "A"}`;

    const eState = app.conductor.energy_state || "GROOVE";
    const tag = $("hudEnergyState");
    tag.textContent = eState;
    tag.dataset.state = eState;

    const barStr = String(app.audio.phrase_bar || 1).padStart(2, "0");
    $("hudPhrase").textContent = `BAR ${barStr}/16`;
    const bpmText = Number(app.audio.bpm || 128).toFixed(1);
    $("hudBpm").textContent = bpmText;
    $("tapBpmSub").textContent = bpmText;

    const clk = app.audio.clock_source || "internal";
    $("hudClockLabel").textContent = clk === "link" ? "LINK LOCK" : clk === "tap" ? "TAP LOCK" : "TEMPO";

    $("hudFps").textContent = `${Math.round(fps || 60)} FPS`;
    const enabledCount = app.fixtures.filter((f) => f.enabled).length;
    $("hudNodes").textContent = `${enabledCount} PROP${enabledCount === 1 ? "" : "S"}`;
    const srcMap = { demo: "SYNTH", live: "LINE/MIC", browser: "PHONE MIC" };
    $("hudAudioSrc").textContent = srcMap[app.audio.source] || "SYNTH";
    $("hudCueReason").textContent = app.conductor.last_cue_reason || "Tracking live set";

    // Update 6-channel meters
    $("meterSub").style.height = `${Math.max(5, Math.round((app.audio.sub || 0) * 100))}%`;
    $("meterBass").style.height = `${Math.max(5, Math.round((app.audio.bass || 0) * 100))}%`;
    $("meterMid").style.height = `${Math.max(5, Math.round((app.audio.mid || 0) * 100))}%`;
    $("meterHigh").style.height = `${Math.max(5, Math.round((app.audio.high || 0) * 100))}%`;
    $("meterPerc").style.height = `${Math.max(5, Math.round((app.audio.percussive || 0) * 100))}%`;
    $("meterHarm").style.height = `${Math.max(5, Math.round((app.audio.harmonic || 0) * 100))}%`;

    // Update AI Music Context Card
    const backendLabel = { rknn_npu: "RK3566 NPU", onnx_cpu: "ONNX EFFNET", dsp_heuristic: "DSP MIR" }[ctx.backend] || ctx.backend;
    $("aiBackendBadge").textContent = backendLabel;
    $("aiInferenceMs").textContent = `${Number(ctx.inference_ms || 0).toFixed(1)} ms`;
    $("aiGenreVal").textContent = genreClean;
    $("aiRawGenre").textContent = ctx.raw_genre || "Live Audio";
    $("aiVibeVal").textContent = vibeClean;
    $("aiValenceArousal").textContent = `VAL ${Number(ctx.valence || 0).toFixed(2)} · ARO ${Number(ctx.arousal || 0).toFixed(2)} · NOV ${Number(ctx.novelty || 0).toFixed(2)}`;

    const percPct = Math.round((app.audio.percussive_ratio || 0.5) * 100);
    $("aiHpssPerc").style.width = `${percPct}%`;
    $("aiHpssText").textContent = `${percPct}% PERC / ${100 - percPct}% HARM`;

    const pillsEl = $("aiActiveInstPills");
    const activeInst = ctx.active_instruments || [];
    pillsEl.innerHTML = activeInst.map((inst) => `<span class="inst-pill">${inst}</span>`).join("");

    const instContainer = $("aiInstrumentBars");
    const instObj = ctx.instruments || {};
    if (!instContainer.childElementCount) {
      for (const name of Object.keys(instObj)) {
        const row = document.createElement("div");
        row.className = "inst-bar-row";
        row.innerHTML = `
          <div class="inst-bar-head"><span>${name}</span><span data-inst-val="${name}">0%</span></div>
          <div class="inst-bar-track"><div class="inst-bar-fill" data-inst-fill="${name}" style="width:0%"></div></div>
        `;
        instContainer.appendChild(row);
      }
    }
    for (const [name, val] of Object.entries(instObj)) {
      const pct = Math.round((val || 0) * 100);
      const vEl = instContainer.querySelector(`[data-inst-val="${name}"]`);
      const fEl = instContainer.querySelector(`[data-inst-fill="${name}"]`);
      if (vEl) vEl.textContent = `${pct}%`;
      if (fEl) fEl.style.width = `${pct}%`;
    }

    document.querySelectorAll("[data-program-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.programId === app.state.program);
    });
    document.querySelectorAll("[data-palette-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.paletteId === app.state.palette);
    });
  }

  // --- Programs & 2D Shaders UI ---
  function renderProgramsUI() {
    const rail = $("quickPrograms");
    const lib = $("programLibrary");
    rail.innerHTML = "";
    lib.innerHTML = "";

    for (const p of app.programs) {
      const chip = document.createElement("button");
      chip.className = "cue-chip";
      chip.dataset.programId = p.id;
      chip.innerHTML = `<span>${p.name}</span><small>${p.category}</small>`;
      chip.addEventListener("click", () => {
        sendControl({ program: p.id });
        showToast(`Program → ${p.name}`);
      });
      rail.appendChild(chip);

      const card = document.createElement("button");
      card.className = "prog-card";
      card.dataset.programId = p.id;
      card.innerHTML = `
        <div class="prog-card-top">
          <strong>${p.name}</strong>
          <span class="prog-cat">${p.category}</span>
        </div>
        <p>${p.description}</p>
      `;
      card.addEventListener("click", () => {
        sendControl({ program: p.id, palette: p.default_palette });
        showToast(`Launched ${p.name}`);
      });
      lib.appendChild(card);
    }

    for (const sh of app.canvasShaders) {
      const card = document.createElement("button");
      card.className = "prog-card";
      card.innerHTML = `
        <div class="prog-card-top">
          <strong>${sh.name}</strong>
          <span class="prog-cat">${sh.category}</span>
        </div>
        <p>${sh.description}</p>
      `;
      card.addEventListener("click", async () => {
        const targetLayer = app.layers[app.layers.length - 1] || app.layers[0];
        if (!targetLayer) return;
        await api(`/api/layers/${encodeURIComponent(targetLayer.id)}`, {
          method: "PATCH",
          body: JSON.stringify({ source_type: "canvas", canvas_shader: sh.id, enabled: true, opacity: Math.max(0.75, targetLayer.opacity) }),
        });
        showToast(`Loaded 2D Shader ${sh.name} → ${targetLayer.name}`);
        await refreshState();
      });
      lib.appendChild(card);
    }
  }

  function renderPalettesUI() {
    const rail = $("quickPalettes");
    rail.innerHTML = "";
    for (const pal of app.palettes) {
      const btn = document.createElement("button");
      btn.className = "palette-chip";
      btn.dataset.paletteId = pal.id;
      const grad = `linear-gradient(90deg, ${pal.swatches.join(", ")})`;
      btn.innerHTML = `
        <span class="palette-bar" style="background: ${grad}"></span>
        <span class="palette-name">${pal.name}</span>
      `;
      btn.addEventListener("click", () => {
        sendControl({ palette: pal.id });
        showToast(`Palette → ${pal.name}`);
      });
      rail.appendChild(btn);
    }
  }

  // --- ELM Multi-Layer Compositor Mixer UI ---
  function renderLayersUI() {
    const stack = $("layerStack");
    stack.innerHTML = "";
    const blendModes = ["normal", "add", "screen", "multiply", "max", "mask"];
    const stems = ["full", "percussive", "harmonic", "vocals", "sub", "bass", "mid", "high"];

    for (const layer of app.layers) {
      const card = document.createElement("div");
      card.className = `layer-card ${layer.enabled ? "" : "disabled"}`;

      const progOpts = app.programs
        .map((p) => `<option value="${p.id}" ${layer.program === p.id ? "selected" : ""}>${p.name}</option>`)
        .join("");
      const shaderOpts = app.canvasShaders
        .map((s) => `<option value="${s.id}" ${layer.canvas_shader === s.id ? "selected" : ""}>${s.name}</option>`)
        .join("");
      const mediaOpts = app.mediaClips.length
        ? app.mediaClips
            .map((m) => `<option value="${m.id}" ${layer.media_id === m.id ? "selected" : ""}>${m.name} (${m.frame_count}f)</option>`)
            .join("")
        : `<option value="">(Upload GIF/Img below)</option>`;
      const zoneVal = (layer.zones && layer.zones[0]) || "all";
      const zoneOpts = app.zones
        .map((z) => `<option value="${z}" ${zoneVal === z ? "selected" : ""}>${z.toUpperCase()}</option>`)
        .join("");
      const blendOpts = blendModes
        .map((b) => `<option value="${b}" ${layer.blend_mode === b ? "selected" : ""}>${b.toUpperCase()}</option>`)
        .join("");
      const stemOpts = stems
        .map((st) => `<option value="${st}" ${layer.audio_stem === st ? "selected" : ""}>${st.toUpperCase()}</option>`)
        .join("");

      const contentSelectHtml =
        layer.source_type === "canvas"
          ? `<label>2D Shader<select class="text-input" data-lfield="canvas_shader">${shaderOpts}</select></label>`
          : layer.source_type === "media"
          ? `<label>Media Clip<select class="text-input" data-lfield="media_id">${mediaOpts}</select></label>`
          : `<label>Program<select class="text-input" data-lfield="program">${progOpts}</select></label>`;

      card.innerHTML = `
        <div class="layer-head">
          <span class="layer-title">${layer.name}</span>
          <div style="display:flex;gap:5px;">
            <button class="mini-btn" data-lact="toggle">${layer.enabled ? "ON" : "MUTE"}</button>
            ${app.layers.length > 1 ? `<button class="mini-btn danger-btn" data-lact="delete">DEL</button>` : ""}
          </div>
        </div>
        <div class="layer-grid">
          <label>Source
            <select class="text-input" data-lfield="source_type">
              <option value="program" ${layer.source_type === "program" ? "selected" : ""}>3D Program</option>
              <option value="canvas" ${layer.source_type === "canvas" ? "selected" : ""}>2D Shader</option>
              <option value="media" ${layer.source_type === "media" ? "selected" : ""}>Image / GIF</option>
            </select>
          </label>
          ${contentSelectHtml}
          <label>Zone<select class="text-input" data-lfield="zone">${zoneOpts}</select></label>
          <label>Blend<select class="text-input" data-lfield="blend_mode">${blendOpts}</select></label>
          <label>Audio Stem<select class="text-input" data-lfield="audio_stem">${stemOpts}</select></label>
        </div>
        <label class="fader-item">
          <div class="fader-top"><span>Opacity</span><span class="hud-mono" data-layer-opacity-val="${layer.id}">${Math.round(layer.opacity * 100)}%</span></div>
          <input type="range" class="tactile-slider" min="0" max="100" value="${Math.round(layer.opacity * 100)}" data-layer-opacity="${layer.id}" />
        </label>
      `;

      const patchLayer = async (patch, refresh = false) => {
        if (!refresh && wsSend({ type: "layer_patch", id: layer.id, patch })) return;
        await api(`/api/layers/${encodeURIComponent(layer.id)}`, { method: "PATCH", body: JSON.stringify(patch) });
        if (refresh) await refreshState();
      };

      card.querySelector('[data-lact="toggle"]').addEventListener("click", () => patchLayer({ enabled: !layer.enabled }, true));
      const delBtn = card.querySelector('[data-lact="delete"]');
      if (delBtn) {
        delBtn.addEventListener("click", async () => {
          await api(`/api/layers/${encodeURIComponent(layer.id)}`, { method: "DELETE" });
          showToast(`Removed layer ${layer.name}`);
          await refreshState();
        });
      }

      card.querySelectorAll("[data-lfield]").forEach((sel) => {
        sel.addEventListener("change", () => {
          const field = sel.dataset.lfield;
          const val = sel.value;
          if (field === "zone") patchLayer({ zones: [val] }, true);
          else patchLayer({ [field]: val }, field === "source_type");
        });
      });

      const opSlider = card.querySelector(`[data-layer-opacity="${layer.id}"]`);
      opSlider.addEventListener("input", () => {
        const op = Number(opSlider.value) / 100;
        const valEl = card.querySelector(`[data-layer-opacity-val="${layer.id}"]`);
        if (valEl) valEl.textContent = `${Math.round(op * 100)}%`;
        patchLayer({ opacity: op }, false);
      });

      stack.appendChild(card);
    }
  }

  function renderMediaUI() {
    const el = $("mediaClipList");
    el.innerHTML = "";
    if (!app.mediaClips.length) {
      el.innerHTML = `<p class="empty-note">Upload a PNG, JPG, or animated GIF to pixel-map directly across your LEDs.</p>`;
      return;
    }
    for (const clip of app.mediaClips) {
      const chip = document.createElement("div");
      chip.className = "media-chip";
      chip.innerHTML = `<span>${clip.name} (${clip.frame_count}f)</span><button class="mini-btn danger-btn">×</button>`;
      chip.querySelector("button").addEventListener("click", async () => {
        await api(`/api/media/${encodeURIComponent(clip.id)}`, { method: "DELETE" });
        await refreshState();
      });
      el.appendChild(chip);
    }
  }

  // --- ELM Stage Mapper & Patch Inspector ---
  function renderMapInspectorUI() {
    const sel = $("selectMapFixture");
    sel.innerHTML = "";
    for (const fx of app.fixtures) {
      const opt = document.createElement("option");
      opt.value = fx.id;
      opt.textContent = `${fx.name} (${fx.led_count}px · ${fx.shape})`;
      if (fx.id === app.selectedFixtureId) opt.selected = true;
      sel.appendChild(opt);
    }

    const ctrlSel = $("mapController");
    ctrlSel.innerHTML = `<option value="">Standalone IP</option>`;
    for (const c of app.controllers) {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = `${c.name} (${c.protocol.toUpperCase()} · ${c.led_count}px)`;
      ctrlSel.appendChild(opt);
    }

    const fx = app.fixtures.find((f) => f.id === app.selectedFixtureId) || app.fixtures[0];
    if (!fx) return;
    app.selectedFixtureId = fx.id;

    $("mapShape").value = fx.shape || "bar";
    $("mapController").value = fx.controller_id || "";
    $("mapStartPixel").value = fx.start_pixel || 0;
    $("mapZones").value = (fx.zones || []).join(", ");
    $("mapX").value = Number(fx.x || 0).toFixed(2);
    $("mapY").value = Number(fx.y || 0).toFixed(2);
    $("mapZ").value = Number(fx.z || 0).toFixed(2);
    $("mapAngle").value = Math.round(fx.angle || 0);
    $("mapLength").value = Number(fx.length || 0.85).toFixed(2);
    $("mapMatW").value = fx.matrix_width || 0;
    $("mapMatH").value = fx.matrix_height || 0;
    $("mapReverse").checked = !!fx.reverse;

    $("sliderLocatorPixel").max = String(Math.max(1, (fx.led_count || 144) - 1));
    $("locatorControls").classList.toggle("hidden", !app.locator.active);
    $("btnToggleLocator").classList.toggle("accent-btn", !!app.locator.active);
  }

  // --- Controllers & Fixtures UI ---
  function renderControllersUI() {
    const list = $("controllerList");
    list.innerHTML = "";
    $("controllerCountBadge").textContent = `${app.controllers.length} BOARD${app.controllers.length === 1 ? "" : "S"}`;
    if (!app.controllers.length) {
      list.innerHTML = `<p class="empty-note">No shared controllers configured. Props stream directly to their own IP.</p>`;
      return;
    }
    for (const c of app.controllers) {
      const stats = c.stats || {};
      const patched = app.fixtures.filter((f) => f.controller_id === c.id).length;
      const statusLabel = c.simulated
        ? "SIMULATED"
        : `${Math.round(stats.fps || 0)} FPS · ${c.protocol.toUpperCase()}`;
      const row = document.createElement("div");
      row.className = "fixture-row";
      row.innerHTML = `
        <div class="fixture-top">
          <div>
            <div class="fixture-name">${c.name}</div>
            <div class="fixture-meta">${c.host}:${c.port} · ${c.led_count}px ${c.pixel_format.toUpperCase()} · ${patched} patched prop(s)</div>
          </div>
          <div style="display:flex;gap:5px;align-items:center;">
            <span class="hw-tag">${c.hardware}</span>
            <span class="hw-tag ${c.simulated ? "sim" : ""}">${statusLabel}</span>
          </div>
        </div>
        <div class="fixture-actions">
          <button class="mini-btn" data-cact="sim">${c.simulated ? "GO LIVE IP" : "SET SIMULATED"}</button>
          <button class="mini-btn" data-cact="proto">PROTO: ${c.protocol.toUpperCase()}</button>
          <button class="mini-btn" data-cact="fmt">FMT: ${c.pixel_format.toUpperCase()}</button>
          <button class="mini-btn danger-btn" data-cact="delete">REMOVE</button>
        </div>
      `;

      row.querySelector('[data-cact="sim"]').addEventListener("click", async () => {
        const up = { ...c, simulated: !c.simulated };
        delete up.stats;
        await api(`/api/controllers/${encodeURIComponent(c.id)}`, { method: "PUT", body: JSON.stringify(up) });
        showToast(`${c.name} → ${up.simulated ? "Simulated" : `Live ${up.protocol.toUpperCase()}`}`);
        await refreshState();
      });

      row.querySelector('[data-cact="proto"]').addEventListener("click", async () => {
        const cycle = ["ddp", "sacn", "artnet"];
        const next = cycle[(cycle.indexOf(c.protocol) + 1) % cycle.length];
        const up = { ...c, protocol: next, port: null };
        delete up.stats;
        await api(`/api/controllers/${encodeURIComponent(c.id)}`, { method: "PUT", body: JSON.stringify(up) });
        showToast(`${c.name} protocol → ${next.toUpperCase()}`);
        await refreshState();
      });

      row.querySelector('[data-cact="fmt"]').addEventListener("click", async () => {
        const cycle = ["rgb", "grb", "rgbw", "grbw"];
        const next = cycle[(cycle.indexOf(c.pixel_format) + 1) % cycle.length];
        const up = { ...c, pixel_format: next };
        delete up.stats;
        await api(`/api/controllers/${encodeURIComponent(c.id)}`, { method: "PUT", body: JSON.stringify(up) });
        showToast(`${c.name} format → ${next.toUpperCase()}`);
        await refreshState();
      });

      row.querySelector('[data-cact="delete"]').addEventListener("click", async () => {
        await api(`/api/controllers/${encodeURIComponent(c.id)}`, { method: "DELETE" });
        await refreshState();
      });
      list.appendChild(row);
    }
  }

  function renderFixturesUI() {
    const container = $("fixtureList");
    container.innerHTML = "";
    if (!app.fixtures.length) {
      container.innerHTML = `<p class="empty-note">No WLED props configured. Tap Auto-Discover or probe a Dig2Go / Dig-Next-2 IP.</p>`;
      return;
    }

    for (const fx of app.fixtures) {
      const row = document.createElement("div");
      row.className = "fixture-row";
      const stats = fx.stats || {};
      const patchText = fx.controller_id
        ? `PATCH ${fx.controller_id} @ px ${fx.start_pixel}..${fx.start_pixel + fx.led_count - 1}`
        : `${fx.host}:${fx.port} (${(fx.protocol || "ddp").toUpperCase()})`;
      const statusLabel = fx.simulated ? "SIMULATED" : `${Math.round(stats.fps || 0)} FPS`;

      row.innerHTML = `
        <div class="fixture-top">
          <div>
            <div class="fixture-name">${fx.name}</div>
            <div class="fixture-meta">${patchText} · ${fx.led_count}px · ${fx.shape}</div>
          </div>
          <div style="display:flex;gap:5px;align-items:center;">
            <span class="hw-tag">${fx.hardware}</span>
            <span class="hw-tag ${fx.simulated ? "sim" : ""}">${statusLabel}</span>
          </div>
        </div>
        <div class="fixture-actions">
          <button class="mini-btn" data-act="toggle">${fx.enabled ? "ENABLED" : "MUTED"}</button>
          <button class="mini-btn" data-act="sim">${fx.simulated ? "LIVE IP" : "SIMULATE"}</button>
          <button class="mini-btn" data-act="identify">IDENTIFY</button>
          <button class="mini-btn" data-act="optimize">OPT DDP</button>
          <button class="mini-btn danger-btn" data-act="delete">REMOVE</button>
        </div>
      `;

      row.querySelector('[data-act="toggle"]').addEventListener("click", async () => {
        await api(`/api/fixtures/${encodeURIComponent(fx.id)}/transform`, {
          method: "PATCH",
          body: JSON.stringify({ enabled: !fx.enabled }),
        });
        await refreshState();
      });

      row.querySelector('[data-act="sim"]').addEventListener("click", async () => {
        await api(`/api/fixtures/${encodeURIComponent(fx.id)}/transform`, {
          method: "PATCH",
          body: JSON.stringify({ simulated: !fx.simulated }),
        });
        await refreshState();
      });

      row.querySelector('[data-act="identify"]').addEventListener("click", async () => {
        const res = await api(`/api/fixtures/${encodeURIComponent(fx.id)}/identify`, { method: "POST" });
        showToast(res.simulated ? `Pulse sent to ${fx.name}` : `Flashing ${fx.name} (${res.status})`);
      });

      row.querySelector('[data-act="optimize"]').addEventListener("click", async () => {
        const res = await api(`/api/fixtures/${encodeURIComponent(fx.id)}/optimize`, { method: "POST" });
        showToast(`WLED DDP prep (${fx.name}): ${res.status}`);
      });

      row.querySelector('[data-act="delete"]').addEventListener("click", async () => {
        await api(`/api/fixtures/${encodeURIComponent(fx.id)}`, { method: "DELETE" });
        showToast(`Removed ${fx.name}`);
        await refreshState();
      });

      container.appendChild(row);
    }
  }

  function renderLedFxUI(ledfx) {
    if (!ledfx) return;
    const badge = $("ledfxStatusBadge");
    badge.textContent = ledfx.connected ? `ONLINE v${ledfx.version || "2.x"}` : "OFFLINE";
    badge.classList.toggle("online", !!ledfx.connected);
    if (ledfx.base_url) $("inputLedfxUrl").value = ledfx.base_url;

    const virtuals = ledfx.virtuals || {};
    const vCount = Object.keys(virtuals).length;
    $("ledfxVirtualCount").textContent = `${vCount} VIRTUAL${vCount === 1 ? "" : "S"}`;

    const grid = $("ledfxScenesGrid");
    const scenes = ledfx.scenes || {};
    const sceneEntries = Object.entries(scenes);
    grid.innerHTML = "";

    if (!sceneEntries.length) {
      grid.innerHTML = `<p class="empty-note">${
        ledfx.connected
          ? "Connected to LedFx. Tap PUSH VJ SCENE PACK to install 6 stage scenes."
          : "Start LedFx on the Radxa Zero 3W / Pi (port 8888) and tap CONNECT."
      }</p>`;
      return;
    }

    for (const [sid, sdata] of sceneEntries) {
      const btn = document.createElement("button");
      btn.className = `scene-btn ${sdata && sdata.active ? "active" : ""}`;
      btn.textContent = (sdata && sdata.name) || sid;
      btn.addEventListener("click", async () => {
        await api(`/api/ledfx/scenes/${encodeURIComponent(sid)}/activate`, { method: "POST" });
        showToast(`LedFx Scene → ${(sdata && sdata.name) || sid}`);
        const fresh = await api("/api/ledfx");
        renderLedFxUI(fresh);
      });
      grid.appendChild(btn);
    }
  }

  function renderAudioUI(snap) {
    const cfg = snap.audio_config || {};
    const aiCfg = snap.audio_ai_config || {};
    const src = cfg.source || "demo";
    const labels = { demo: "CLUB SYNTH", live: "USB LINE/MIC", browser: "PHONE MIC" };
    $("audioSourceBadge").textContent = labels[src] || src.toUpperCase();

    document.querySelectorAll("[data-audio-src]").forEach((b) => {
      b.classList.toggle("active", b.dataset.audioSrc === src);
    });
    $("demoGroovePanel").classList.toggle("hidden", src !== "demo");
    $("liveDevicePanel").classList.toggle("hidden", src !== "live");
    $("browserMicPanel").classList.toggle("hidden", src !== "browser");

    const gGrid = $("demoGrooveGrid");
    gGrid.innerHTML = "";
    const grooves = snap.demo_grooves || {};
    for (const [gid, g] of Object.entries(grooves)) {
      const btn = document.createElement("button");
      btn.className = `groove-btn ${cfg.demo_preset === gid ? "active" : ""}`;
      btn.innerHTML = `<span>${g.label}</span><small class="hud-mono">${g.bpm}</small>`;
      btn.addEventListener("click", async () => {
        await api("/api/audio", { method: "PUT", body: JSON.stringify({ source: "demo", demo_preset: gid, bpm_override: null }) });
        showToast(`Groove → ${g.label}`);
        await refreshState();
      });
      gGrid.appendChild(btn);
    }

    const sel = $("selectAudioDevice");
    sel.innerHTML = "";
    const devices = snap.audio_devices || [];
    if (!devices.length) {
      sel.innerHTML = `<option value="">No ALSA/PortAudio input detected</option>`;
      $("liveAudioNote").textContent = snap.audio_live_error || "Plug in a USB-C audio interface (booth line-in) or USB mic on the Radxa Zero 3W.";
    } else {
      for (const dev of devices) {
        const opt = document.createElement("option");
        opt.value = String(dev.index);
        opt.textContent = `${dev.name} (${dev.channels}ch)`;
        if (cfg.device_index === dev.index || (cfg.device_index == null && dev.is_default)) opt.selected = true;
        sel.appendChild(opt);
      }
      $("liveAudioNote").textContent = snap.audio_live_error ? `Notice: ${snap.audio_live_error}` : "Live ALSA/PortAudio capture ready.";
    }

    $("sliderGain").value = Math.round((cfg.gain || 1.0) * 100);
    $("valGain").textContent = `${Number(cfg.gain || 1.0).toFixed(1)}x`;
    $("sliderNoise").value = Math.round((cfg.noise_floor || 0.03) * 100);
    $("valNoise").textContent = `${Math.round((cfg.noise_floor || 0.03) * 100)}%`;

    $("chkPerBandAgc").checked = cfg.per_band_agc !== false;
    $("chkHpss").checked = cfg.hpss_enabled !== false;
    $("chkVibeSteer").checked = aiCfg.vibe_steering !== false;
    $("chkKeyHue").checked = !!aiCfg.key_hue_shift;
  }

  function renderShowControlUI(snap) {
    if (snap.hotspot) {
      $("infoSsid").textContent = snap.hotspot.ssid || "PRISM-VJ";
      $("infoGateway").textContent = snap.hotspot.gateway_ip || "192.168.4.1";
    }
    if (snap.osc) {
      $("oscBadge").textContent = snap.osc.running ? `UDP ${snap.osc.port} ON` : `UDP ${snap.osc.port}`;
      $("oscBadge").classList.toggle("online", !!snap.osc.running);
      $("infoLastOsc").textContent = snap.osc.last_message || "—";
    }
    const sc = snap.show_control || {};
    if (sc.link) {
      $("infoLink").textContent = sc.link.connected
        ? `LOCKED ${sc.link.bpm || ""} BPM (${sc.link.peers}p)`
        : `Standby (${sc.link.host}:${sc.link.port})`;
    }
    if (sc.midi) {
      $("infoMidi").textContent = sc.midi.connected ? sc.midi.active_port : "No USB MIDI";
    }
    if (sc.dmx_in) {
      $("infoDmxIn").textContent = sc.dmx_in.running
        ? `LIVE ${sc.dmx_in.protocol.toUpperCase()} U${sc.dmx_in.universe} (${sc.dmx_in.packets_received}p)`
        : `Off (U${sc.dmx_in.universe})`;
    }
    const oo = snap.osc_out;
    if (oo && $("oscOutBadge")) {
      $("oscOutBadge").textContent = oo.enabled ? `LIVE · ${oo.packets_sent} PKT` : "OFF";
      $("oscOutBadge").classList.toggle("online", !!oo.enabled);
      $("chkOscOutEnabled").checked = !!oo.enabled;
      $("inputOscOutHost").value = oo.host || "127.0.0.1";
      $("inputOscOutPort").value = String(oo.port || 9000);
      $("selectOscOutProfile").value = oo.profile || "universal";
      $("inputOscOutRate").value = String(oo.rate_hz || 30);
      $("oscOutCatalog").textContent = (oo.catalog || []).join(" · ");
    }
  }

  function renderGrayCodeUI() {
    const badge = $("graycodeStatusBadge");
    const info = $("graycodeInfo");
    const s = app.graySession;
    const capBtn = $("btnCaptureGrayStep");
    const decBtn = $("btnDecodeGrayCode");
    if (!s) {
      badge.textContent = "IDLE";
      badge.classList.remove("online");
      capBtn.disabled = true;
      decBtn.disabled = true;
      info.textContent = "Select a prop above and click Start Auto-Map.";
      return;
    }
    badge.textContent = s.completed ? `MAPPED (${s.decoded_count})` : `STEP ${s.step_index + 1}/${s.total_steps}`;
    badge.classList.add("online");
    capBtn.disabled = s.completed;
    decBtn.disabled = (s.captured_steps || []).length < 2;
    info.textContent = s.completed
      ? `Decoded ${s.decoded_count} LED coordinates & applied to ${s.fixture_id}!`
      : `Flashing step ${s.step_index} of ${s.total_steps - 1} (${s.captured_steps.length} captured). Tap Capture Step for each frame.`;
  }

  // --- Spatial Stage Canvas Renderer (60 FPS 2D/3D ELM preview + drag editor) ---
  function getFixtureScreenPoints(fx, count, cx, cy, scale) {
    const geomPts = app.geometries[fx.id];
    const pts = [];
    if (Array.isArray(geomPts) && geomPts.length > 0) {
      for (let i = 0; i < count; i++) {
        const gIdx = count > 1 ? Math.round((i / (count - 1)) * (geomPts.length - 1)) : 0;
        const [sx, sy, sz = 0] = geomPts[gIdx];
        // Subtle 3D depth parallax projection
        const persp = 1.0 / (1.0 - Math.max(-0.5, Math.min(0.45, sz * 0.16)));
        pts.push([cx + sx * scale * persp, cy - sy * scale * persp, sz]);
      }
      return pts;
    }

    // Fallback parametric projection
    const halfLen = (fx.length || 0.85) * 0.5;
    const rad = ((fx.angle || 0) * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);
    for (let i = 0; i < count; i++) {
      const u = count > 1 ? i / (count - 1) : 0.5;
      const local = (u - 0.5) * 2 * halfLen;
      pts.push([cx + (fx.x + local * cosA) * scale, cy - (fx.y + local * sinA) * scale, fx.z || 0]);
    }
    return pts;
  }

  function renderStageLoop() {
    const canvas = $("stageCanvas");
    if (canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const targetW = Math.max(1, Math.round(rect.width * dpr));
      const targetH = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.50;
      const scale = Math.min(w * 0.40, h * 0.56);
      app.stageTransformCache = { cx, cy, scale, dpr };

      // Optional uploaded stage reference photo backdrop
      if (app.backdropImg) {
        ctx.save();
        ctx.globalAlpha = 0.28;
        ctx.drawImage(app.backdropImg, 0, 0, w, h);
        ctx.restore();
      }

      // Subtle architectural grid when in ELM Map Edit mode
      if (app.mapEditMode) {
        ctx.save();
        ctx.strokeStyle = "rgba(245, 158, 11, 0.12)";
        ctx.lineWidth = Math.max(1, dpr * 0.8);
        const step = scale * 0.25;
        for (let gx = cx % step; gx < w; gx += step) {
          ctx.beginPath();
          ctx.moveTo(gx, 0);
          ctx.lineTo(gx, h);
          ctx.stroke();
        }
        for (let gy = cy % step; gy < h; gy += step) {
          ctx.beginPath();
          ctx.moveTo(0, gy);
          ctx.lineTo(w, gy);
          ctx.stroke();
        }
        ctx.restore();
      }

      let avgR = 245, avgG = 158, avgB = 11, samples = 0;
      for (const fx of app.fixtures) {
        if (!fx.enabled) continue;
        const rgb = app.pixels[fx.id];
        if (!rgb || rgb.length < 3) continue;
        for (let i = 0; i < rgb.length; i += 12) {
          avgR += rgb[i];
          avgG += rgb[i + 1];
          avgB += rgb[i + 2];
          samples++;
        }
      }
      if (samples > 0) {
        avgR = Math.round(avgR / (samples + 1));
        avgG = Math.round(avgG / (samples + 1));
        avgB = Math.round(avgB / (samples + 1));
      }

      const beatPulse = app.audio.beat_pulse || 0;
      const rms = app.audio.rms || 0;
      const bgGlow = ctx.createRadialGradient(cx, cy, scale * 0.04, cx, cy, scale * (1.2 + 0.35 * rms));
      bgGlow.addColorStop(0, `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.09 + 0.12 * beatPulse).toFixed(3)})`);
      bgGlow.addColorStop(0.55, `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.03 + 0.05 * rms).toFixed(3)})`);
      bgGlow.addColorStop(1, "rgba(6, 7, 9, 0)");
      ctx.fillStyle = bgGlow;
      ctx.fillRect(0, 0, w, h);

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, scale * (0.34 + 0.14 * beatPulse), 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.08 + 0.18 * beatPulse).toFixed(3)})`;
      ctx.lineWidth = Math.max(1, dpr);
      ctx.stroke();
      ctx.restore();

      // Render every enabled ELM fixture
      for (const fx of app.fixtures) {
        if (!fx.enabled) continue;
        const rgb = app.pixels[fx.id];
        const sampleCount = rgb ? Math.floor(rgb.length / 3) : 32;
        if (sampleCount <= 0) continue;
        const pts = getFixtureScreenPoints(fx, sampleCount, cx, cy, scale);

        if (fx.shape !== "matrix" && fx.shape !== "custom") {
          ctx.save();
          ctx.beginPath();
          for (let i = 0; i < pts.length; i++) {
            if (i === 0) ctx.moveTo(pts[i][0], pts[i][1]);
            else ctx.lineTo(pts[i][0], pts[i][1]);
          }
          if (fx.shape === "ring") ctx.closePath();
          ctx.strokeStyle =
            app.mapEditMode && fx.id === app.selectedFixtureId
              ? "rgba(245, 158, 11, 0.55)"
              : "rgba(255, 255, 255, 0.08)";
          ctx.lineWidth = Math.max(4, 5.2 * dpr);
          ctx.lineCap = "round";
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        const wideBloom = Math.max(20, 28 * dpr);
        const tightBloom = Math.max(9, 13 * dpr);
        const coreRadius = Math.max(2.2, 2.7 * dpr);

        for (let i = 0; i < sampleCount; i++) {
          const r = rgb ? rgb[i * 3] : 24;
          const g = rgb ? rgb[i * 3 + 1] : 20;
          const b = rgb ? rgb[i * 3 + 2] : 16;
          const lum = (r + g + b) / 765;
          if (lum < 0.02) continue;

          const [px, py] = pts[i];
          if (i % 4 === 0 && lum > 0.06) {
            const radW = wideBloom * (0.85 + 0.65 * lum);
            const gWide = ctx.createRadialGradient(px, py, 0, px, py, radW);
            gWide.addColorStop(0, `rgba(${r},${g},${b},${(0.18 * lum).toFixed(3)})`);
            gWide.addColorStop(0.45, `rgba(${r},${g},${b},${(0.06 * lum).toFixed(3)})`);
            gWide.addColorStop(1, `rgba(${r},${g},${b},0)`);
            ctx.fillStyle = gWide;
            ctx.beginPath();
            ctx.arc(px, py, radW, 0, Math.PI * 2);
            ctx.fill();
          }
          if (i % 2 === 0 && lum > 0.05) {
            const radT = tightBloom * (0.7 + 0.5 * lum);
            const gTight = ctx.createRadialGradient(px, py, 0, px, py, radT);
            gTight.addColorStop(0, `rgba(${r},${g},${b},${(0.36 * lum).toFixed(3)})`);
            gTight.addColorStop(1, `rgba(${r},${g},${b},0)`);
            ctx.fillStyle = gTight;
            ctx.beginPath();
            ctx.arc(px, py, radT, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.fillStyle = `rgb(${Math.min(255, r + 38)},${Math.min(255, g + 38)},${Math.min(255, b + 38)})`;
          ctx.beginPath();
          ctx.arc(px, py, coreRadius, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();

        // Selection handle badge in Map Edit mode
        if (app.mapEditMode) {
          const hx = cx + fx.x * scale;
          const hy = cy - fx.y * scale;
          const selected = fx.id === app.selectedFixtureId;
          ctx.save();
          ctx.fillStyle = selected ? "#f59e0b" : "rgba(20, 24, 32, 0.85)";
          ctx.strokeStyle = selected ? "#fff7e6" : "rgba(255, 255, 255, 0.35)";
          ctx.lineWidth = 1.5 * dpr;
          ctx.beginPath();
          ctx.arc(hx, hy, 7 * dpr, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.font = `${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
          ctx.fillStyle = "#f2f4f7";
          ctx.fillText(fx.name, hx + 10 * dpr, hy + 3 * dpr);
          ctx.restore();
        }
      }

      // 32-band spectrum horizon ribbon
      const spec = app.audio.spectrum || [];
      if (spec.length) {
        const barAreaW = Math.min(w * 0.62, 420 * dpr);
        const startX = (w - barAreaW) * 0.5;
        const barW = barAreaW / spec.length;
        const baseY = h - 30 * dpr;
        ctx.save();
        for (let i = 0; i < spec.length; i++) {
          const v = Math.max(0.04, Math.min(1, spec[i] || 0));
          const bh = v * 18 * dpr;
          ctx.fillStyle =
            i < 8
              ? `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.35 + 0.55 * v).toFixed(2)})`
              : `rgba(226, 232, 240, ${(0.16 + 0.42 * v).toFixed(2)})`;
          ctx.fillRect(startX + i * barW + 1, baseY - bh, Math.max(1.5, barW - 2.5), bh);
        }
        ctx.restore();
      }
    }

    renderXYCanvas();
    requestAnimationFrame(renderStageLoop);
  }

  // --- Interactive Stage Drag-Mapping ---
  function setupStageDragMapper() {
    const chamber = $("stageChamber");
    let lastSend = 0;

    function clientToStage(clientX, clientY) {
      const rect = chamber.getBoundingClientRect();
      const { cx, cy, scale, dpr } = app.stageTransformCache;
      const sx = ((clientX - rect.left) * dpr - cx) / Math.max(1, scale);
      const sy = (cy - (clientY - rect.top) * dpr) / Math.max(1, scale);
      return [Math.max(-2.0, Math.min(2.0, sx)), Math.max(-2.0, Math.min(2.0, sy))];
    }

    chamber.addEventListener("pointerdown", (e) => {
      if (!app.mapEditMode) {
        wsSend({ type: "drop", advance_program: false });
        return;
      }
      const [sx, sy] = clientToStage(e.clientX, e.clientY);
      let best = null;
      let bestDist = 0.28;
      for (const fx of app.fixtures) {
        const d = Math.hypot(fx.x - sx, fx.y - sy);
        if (d < bestDist) {
          bestDist = d;
          best = fx;
        }
      }
      if (best) {
        app.selectedFixtureId = best.id;
        app.dragFixtureId = best.id;
        chamber.setPointerCapture(e.pointerId);
        renderMapInspectorUI();
      }
    });

    chamber.addEventListener("pointermove", (e) => {
      if (!app.mapEditMode || !app.dragFixtureId) return;
      const fx = app.fixtures.find((f) => f.id === app.dragFixtureId);
      if (!fx) return;
      const [sx, sy] = clientToStage(e.clientX, e.clientY);
      const dx = sx - fx.x;
      const dy = sy - fx.y;
      fx.x = Number(sx.toFixed(3));
      fx.y = Number(sy.toFixed(3));
      if (Array.isArray(app.geometries[fx.id])) {
        app.geometries[fx.id] = app.geometries[fx.id].map(([px, py, pz]) => [px + dx, py + dy, pz]);
      }
      $("mapX").value = fx.x.toFixed(2);
      $("mapY").value = fx.y.toFixed(2);

      const now = performance.now();
      if (now - lastSend >= 35) {
        lastSend = now;
        wsSend({ type: "fixture_transform", id: fx.id, patch: { x: fx.x, y: fx.y }, persist: false });
      }
    });

    const endDrag = async () => {
      if (!app.dragFixtureId) return;
      const fid = app.dragFixtureId;
      app.dragFixtureId = null;
      const fx = app.fixtures.find((f) => f.id === fid);
      if (fx) {
        wsSend({ type: "fixture_transform", id: fid, patch: { x: fx.x, y: fx.y }, persist: true });
        showToast(`Moved ${fx.name} → (${fx.x.toFixed(2)}, ${fx.y.toFixed(2)})`);
      }
    };
    chamber.addEventListener("pointerup", endDrag);
    chamber.addEventListener("pointercancel", endDrag);
  }

  // --- XY Expression Pad ---
  function renderXYCanvas() {
    const canvas = $("xyCanvas");
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const tw = Math.max(1, Math.round(rect.width * dpr));
    const th = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, tw, th);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(tw * 0.5, 0);
    ctx.lineTo(tw * 0.5, th);
    ctx.moveTo(0, th * 0.5);
    ctx.lineTo(tw, th * 0.5);
    ctx.stroke();

    const px = app.state.speed * tw;
    const py = (1 - app.state.reactivity) * th;

    if (app.xyTrail.length > 1) {
      for (let i = 1; i < app.xyTrail.length; i++) {
        const a = app.xyTrail[i - 1];
        const b = app.xyTrail[i];
        const alpha = (i / app.xyTrail.length) * 0.45;
        ctx.strokeStyle = `rgba(245, 158, 11, ${alpha.toFixed(3)})`;
        ctx.lineWidth = (2 + (i / app.xyTrail.length) * 3) * dpr;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(a.x * tw, (1 - a.y) * th);
        ctx.lineTo(b.x * tw, (1 - b.y) * th);
        ctx.stroke();
      }
    }

    ctx.strokeStyle = "rgba(245, 158, 11, 0.22)";
    ctx.lineWidth = dpr;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, th);
    ctx.moveTo(0, py);
    ctx.lineTo(tw, py);
    ctx.stroke();

    const glow = ctx.createRadialGradient(px, py, 0, px, py, 26 * dpr);
    glow.addColorStop(0, "rgba(245, 158, 11, 0.55)");
    glow.addColorStop(1, "rgba(245, 158, 11, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(px, py, 26 * dpr, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(px, py, 6.5 * dpr, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff7e6";
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();
  }

  function setupXYPad() {
    const pad = $("xyPad");
    let lastSend = 0;

    function updateFromClient(clientX, clientY, forceSend = false) {
      const rect = pad.getBoundingClientRect();
      const x = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const y = Math.max(0, Math.min(1, 1 - (clientY - rect.top) / rect.height));
      app.state.speed = x;
      app.state.reactivity = y;
      app.xyTrail.push({ x, y });
      if (app.xyTrail.length > 26) app.xyTrail.shift();

      $("xyReadout").textContent = `SPD ${Math.round(x * 100)}% · RCT ${Math.round(y * 100)}%`;
      $("sliderSpeed").value = Math.round(x * 100);
      $("valSpeed").textContent = `${Math.round(x * 100)}%`;
      $("sliderReactivity").value = Math.round(y * 100);
      $("valReactivity").textContent = `${Math.round(y * 100)}%`;

      const now = performance.now();
      if (forceSend || now - lastSend >= 28) {
        lastSend = now;
        wsSend({ type: "xy", x, y });
      }
    }

    pad.addEventListener("pointerdown", (e) => {
      pad.setPointerCapture(e.pointerId);
      app.xyDragging = true;
      updateFromClient(e.clientX, e.clientY, true);
    });
    pad.addEventListener("pointermove", (e) => {
      if (!app.xyDragging) return;
      updateFromClient(e.clientX, e.clientY, false);
    });
    const endDrag = (e) => {
      if (!app.xyDragging) return;
      app.xyDragging = false;
      updateFromClient(e.clientX, e.clientY, true);
    };
    pad.addEventListener("pointerup", endDrag);
    pad.addEventListener("pointercancel", endDrag);
  }

  // --- Camera Gray-Code Blob Detector ---
  function extractBrightBlobsFromVideo(videoEl) {
    const w = 160;
    const h = 120;
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    ctx.drawImage(videoEl, 0, 0, w, h);
    const data = ctx.getImageData(0, 0, w, h).data;
    const blobs = [];
    const stride = 2;
    for (let y = 1; y < h - 1; y += stride) {
      for (let x = 1; x < w - 1; x += stride) {
        const idx = (y * w + x) * 4;
        const luma = (data[idx] + data[idx + 1] + data[idx + 2]) / 765;
        if (luma > 0.78) {
          blobs.push([Number(((x / w) * 2 - 1).toFixed(4)), Number((1 - (y / h) * 2).toFixed(4)), Number(luma.toFixed(3))]);
        }
      }
    }
    return blobs;
  }

  // --- Phone / Browser Mic FFT Streamer ---
  async function togglePhoneMic() {
    const btn = $("btnTogglePhoneMic");
    if (app.phoneMicStream) {
      clearInterval(app.phoneMicTimer);
      app.phoneMicStream.getTracks().forEach((t) => t.stop());
      app.phoneMicStream = null;
      btn.textContent = "START PHONE MIC STREAM";
      showToast("Phone mic stopped");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("phoneMicNote").textContent = "Browser microphone requires HTTPS or localhost. On Radxa AP HTTP, use USB Line-In/Mic.";
      showToast("Mic requires HTTPS or localhost");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      analyser.smoothingTimeConstant = 0.65;
      source.connect(analyser);

      const bins = new Uint8Array(analyser.frequencyBinCount);
      app.phoneMicStream = stream;
      btn.textContent = "STOP PHONE MIC STREAM";
      showToast("Streaming phone mic → PRISM");
      await api("/api/audio", { method: "PUT", body: JSON.stringify({ source: "browser" }) });

      app.phoneMicTimer = setInterval(() => {
        analyser.getByteFrequencyData(bins);
        const spec = [];
        let sumSq = 0;
        for (let i = 0; i < 32; i++) {
          const lo = Math.floor(Math.pow(i / 32, 1.8) * (bins.length - 1));
          const hi = Math.max(lo + 1, Math.floor(Math.pow((i + 1) / 32, 1.8) * (bins.length - 1)));
          let acc = 0;
          for (let j = lo; j < hi; j++) acc += bins[j];
          const val = acc / Math.max(1, hi - lo) / 255;
          spec.push(Number(val.toFixed(3)));
          sumSq += val * val;
        }
        const rms = Math.sqrt(sumSq / 32);
        wsSend({ type: "browser_audio", spectrum: spec, rms: Number(rms.toFixed(3)) });
      }, 33);
    } catch (err) {
      $("phoneMicNote").textContent = `Mic error: ${err.message}`;
      showToast(`Mic denied: ${err.message}`);
    }
  }

  // --- Wire Event Handlers ---
  function bindEvents() {
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.nav;
        document.querySelectorAll("[data-nav]").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.dataset.tab === target));
      });
    });

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.mode;
        sendControl({ engine_mode: mode });
        showToast(`Engine Mode → ${mode.toUpperCase()}`);
      });
    });

    $("btnAutoVj").addEventListener("click", () => {
      const next = !app.state.auto_vj;
      sendControl({ auto_vj: next });
      showToast(next ? "Semantic AI VJ ARMED" : "Manual VJ Control");
    });

    $("btnMapDrag").addEventListener("click", () => {
      app.mapEditMode = !app.mapEditMode;
      $("btnMapDrag").setAttribute("aria-pressed", String(app.mapEditMode));
      $("stageChamber").classList.toggle("map-editing", app.mapEditMode);
      showToast(app.mapEditMode ? "Stage Drag-Map ON — drag dots on canvas" : "Stage Drag-Map OFF");
    });

    $("btnCinema").addEventListener("click", () => {
      const expanded = $("stageChamber").classList.toggle("cinema");
      $("btnCinema").setAttribute("aria-pressed", String(expanded));
    });

    // Tactile Sliders
    $("sliderBrightness").addEventListener("input", (e) => sendControl({ brightness: Number(e.target.value) / 100 }));
    $("sliderSpeed").addEventListener("input", (e) => sendControl({ speed: Number(e.target.value) / 100 }));
    $("sliderReactivity").addEventListener("input", (e) => sendControl({ reactivity: Number(e.target.value) / 100 }));
    $("sliderTrail").addEventListener("input", (e) => sendControl({ trail: Number(e.target.value) / 100 }));
    $("sliderGamma").addEventListener("input", (e) => sendControl({ gamma: Number(e.target.value) / 10 }));
    $("sliderHueShift").addEventListener("input", (e) => sendControl({ hue_shift: Number(e.target.value) }));
    $("sliderAggression").addEventListener("input", (e) => sendControl({ auto_aggression: Number(e.target.value) / 100 }));
    $("btnSymmetry").addEventListener("click", () => sendControl({ symmetry: !app.state.symmetry }));

    // Hold Pads
    const bindHoldPad = (el, key) => {
      el.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        el.setPointerCapture(e.pointerId);
        sendControl({ [key]: true });
      });
      const release = () => sendControl({ [key]: false });
      el.addEventListener("pointerup", release);
      el.addEventListener("pointercancel", release);
    };
    bindHoldPad($("padBlinder"), "blinder");
    bindHoldPad($("padStrobe"), "strobe");

    $("padDrop").addEventListener("click", () => {
      if (!wsSend({ type: "drop", advance_program: true })) {
        api("/api/fx/drop", { method: "POST", body: JSON.stringify({ advance_program: true }) }).catch(() => {});
      }
      showToast("DROP HIT");
    });
    $("padFreeze").addEventListener("click", () => sendControl({ freeze: !app.state.freeze }));
    $("padBlackout").addEventListener("click", () => sendControl({ blackout: !app.state.blackout }));
    $("padTap").addEventListener("click", () => {
      if (!wsSend({ type: "tap_bpm" })) api("/api/bpm/tap", { method: "POST" }).catch(() => {});
    });

    // ELM Layers & Media
    $("btnAddLayer").addEventListener("click", async () => {
      const idx = app.layers.length + 1;
      await api("/api/layers", {
        method: "POST",
        body: JSON.stringify({
          id: `layer-${Date.now()}`,
          name: `Layer ${idx} Shader`,
          source_type: "canvas",
          canvas_shader: "shader_tunnel",
          zones: ["all"],
          blend_mode: "add",
          opacity: 0.65,
          enabled: true,
          audio_stem: "full",
        }),
      });
      showToast("Added ELM compositor layer");
      await refreshState();
    });

    $("inputMediaUpload").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          await api("/api/media", {
            method: "POST",
            body: JSON.stringify({ name: file.name.replace(/\.[^.]+$/, ""), data_b64: reader.result }),
          });
          showToast(`Loaded media clip: ${file.name}`);
          await refreshState();
        } catch (err) {
          showToast(`Upload failed: ${err.message}`);
        }
      };
      reader.readAsDataURL(file);
      e.target.value = "";
    });

    // ELM Stage Mapper & Locator
    $("selectMapFixture").addEventListener("change", (e) => {
      app.selectedFixtureId = e.target.value;
      renderMapInspectorUI();
    });

    $("btnApplyMapTransform").addEventListener("click", async () => {
      if (!app.selectedFixtureId) return;
      const zones = $("mapZones")
        .value.split(",")
        .map((z) => z.trim().toLowerCase())
        .filter(Boolean);
      const ctrlId = $("mapController").value || null;
      await api(`/api/fixtures/${encodeURIComponent(app.selectedFixtureId)}/transform`, {
        method: "PATCH",
        body: JSON.stringify({
          shape: $("mapShape").value,
          controller_id: ctrlId,
          start_pixel: Number($("mapStartPixel").value || 0),
          zones,
          x: Number($("mapX").value || 0),
          y: Number($("mapY").value || 0),
          z: Number($("mapZ").value || 0),
          angle: Number($("mapAngle").value || 0),
          length: Number($("mapLength").value || 0.85),
          matrix_width: Number($("mapMatW").value || 0),
          matrix_height: Number($("mapMatH").value || 0),
          reverse: $("mapReverse").checked,
        }),
      });
      showToast("Saved ELM spatial patch");
      await refreshState();
    });

    $("inputBackdropUpload").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          await api("/api/stage/backdrop", { method: "PUT", body: JSON.stringify({ data_url: reader.result }) });
          loadBackdropImage(reader.result);
          showToast("Stage photo backdrop loaded");
        } catch (err) {
          showToast(`Backdrop error: ${err.message}`);
        }
      };
      reader.readAsDataURL(file);
      e.target.value = "";
    });

    $("btnClearBackdrop").addEventListener("click", async () => {
      await api("/api/stage/backdrop", { method: "PUT", body: JSON.stringify({ data_url: null }) });
      loadBackdropImage(null);
      showToast("Cleared stage backdrop");
    });

    $("btnToggleLocator").addEventListener("click", async () => {
      const next = !app.locator.active;
      const res = await api("/api/locator", {
        method: "POST",
        body: JSON.stringify({
          active: next,
          fixture_id: app.selectedFixtureId,
          mode: app.locator.mode || "chase",
          pixel_index: app.locator.pixel_index || 0,
        }),
      });
      app.locator = res.locator;
      renderMapInspectorUI();
      showToast(next ? "Physical Pixel Locator ACTIVE" : "Pixel Locator stopped");
    });

    $("btnStopLocator").addEventListener("click", async () => {
      const res = await api("/api/locator", { method: "POST", body: JSON.stringify({ active: false }) });
      app.locator = res.locator;
      renderMapInspectorUI();
    });

    document.querySelectorAll("[data-loc-mode]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await api("/api/locator", {
          method: "POST",
          body: JSON.stringify({
            active: true,
            fixture_id: app.selectedFixtureId,
            mode: btn.dataset.locMode,
            pixel_index: Number($("sliderLocatorPixel").value || 0),
          }),
        });
        app.locator = res.locator;
      });
    });

    $("sliderLocatorPixel").addEventListener("input", (e) => {
      const idx = Number(e.target.value);
      $("valLocatorPixel").textContent = `#${idx}`;
      wsSend({ type: "locator", active: true, fixture_id: app.selectedFixtureId, mode: "pixel", pixel_index: idx });
    });

    // Camera Gray-Code Auto-Mapper
    $("btnStartGrayCode").addEventListener("click", async () => {
      if (!app.selectedFixtureId) return;
      const res = await api("/api/mapping/graycode/start", {
        method: "POST",
        body: JSON.stringify({ fixture_id: app.selectedFixtureId }),
      });
      app.graySession = res.session;
      renderGrayCodeUI();
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
          app.grayStream = stream;
          const vid = $("grayCameraPreview");
          vid.srcObject = stream;
          vid.classList.remove("hidden");
        } catch (_) {
          showToast("Camera unavailable — using manual/API Gray-code mode");
        }
      }
    });

    $("btnCaptureGrayStep").addEventListener("click", async () => {
      if (!app.graySession) return;
      const vid = $("grayCameraPreview");
      const blobs = app.grayStream && vid.readyState >= 2 ? extractBrightBlobsFromVideo(vid) : [];
      const res = await api("/api/mapping/graycode/blobs", {
        method: "POST",
        body: JSON.stringify({ step_index: app.graySession.step_index, blobs }),
      });
      app.graySession = res.session;
      renderGrayCodeUI();
    });

    $("btnDecodeGrayCode").addEventListener("click", async () => {
      try {
        const res = await api("/api/mapping/graycode/decode", {
          method: "POST",
          body: JSON.stringify({ apply_to_fixture: true }),
        });
        app.graySession = res.session;
        showToast(`Auto-mapped ${res.decoded_count} LEDs!`);
        await refreshState();
      } catch (err) {
        showToast(`Decode failed: ${err.message}`);
      }
    });

    $("btnStopGrayCode").addEventListener("click", async () => {
      await api("/api/mapping/graycode/stop", { method: "POST" });
      if (app.grayStream) {
        app.grayStream.getTracks().forEach((t) => t.stop());
        app.grayStream = null;
      }
      $("grayCameraPreview").classList.add("hidden");
      app.graySession = null;
      renderGrayCodeUI();
    });

    // Controllers Form
    $("formAddController").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      const name = String(fd.get("name") || "").trim();
      const id = `ctrl-${name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || Date.now()}`;
      await api("/api/controllers", {
        method: "POST",
        body: JSON.stringify({
          id,
          name,
          host: String(fd.get("host") || "").trim(),
          protocol: String(fd.get("protocol") || "ddp"),
          pixel_format: String(fd.get("pixel_format") || "rgb"),
          led_count: Number(fd.get("led_count") || 360),
          hardware: String(fd.get("hardware") || "dig-next-2"),
          simulated: fd.get("simulated") === "on",
          enabled: true,
        }),
      });
      e.target.reset();
      showToast(`Saved controller ${name}`);
      await refreshState();
    });

    // LedFx Integration Buttons
    $("btnLedfxConnect").addEventListener("click", async () => {
      const url = $("inputLedfxUrl").value.trim();
      if (!url) return;
      const snap = await api("/api/ledfx/config", { method: "PUT", body: JSON.stringify({ enabled: true, base_url: url }) });
      renderLedFxUI(snap);
      showToast(snap.connected ? `LedFx Connected (${snap.version})` : "LedFx unreachable");
    });
    $("btnLedfxRefresh").addEventListener("click", async () => renderLedFxUI(await api("/api/ledfx")));
    $("btnLedfxDiscover").addEventListener("click", async () => {
      const res = await api("/api/ledfx/discover", { method: "POST" });
      renderLedFxUI(res.ledfx);
      showToast(res.status === "ok" ? "LedFx WLED scan triggered" : "LedFx offline");
    });
    $("btnLedfxSync").addEventListener("click", async () => {
      const res = await api("/api/ledfx/sync", { method: "POST" });
      renderLedFxUI(res.ledfx);
      showToast(res.connected ? `Synced ${(res.added || []).length} node(s)` : "LedFx offline");
    });
    $("btnLedfxPack").addEventListener("click", async () => {
      const res = await api("/api/ledfx/scene-pack", { method: "POST" });
      renderLedFxUI(res.ledfx);
      showToast((res.deployed || []).length ? `Pushed ${res.deployed.length} VJ scenes` : res.reason || "LedFx offline");
    });
    $("btnLedfxFlashWarm").addEventListener("click", () =>
      api("/api/ledfx/oneshot", { method: "POST", body: JSON.stringify({ color: "#ffd89b", ramp: 10, hold: 180, fade: 650 }) })
    );
    $("btnLedfxFlashCyan").addEventListener("click", () =>
      api("/api/ledfx/oneshot", { method: "POST", body: JSON.stringify({ color: "#38bdf8", ramp: 5, hold: 140, fade: 500 }) })
    );

    // WLED Discovery, Probe & Manual Add
    $("btnDiscoverWled").addEventListener("click", async () => {
      showToast("Scanning LAN for WLED (_wled._tcp)...");
      try {
        const res = await api("/api/fixtures/discover", { method: "POST", body: JSON.stringify({ timeout: 2.2, auto_add: true }) });
        const found = (res.discovered || []).length;
        showToast(found ? `Found ${found} WLED node(s), added ${(res.added || []).length}` : "No WLED nodes found");
        await refreshState();
      } catch (err) {
        showToast(`Scan error: ${err.message}`);
      }
    });

    $("btnProbeWled").addEventListener("click", async () => {
      const host = $("inputProbeIp").value.trim();
      if (!host) return;
      try {
        const res = await api("/api/fixtures/probe", { method: "POST", body: JSON.stringify({ host }) });
        const dev = res.device;
        const id = dev.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || `wled-${Date.now()}`;
        await api("/api/fixtures", {
          method: "POST",
          body: JSON.stringify({
            id,
            name: dev.name,
            host: dev.host,
            port: 4048,
            led_count: dev.led_count,
            hardware: dev.hardware_guess,
            shape: dev.is_matrix ? "matrix" : "bar",
            role: "accent",
            x: 0.0,
            y: 0.25,
            simulated: false,
            enabled: true,
          }),
        });
        $("inputProbeIp").value = "";
        showToast(`Added ${dev.name} (${dev.led_count}px · ${dev.hardware_guess})`);
        await refreshState();
      } catch (err) {
        showToast(`Probe failed: ${err.message}`);
      }
    });

    $("formAddFixture").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      const name = String(fd.get("name") || "").trim();
      const id = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || `node-${Date.now()}`;
      const role = String(fd.get("role") || "center");
      const posMap = { center: [0, -0.44], left: [-0.78, 0.02], right: [0.78, 0.02], halo: [0, 0.08], overhead: [0, 0.56], accent: [0, 0.3] };
      const [x, y] = posMap[role] || [0, 0];
      await api("/api/fixtures", {
        method: "POST",
        body: JSON.stringify({
          id,
          name,
          host: String(fd.get("host") || "").trim(),
          port: 4048,
          led_count: Number(fd.get("led_count") || 144),
          hardware: String(fd.get("hardware") || "custom"),
          shape: String(fd.get("shape") || "bar"),
          role,
          x,
          y,
          angle: role === "left" ? 78 : role === "right" ? -78 : 0,
          simulated: fd.get("simulated") === "on",
          enabled: true,
        }),
      });
      e.target.reset();
      showToast(`Saved prop ${name}`);
      await refreshState();
    });

    // Audio & AI Controls
    document.querySelectorAll("[data-audio-src]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const src = btn.dataset.audioSrc;
        await api("/api/audio", { method: "PUT", body: JSON.stringify({ source: src }) });
        showToast(`Audio Source → ${src.toUpperCase()}`);
        await refreshState();
      });
    });

    $("selectAudioDevice").addEventListener("change", async (e) => {
      const idx = e.target.value === "" ? null : Number(e.target.value);
      await api("/api/audio", { method: "PUT", body: JSON.stringify({ source: "live", device_index: idx }) });
      await refreshState();
    });

    $("btnTogglePhoneMic").addEventListener("click", togglePhoneMic);

    $("sliderGain").addEventListener("change", async (e) => {
      const gain = Number(e.target.value) / 100;
      $("valGain").textContent = `${gain.toFixed(1)}x`;
      await api("/api/audio", { method: "PUT", body: JSON.stringify({ gain }) });
    });

    $("sliderNoise").addEventListener("change", async (e) => {
      const nf = Number(e.target.value) / 100;
      $("valNoise").textContent = `${Math.round(nf * 100)}%`;
      await api("/api/audio", { method: "PUT", body: JSON.stringify({ noise_floor: nf }) });
    });

    $("chkPerBandAgc").addEventListener("change", (e) =>
      api("/api/audio", { method: "PUT", body: JSON.stringify({ per_band_agc: e.target.checked }) })
    );
    $("chkHpss").addEventListener("change", (e) =>
      api("/api/audio", { method: "PUT", body: JSON.stringify({ hpss_enabled: e.target.checked }) })
    );
    $("chkVibeSteer").addEventListener("change", (e) =>
      api("/api/audio-ai", { method: "PUT", body: JSON.stringify({ vibe_steering: e.target.checked }) })
    );
    $("chkKeyHue").addEventListener("change", (e) =>
      api("/api/audio-ai", { method: "PUT", body: JSON.stringify({ key_hue_shift: e.target.checked }) })
    );

    // Show Control buttons
    $("btnToggleDmxIn").addEventListener("click", async () => {
      const cur = !!(app.snapshot && app.snapshot.show_control && app.snapshot.show_control.config.dmx_in_enabled);
      await api("/api/show-control", { method: "PUT", body: JSON.stringify({ dmx_in_enabled: !cur }) });
      showToast(!cur ? "DMX-In listener enabled" : "DMX-In listener stopped");
      await refreshState();
    });
    $("btnRescanShowCtrl").addEventListener("click", () => refreshState());

    // Mac <-> Radxa Show Bundle Export / Import / Direct Push
    $("btnExportShow").addEventListener("click", async () => {
      try {
        const convertLive = $("chkPushConvertLive").checked;
        const bundle = await api(`/api/show/export?convert_sim_to_live=${convertLive ? "true" : "false"}`);
        const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        const safeName = String(bundle.name || "prism-show").toLowerCase().replace(/[^a-z0-9]+/g, "-");
        a.href = url;
        a.download = `${safeName}.prism.json`;
        a.click();
        URL.revokeObjectURL(url);
        showToast(`Exported ${a.download} (${(bundle.fixtures || []).length} props)`);
      } catch (err) {
        showToast(`Export failed: ${err.message}`);
      }
    });

    $("inputImportShow").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const bundle = JSON.parse(String(reader.result || "{}"));
          const convertLive = $("chkPushConvertLive").checked;
          const res = await api("/api/show/import", {
            method: "POST",
            body: JSON.stringify({ bundle, convert_sim_to_live: convertLive }),
          });
          showToast(`Imported show "${res.imported.name}" (${res.imported.fixtures} props)`);
          await refreshState();
        } catch (err) {
          showToast(`Import failed: ${err.message}`);
        }
      };
      reader.readAsText(file);
      e.target.value = "";
    });

    $("btnPushToRadxa").addEventListener("click", async () => {
      const targetUrl = $("inputRadxaPushUrl").value.trim();
      if (!targetUrl) return;
      showToast(`Pushing show bundle → ${targetUrl}...`);
      try {
        const res = await api("/api/show/push", {
          method: "POST",
          body: JSON.stringify({
            target_url: targetUrl,
            convert_sim_to_live: $("chkPushConvertLive").checked,
            include_fseq: true,
          }),
        });
        const imp = (res.remote && res.remote.imported) || {};
        const seqNote = imp.xlights_sequences ? `, ${imp.xlights_sequences} .fseq` : "";
        showToast(`Deployed to Radxa (${imp.fixtures || 0} props, ${imp.layers || 0} layers${seqNote})!`);
      } catch (err) {
        showToast(`Push failed: ${err.message}`);
      }
    });

    // Open-Source xLights XML Layout Import/Export & Native FSEQ v1/v2 Deck
    $("inputImportXlightsXml").addEventListener("change", async (e) => {
      const files = Array.from(e.target.files || []);
      if (!files.length) return;
      try {
        let rgbeffectsXml = null;
        let networksXml = null;
        for (const f of files) {
          const text = await f.text();
          const lowName = f.name.toLowerCase();
          if (lowName.includes("network") || /<Networks[\s>]/i.test(text)) {
            networksXml = text;
          } else if (lowName.includes("rgb") || /<xrgb[\s>]/i.test(text) || /<models[\s>]/i.test(text)) {
            rgbeffectsXml = text;
          } else if (!rgbeffectsXml) {
            rgbeffectsXml = text;
          }
        }
        if (!rgbeffectsXml) {
          showToast("Select xlights_rgbeffects.xml (optionally alongside xlights_networks.xml)");
          return;
        }
        const simulated = $("chkXlightsImportSim").checked;
        const res = await api("/api/xlights/import-layout", {
          method: "POST",
          body: JSON.stringify({
            rgbeffects_xml: rgbeffectsXml,
            networks_xml: networksXml,
            replace_existing: true,
            simulated,
          }),
        });
        const imp = res.imported || {};
        showToast(`Imported xLights layout: ${imp.fixtures || 0} models, ${imp.controllers || 0} controller(s)`);
        await refreshState();
      } catch (err) {
        showToast(`xLights import failed: ${err.message}`);
      } finally {
        e.target.value = "";
      }
    });

    $("btnExportXlightsXml").addEventListener("click", async () => {
      try {
        const res = await api("/api/xlights/export-layout");
        const downloadText = (filename, content) => {
          const blob = new Blob([content], { type: "application/xml" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = filename;
          a.click();
          URL.revokeObjectURL(url);
        };
        downloadText("xlights_networks.xml", res.networks_xml);
        setTimeout(() => downloadText("xlights_rgbeffects.xml", res.rgbeffects_xml), 180);
        showToast("Exported xlights_networks.xml & xlights_rgbeffects.xml");
      } catch (err) {
        showToast(`xLights export failed: ${err.message}`);
      }
    });

    $("inputUploadFseq").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const cleanName = file.name.replace(/\.fseq$/i, "");
          const res = await api("/api/xlights/sequences", {
            method: "POST",
            body: JSON.stringify({
              name: cleanName,
              data_b64: reader.result,
              auto_play: false,
            }),
          });
          const seq = res.sequence || {};
          showToast(`Loaded ${seq.name} (${seq.frame_count}f @ ${seq.fps} FPS · ${seq.compression})`);
          await refreshState();
        } catch (err) {
          showToast(`FSEQ upload failed: ${err.message}`);
        }
      };
      reader.readAsDataURL(file);
      e.target.value = "";
    });

    const sendXlightsCmd = async (payload, useWs = false) => {
      if (useWs && wsSend({ type: "xlights_player", ...payload })) return;
      try {
        const res = await api("/api/xlights/player", { method: "POST", body: JSON.stringify(payload) });
        if (res.player) {
          app.xlights = res.player;
          syncXlightsLiveUI();
        }
      } catch (err) {
        showToast(`FSEQ player error: ${err.message}`);
      }
    };

    $("selectFseqSequence").addEventListener("change", (e) => {
      if (e.target.value) sendXlightsCmd({ sequence_id: e.target.value });
    });

    $("btnDeleteFseq").addEventListener("click", async () => {
      const seqId = $("selectFseqSequence").value;
      if (!seqId) return;
      await api(`/api/xlights/sequences/${encodeURIComponent(seqId)}`, { method: "DELETE" });
      showToast("Removed .fseq sequence");
      await refreshState();
    });

    $("btnFseqPlay").addEventListener("click", () => {
      const seqId = $("selectFseqSequence").value || undefined;
      sendXlightsCmd({ action: "play", sequence_id: seqId });
    });
    $("btnFseqPause").addEventListener("click", () => sendXlightsCmd({ action: "pause" }));
    $("btnFseqStop").addEventListener("click", () => sendXlightsCmd({ action: "stop" }));
    $("btnFseqLoop").addEventListener("click", () => sendXlightsCmd({ loop: !app.xlights.loop }));

    $("sliderFseqSeek").addEventListener("input", (e) => {
      const dur = Number(app.xlights.duration_sec || 0);
      if (dur <= 0) return;
      const pos = (Number(e.target.value) / 1000) * dur;
      sendXlightsCmd({ position_sec: pos }, true);
    });

    $("selectFseqBlend").addEventListener("change", (e) => sendXlightsCmd({ blend_mode: e.target.value }));

    $("sliderFseqOpacity").addEventListener("input", (e) => {
      const op = Number(e.target.value) / 100;
      $("valFseqOpacity").textContent = `${Math.round(op * 100)}%`;
      sendXlightsCmd({ opacity: op }, true);
    });

    // Universal AI OSC-Out Bridge
    $("btnSaveOscOut").addEventListener("click", async () => {
      try {
        await api("/api/osc-out", {
          method: "PUT",
          body: JSON.stringify({
            enabled: $("chkOscOutEnabled").checked,
            host: $("inputOscOutHost").value.trim() || "127.0.0.1",
            port: Number($("inputOscOutPort").value || 9000),
            profile: $("selectOscOutProfile").value,
            rate_hz: Number($("inputOscOutRate").value || 30),
          }),
        });
        showToast("Saved Universal AI OSC-Out settings");
        await refreshState();
      } catch (err) {
        showToast(`OSC-Out error: ${err.message}`);
      }
    });

    $("btnTestOscOut").addEventListener("click", async () => {
      try {
        const res = await api("/api/osc-out/test", { method: "POST" });
        showToast(`Sent ${res.packets_sent} OSC-Out test bundle(s)`);
        await refreshState();
      } catch (err) {
        showToast(`OSC test failed: ${err.message}`);
      }
    });
  }

  function renderXlightsUI() {
    const sel = $("selectFseqSequence");
    if (!sel) return;
    sel.innerHTML = "";
    if (!app.xlightsSequences.length) {
      sel.innerHTML = `<option value="">(Upload a .fseq v1/v2 file)</option>`;
    } else {
      for (const s of app.xlightsSequences) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.name} (${s.duration_sec}s · ${s.fps}fps · ${s.channel_count}ch)`;
        if (s.id === app.xlights.active_id) opt.selected = true;
        sel.appendChild(opt);
      }
    }
    syncXlightsLiveUI();
  }

  function syncXlightsLiveUI() {
    const xl = app.xlights || {};
    const badge = $("xlightsStatusBadge");
    if (!badge) return;
    if (xl.playing) {
      badge.textContent = "PLAYING .FSEQ";
      badge.classList.add("online");
    } else if (xl.engaged) {
      badge.textContent = "PAUSED .FSEQ";
      badge.classList.add("online");
    } else {
      badge.textContent = xl.sequence_count ? `${xl.sequence_count} LOADED` : "IDLE";
      badge.classList.remove("online");
    }

    const loopBtn = $("btnFseqLoop");
    if (loopBtn) {
      loopBtn.setAttribute("aria-pressed", String(!!xl.loop));
      loopBtn.textContent = `LOOP: ${xl.loop ? "ON" : "OFF"}`;
    }

    const dur = Number(xl.duration_sec || 0);
    const pos = Number(xl.position_sec || 0);
    const timeEl = $("valFseqTime");
    if (timeEl) {
      timeEl.textContent = `${pos.toFixed(1)}s / ${dur.toFixed(1)}s · F ${xl.frame_index || 0}/${xl.frame_count || 0}`;
    }

    const seek = $("sliderFseqSeek");
    if (seek && document.activeElement !== seek) {
      seek.value = dur > 0 ? String(Math.round((pos / dur) * 1000)) : "0";
    }

    const blendSel = $("selectFseqBlend");
    if (blendSel && xl.blend_mode && document.activeElement !== blendSel) {
      blendSel.value = xl.blend_mode;
    }

    const opSlider = $("sliderFseqOpacity");
    if (opSlider && document.activeElement !== opSlider && typeof xl.opacity === "number") {
      opSlider.value = String(Math.round(xl.opacity * 100));
      $("valFseqOpacity").textContent = `${Math.round(xl.opacity * 100)}%`;
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    setupXYPad();
    setupStageDragMapper();
    refreshState();
    connectWS();
    requestAnimationFrame(renderStageLoop);
  });
})();
