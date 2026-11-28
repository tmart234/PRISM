/* PRISM VJ — Real-time Spatial Stage Visualizer & Mobile Performance Deck */

(() => {
  "use strict";

  const app = {
    ws: null,
    reconnectTimer: null,
    snapshot: null,
    fixtures: [],
    programs: [],
    palettes: [],
    state: {
      program: "abyssal_aurora",
      palette: "solar_flare",
      brightness: 0.92,
      speed: 0.55,
      reactivity: 0.72,
      trail: 0.45,
      gamma: 1.9,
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
      beat: false,
      beat_pulse: 0,
      bpm: 126.0,
      phrase_bar: 1,
      spectrum: new Array(32).fill(0),
      source: "demo",
    },
    conductor: { energy_state: "GROOVE", last_cue_reason: "Tracking live set" },
    pixels: {}, // fixture_id -> Uint8Array (RGB triplets)
    xyTrail: [],
    xyDragging: false,
    phoneMicStream: null,
    phoneMicTimer: null,
  };

  // --- DOM Helpers ---
  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toastBanner");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), 2400);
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
        app.conductor = msg.conductor || app.conductor;
        app.engineMode = msg.engine_mode || app.engineMode;
        if (msg.state) {
          // Avoid fighting user's finger during active XY drag
          const keepSpeed = app.xyDragging ? app.state.speed : msg.state.speed;
          const keepReact = app.xyDragging ? app.state.reactivity : msg.state.reactivity;
          Object.assign(app.state, msg.state);
          app.state.speed = keepSpeed;
          app.state.reactivity = keepReact;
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
    app.fixtures = snap.fixtures || [];
    app.programs = snap.programs || [];
    app.palettes = snap.palettes || [];
    app.engineMode = snap.engine_mode || "native";
    if (snap.state) Object.assign(app.state, snap.state);
    if (snap.audio) app.audio = snap.audio;
    if (snap.conductor) app.conductor = snap.conductor;

    renderProgramsUI();
    renderPalettesUI();
    renderFixturesUI();
    renderLedFxUI(snap.ledfx);
    renderAudioUI(snap);
    renderNetworkInfo(snap);
    syncControlsUI();
    updateLiveHUD(snap.fps || 0);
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

    const eState = app.conductor.energy_state || "GROOVE";
    const tag = $("hudEnergyState");
    tag.textContent = eState;
    tag.dataset.state = eState;

    const barStr = String(app.audio.phrase_bar || 1).padStart(2, "0");
    $("hudPhrase").textContent = `BAR ${barStr}/16`;
    const bpmText = Number(app.audio.bpm || 126).toFixed(1);
    $("hudBpm").textContent = bpmText;
    $("tapBpmSub").textContent = bpmText;

    $("hudFps").textContent = `${Math.round(fps || 60)} FPS`;
    const enabledCount = app.fixtures.filter((f) => f.enabled).length;
    $("hudNodes").textContent = `${enabledCount} NODE${enabledCount === 1 ? "" : "S"}`;
    const srcMap = { demo: "SYNTH", live: "MIC/LINE", browser: "PHONE MIC" };
    $("hudAudioSrc").textContent = srcMap[app.audio.source] || "SYNTH";
    $("hudCueReason").textContent = app.conductor.last_cue_reason || "Tracking live set";

    // Update 4-band meters in Rig tab
    $("meterSub").style.height = `${Math.max(5, Math.round((app.audio.sub || 0) * 100))}%`;
    $("meterBass").style.height = `${Math.max(5, Math.round((app.audio.bass || 0) * 100))}%`;
    $("meterMid").style.height = `${Math.max(5, Math.round((app.audio.mid || 0) * 100))}%`;
    $("meterHigh").style.height = `${Math.max(5, Math.round((app.audio.high || 0) * 100))}%`;

    // Sync active highlights cleanly if Auto-VJ shifted program or palette
    document.querySelectorAll("[data-program-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.programId === app.state.program);
    });
    document.querySelectorAll("[data-palette-id]").forEach((el) => {
      el.classList.toggle("active", el.dataset.paletteId === app.state.palette);
    });
  }

  // --- Render Dynamic UI Lists ---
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

  function renderFixturesUI() {
    const container = $("fixtureList");
    container.innerHTML = "";
    if (!app.fixtures.length) {
      container.innerHTML = `<p class="empty-note">No WLED nodes configured. Tap Auto-Discover or probe a Dig2Go / Dig-Next-2 IP.</p>`;
      return;
    }

    for (const fx of app.fixtures) {
      const row = document.createElement("div");
      row.className = "fixture-row";
      const stats = fx.stats || {};
      const statusLabel = fx.simulated ? "SIMULATED" : `${Math.round(stats.fps || 0)} FPS DDP`;

      row.innerHTML = `
        <div class="fixture-top">
          <div>
            <div class="fixture-name">${fx.name}</div>
            <div class="fixture-meta">${fx.host}:${fx.port} · ${fx.led_count}px · ${fx.shape}</div>
          </div>
          <div style="display:flex;gap:5px;align-items:center;">
            <span class="hw-tag">${fx.hardware}</span>
            <span class="hw-tag ${fx.simulated ? "sim" : ""}">${statusLabel}</span>
          </div>
        </div>
        <div class="fixture-actions">
          <button class="mini-btn" data-act="toggle">${fx.enabled ? "ENABLED" : "MUTED"}</button>
          <button class="mini-btn" data-act="sim">${fx.simulated ? "SWITCH TO LIVE IP" : "SET SIMULATED"}</button>
          <button class="mini-btn" data-act="identify">IDENTIFY</button>
          <button class="mini-btn" data-act="optimize">OPT DDP</button>
          <button class="mini-btn danger-btn" data-act="delete">REMOVE</button>
        </div>
      `;

      row.querySelector('[data-act="toggle"]').addEventListener("click", async () => {
        const updated = { ...fx, enabled: !fx.enabled };
        delete updated.stats;
        await api(`/api/fixtures/${encodeURIComponent(fx.id)}`, { method: "PUT", body: JSON.stringify(updated) });
        await refreshState();
      });

      row.querySelector('[data-act="sim"]').addEventListener("click", async () => {
        const updated = { ...fx, simulated: !fx.simulated };
        delete updated.stats;
        await api(`/api/fixtures/${encodeURIComponent(fx.id)}`, { method: "PUT", body: JSON.stringify(updated) });
        showToast(updated.simulated ? `${fx.name} → Simulated` : `${fx.name} → Live DDP ${fx.host}`);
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
    const src = cfg.source || "demo";
    const labels = { demo: "CLUB SYNTH", live: "SBC MIC/LINE", browser: "PHONE MIC" };
    $("audioSourceBadge").textContent = labels[src] || src.toUpperCase();

    document.querySelectorAll("[data-audio-src]").forEach((b) => {
      b.classList.toggle("active", b.dataset.audioSrc === src);
    });
    $("demoGroovePanel").classList.toggle("hidden", src !== "demo");
    $("liveDevicePanel").classList.toggle("hidden", src !== "live");
    $("browserMicPanel").classList.toggle("hidden", src !== "browser");

    // Demo grooves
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

    // Live sounddevice inputs
    const sel = $("selectAudioDevice");
    sel.innerHTML = "";
    const devices = snap.audio_devices || [];
    if (!devices.length) {
      sel.innerHTML = `<option value="">No ALSA/PortAudio input detected</option>`;
      $("liveAudioNote").textContent = snap.audio_live_error || "Plug in a USB audio dongle / mic on the Radxa Zero 3W and install sounddevice.";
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
  }

  function renderNetworkInfo(snap) {
    if (snap.hotspot) {
      $("infoSsid").textContent = snap.hotspot.ssid || "PRISM-VJ";
      $("infoGateway").textContent = snap.hotspot.gateway_ip || "192.168.4.1";
    }
    if (snap.osc) {
      $("oscBadge").textContent = snap.osc.running ? `UDP ${snap.osc.port} ON` : `UDP ${snap.osc.port}`;
      $("oscBadge").classList.toggle("online", !!snap.osc.running);
      $("infoOsc").textContent = `udp://0.0.0.0:${snap.osc.port}`;
      $("infoLastOsc").textContent = snap.osc.last_message || "—";
    }
  }

  // --- Spatial Stage Canvas Renderer (60 FPS glowing multi-fixture light chamber) ---
  function computeFixturePoints(fx, count, cx, cy, scale) {
    const pts = [];
    const halfLen = (fx.length || 0.85) * 0.5;
    const rad = ((fx.angle || 0) * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);

    for (let i = 0; i < count; i++) {
      const u = count > 1 ? i / (count - 1) : 0.5;
      let sx, sy;
      if (fx.shape === "ring") {
        const ang = u * Math.PI * 2 + rad;
        sx = fx.x + halfLen * Math.cos(ang);
        sy = fx.y + halfLen * Math.sin(ang);
      } else if (fx.shape === "arc") {
        const span = Math.PI * 0.72;
        const ang = (u - 0.5) * span + Math.PI * 0.5 + rad;
        const r = halfLen * 1.15;
        sx = fx.x + r * Math.cos(ang);
        sy = fx.y - r * 0.45 + r * 0.55 * Math.sin(ang);
      } else {
        const local = (u - 0.5) * 2 * halfLen;
        sx = fx.x + local * cosA;
        sy = fx.y + local * sinA;
      }
      pts.push([cx + sx * scale, cy - sy * scale]);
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

      // Subtle dark architectural chamber gradient
      const cx = w * 0.5;
      const cy = h * 0.50;
      const scale = Math.min(w * 0.40, h * 0.56);

      // Compute average dominant rig color so the entire chamber subtly breathes with the LEDs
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

      // Ambient beat pulse & chromatic chamber wash
      const beatPulse = app.audio.beat_pulse || 0;
      const rms = app.audio.rms || 0;
      const bgGlow = ctx.createRadialGradient(cx, cy, scale * 0.04, cx, cy, scale * (1.2 + 0.35 * rms));
      bgGlow.addColorStop(0, `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.09 + 0.12 * beatPulse).toFixed(3)})`);
      bgGlow.addColorStop(0.55, `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.03 + 0.05 * rms).toFixed(3)})`);
      bgGlow.addColorStop(1, "rgba(6, 7, 9, 0)");
      ctx.fillStyle = bgGlow;
      ctx.fillRect(0, 0, w, h);

      // Faint hairline beat pulse ring
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, scale * (0.34 + 0.14 * beatPulse), 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${avgR}, ${avgG}, ${avgB}, ${(0.08 + 0.18 * beatPulse).toFixed(3)})`;
      ctx.lineWidth = Math.max(1, dpr);
      ctx.stroke();
      ctx.restore();

      // Render every enabled WLED fixture with realistic two-stage volumetric light spill
      for (const fx of app.fixtures) {
        if (!fx.enabled) continue;
        const rgb = app.pixels[fx.id];
        const sampleCount = rgb ? Math.floor(rgb.length / 3) : 32;
        if (sampleCount <= 0) continue;
        const pts = computeFixturePoints(fx, sampleCount, cx, cy, scale);

        // Fixture dark housing rail underneath LEDs
        ctx.save();
        ctx.beginPath();
        for (let i = 0; i < pts.length; i++) {
          if (i === 0) ctx.moveTo(pts[i][0], pts[i][1]);
          else ctx.lineTo(pts[i][0], pts[i][1]);
        }
        if (fx.shape === "ring") ctx.closePath();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
        ctx.lineWidth = Math.max(4, 5.2 * dpr);
        ctx.lineCap = "round";
        ctx.stroke();
        ctx.restore();

        // Additive luminous LED bloom pass
        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        const wideBloom = Math.max(22, 30 * dpr);
        const tightBloom = Math.max(10, 14 * dpr);
        const coreRadius = Math.max(2.3, 2.8 * dpr);

        for (let i = 0; i < sampleCount; i++) {
          const r = rgb ? rgb[i * 3] : 24;
          const g = rgb ? rgb[i * 3 + 1] : 20;
          const b = rgb ? rgb[i * 3 + 2] : 16;
          const lum = (r + g + b) / 765;
          if (lum < 0.02) continue;

          const [px, py] = pts[i];
          // Wide atmospheric light spill every 4th diode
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

          // Tight luminous diode halo every 2nd diode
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

          // Crisp hot LED diode core
          ctx.fillStyle = `rgb(${Math.min(255, r + 38)},${Math.min(255, g + 38)},${Math.min(255, b + 38)})`;
          ctx.beginPath();
          ctx.arc(px, py, coreRadius, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Delicate 32-band spectrum horizon ribbon positioned cleanly above bottom HUD text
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

  // --- XY Expression Pad Rendering & Touch Handling ---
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

    // Subtle hairline center cross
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

    // Fading motion ribbon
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

    // Active crosshair lines
    ctx.strokeStyle = "rgba(245, 158, 11, 0.22)";
    ctx.lineWidth = dpr;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, th);
    ctx.moveTo(0, py);
    ctx.lineTo(tw, py);
    ctx.stroke();

    // Phosphor reticle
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
      $("phoneMicNote").textContent = "Browser microphone requires HTTPS or localhost. On Radxa AP HTTP, use USB Mic/Line-in or Club Synth.";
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
    // Bottom Navigation
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.nav;
        document.querySelectorAll("[data-nav]").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.dataset.tab === target));
      });
    });

    // Engine Mode Toggle
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.mode;
        sendControl({ engine_mode: mode });
        showToast(`Engine Mode → ${mode.toUpperCase()}`);
      });
    });

    // Header Actions
    $("btnAutoVj").addEventListener("click", () => {
      const next = !app.state.auto_vj;
      sendControl({ auto_vj: next });
      showToast(next ? "Auto-VJ Director ARMED" : "Auto-VJ Manual Control");
    });

    const toggleCinema = () => {
      const chamber = $("stageChamber");
      const expanded = chamber.classList.toggle("cinema");
      $("btnCinema").setAttribute("aria-pressed", String(expanded));
    };
    $("btnCinema").addEventListener("click", toggleCinema);
    $("stageChamber").addEventListener("click", () => {
      wsSend({ type: "drop", advance_program: false });
    });

    // Tactile Sliders
    $("sliderBrightness").addEventListener("input", (e) => sendControl({ brightness: Number(e.target.value) / 100 }));
    $("sliderSpeed").addEventListener("input", (e) => sendControl({ speed: Number(e.target.value) / 100 }));
    $("sliderReactivity").addEventListener("input", (e) => sendControl({ reactivity: Number(e.target.value) / 100 }));
    $("sliderTrail").addEventListener("input", (e) => sendControl({ trail: Number(e.target.value) / 100 }));
    $("sliderGamma").addEventListener("input", (e) => sendControl({ gamma: Number(e.target.value) / 10 }));
    $("sliderAggression").addEventListener("input", (e) => sendControl({ auto_aggression: Number(e.target.value) / 100 }));
    $("btnSymmetry").addEventListener("click", () => sendControl({ symmetry: !app.state.symmetry }));

    // Momentary Pads (Blinder & Strobe hold)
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

    // Latch & Trigger Pads
    $("padDrop").addEventListener("click", () => {
      if (!wsSend({ type: "drop", advance_program: true })) {
        api("/api/fx/drop", { method: "POST", body: JSON.stringify({ advance_program: true }) }).catch(() => {});
      }
      showToast("DROP HIT");
    });

    $("padFreeze").addEventListener("click", () => {
      const next = !app.state.freeze;
      sendControl({ freeze: next });
      showToast(next ? "Frame FROZEN" : "Live Motion Resumed");
    });

    $("padBlackout").addEventListener("click", () => {
      const next = !app.state.blackout;
      sendControl({ blackout: next });
      showToast(next ? "BLACKOUT ACTIVE" : "Output Live");
    });

    $("padTap").addEventListener("click", () => {
      if (!wsSend({ type: "tap_bpm" })) {
        api("/api/bpm/tap", { method: "POST" }).catch(() => {});
      }
    });

    // LedFx Integration Buttons
    $("btnLedfxConnect").addEventListener("click", async () => {
      const url = $("inputLedfxUrl").value.trim();
      if (!url) return;
      const snap = await api("/api/ledfx/config", { method: "PUT", body: JSON.stringify({ enabled: true, base_url: url }) });
      renderLedFxUI(snap);
      showToast(snap.connected ? `LedFx Connected (${snap.version})` : "LedFx unreachable at that URL");
    });

    $("btnLedfxRefresh").addEventListener("click", async () => {
      const snap = await api("/api/ledfx");
      renderLedFxUI(snap);
      showToast(snap.connected ? "LedFx refreshed" : "LedFx offline");
    });

    $("btnLedfxDiscover").addEventListener("click", async () => {
      const res = await api("/api/ledfx/discover", { method: "POST" });
      renderLedFxUI(res.ledfx);
      showToast(res.status === "ok" ? "LedFx WLED scan triggered" : "LedFx offline");
    });

    $("btnLedfxSync").addEventListener("click", async () => {
      const res = await api("/api/ledfx/sync", { method: "POST" });
      renderLedFxUI(res.ledfx);
      showToast(res.connected ? `Synced ${(res.added || []).length} node(s) to LedFx` : "LedFx offline");
    });

    $("btnLedfxPack").addEventListener("click", async () => {
      const res = await api("/api/ledfx/scene-pack", { method: "POST" });
      renderLedFxUI(res.ledfx);
      const count = (res.deployed || []).length;
      showToast(count ? `Pushed ${count} PRISM VJ scenes to LedFx` : res.reason || "LedFx offline");
    });

    $("btnLedfxFlashWarm").addEventListener("click", async () => {
      const res = await api("/api/ledfx/oneshot", { method: "POST", body: JSON.stringify({ color: "#ffd89b", ramp: 10, hold: 180, fade: 650 }) });
      showToast(res.status === "ok" ? "LedFx Tungsten Flash" : "LedFx offline");
    });

    $("btnLedfxFlashCyan").addEventListener("click", async () => {
      const res = await api("/api/ledfx/oneshot", { method: "POST", body: JSON.stringify({ color: "#38bdf8", ramp: 5, hold: 140, fade: 500 }) });
      showToast(res.status === "ok" ? "LedFx Cyan Flash" : "LedFx offline");
    });

    // WLED Discovery, Probe & Manual Add
    $("btnDiscoverWled").addEventListener("click", async () => {
      showToast("Scanning LAN for WLED (_wled._tcp)...");
      try {
        const res = await api("/api/fixtures/discover", { method: "POST", body: JSON.stringify({ timeout: 2.2, auto_add: true }) });
        const found = (res.discovered || []).length;
        showToast(found ? `Found ${found} WLED node(s), added ${(res.added || []).length}` : "No WLED mDNS nodes found on subnet");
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
            shape: "bar",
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
      const posMap = {
        center: [0, -0.44],
        left: [-0.78, 0.02],
        right: [0.78, 0.02],
        halo: [0, 0.08],
        overhead: [0, 0.56],
        accent: [0, 0.3],
      };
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
      showToast(`Saved fixture ${name}`);
      await refreshState();
    });

    // Audio Controls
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
  }

  // --- Boot ---
  window.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    setupXYPad();
    refreshState();
    connectWS();
    requestAnimationFrame(renderStageLoop);
  });
})();
