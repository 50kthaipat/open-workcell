const HISTORY_LIMIT = 150;
const HOLD_RESET_MS = 1200;

const history = {
  current: [],
  vib: [],
  temp: [],
};

let lastMessageMs = 0;
let currentState = "INIT";
let jogTimer = null;

function byId(id) {
  return document.getElementById(id);
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.ok;
}

function sendCommand(command, beltSpeedMps = null) {
  const payload = { command };
  if (beltSpeedMps !== null) {
    payload.belt_speed_sp_mps = beltSpeedMps;
  }
  return postJson("/api/v1/command", payload);
}

function setLed(id, active, faultStyle = false) {
  const el = byId(id);
  if (!el) return;
  el.classList.remove("on", "fault");
  if (active) {
    el.classList.add(faultStyle ? "fault" : "on");
  }
}

function stateVisualClass(state) {
  if (state === "AUTO_RUN") return { cls: "state-run", glyph: "●" };
  if (state === "E_STOP" || state === "FAULT") return { cls: "state-crit", glyph: "■" };
  if (state === "MANUAL_JOG" || state === "PAUSE" || state === "HOMING") {
    return { cls: "state-warn", glyph: "▲" };
  }
  return { cls: "state-idle", glyph: "●" };
}

function renderTopStrip(snap) {
  currentState = snap.state;
  const pill = byId("state-pill");
  const { cls, glyph } = stateVisualClass(snap.state);
  pill.className = `state-pill ${cls}`;
  byId("state-glyph").textContent = glyph;
  byId("state-label").textContent = snap.state;

  const banner = byId("alarm-banner");
  const alarmText = byId("alarm-text");
  const btnAck = byId("btn-ack");

  if (snap.alarms.length > 0) {
    const top = snap.alarms[0];
    const extra = snap.alarms.length > 1 ? ` (+${snap.alarms.length - 1})` : "";
    const prefix = top.priority === "P1" ? "■ P1:" : "▲ P2:";
    banner.className = top.priority === "P1" ? "alarm-banner alarm-p1" : "alarm-banner alarm-p2";
    alarmText.textContent = `${prefix} ${top.code} — ${top.message}${extra}`;
    btnAck.classList.toggle("hidden", Boolean(top.acked));
  } else {
    banner.className = "alarm-banner alarm-clear";
    alarmText.textContent = "SYSTEM NOMINAL — NO ACTIVE ALARMS";
    btnAck.classList.add("hidden");
  }

  const manualAllowed = snap.state === "MANUAL_JOG";
  byId("btn-jog-belt").disabled = !manualAllowed;
  byId("btn-jog-pusher").disabled = !manualAllowed;
}

function renderSensorsAndAoi(snap) {
  const conv = snap.conveyor;
  const pe = conv.photoeyes;
  byId("sim-clock").textContent = `T=${snap.sim_time_s.toFixed(2)}s`;
  byId("val-belt-speed").textContent = conv.belt_speed_mmps.toFixed(1);

  setLed("led-pe-infeed", pe.infeed);
  setLed("led-pe-aoi", pe.aoi);
  setLed("led-pe-reject", pe.reject);
  setLed("led-pe-pick", pe.pick);
  setLed("led-guard", snap.safety.guard_closed && snap.safety.light_curtain_clear);
  setLed("led-sto", snap.safety.torque_enabled);

  const aoi = snap.aoi;
  const badge = byId("aoi-verdict-badge");
  badge.textContent = aoi.found ? aoi.verdict : "STANDBY";
  badge.className = "verdict-badge";
  if (aoi.found && aoi.verdict === "PASS") {
    badge.classList.add("verdict-pass");
  } else if (aoi.found) {
    badge.classList.add("verdict-reject");
  }

  if (aoi.world_xy_mm) {
    byId("aoi-coords").textContent = `XY: ${aoi.world_xy_mm[0]}, ${aoi.world_xy_mm[1]} mm`;
  } else {
    byId("aoi-coords").textContent = "XY: --";
  }
  byId("aoi-yaw").textContent = aoi.found ? `YAW: ${aoi.yaw_deg.toFixed(1)}°` : "YAW: --";
}

function renderOeeAndOt(snap) {
  const oee = snap.oee;
  byId("val-oee").textContent = `${(oee.oee * 100).toFixed(1)}%`;
  byId("val-avail").textContent = `${(oee.availability * 100).toFixed(0)}%`;
  byId("val-perf").textContent = `${(oee.performance * 100).toFixed(0)}%`;
  byId("val-qual").textContent = `${(oee.quality * 100).toFixed(0)}%`;
  byId("bar-avail").style.width = `${Math.round(oee.availability * 100)}%`;
  byId("bar-perf").style.width = `${Math.round(oee.performance * 100)}%`;
  byId("bar-qual").style.width = `${Math.round(oee.quality * 100)}%`;

  byId("val-good").textContent = String(oee.good_parts);
  byId("val-rej").textContent = String(oee.rejected_parts);
  byId("val-scrap-thb").textContent = oee.scrap_cost_thb.toFixed(2);
  byId("val-down-thb").textContent = oee.downtime_cost_thb.toFixed(2);

  const ot = snap.ot;
  byId("studio-link").href = ot.studio_url;
  byId("hb-plc").textContent = snap.state;
  byId("hb-modbus-ep").textContent = ot.modbus_port ? `:${ot.modbus_port}` : "DISABLED";
  byId("hb-modbus").textContent = ot.modbus_port ? "ONLINE" : "OFFLINE";
  byId("hb-opcua-ep").textContent = ot.opcua_endpoint ? ":4840" : "DISABLED";
  byId("hb-opcua").textContent = ot.opcua_endpoint ? "ONLINE" : "OFFLINE";
  byId("hb-mqtt-buf").textContent = `${ot.mqtt_buffered_rows} buffered`;
  byId("hb-mqtt").textContent = ot.mqtt_connected ? "ONLINE" : "WAL BUFFER";

  const conv = snap.conveyor;
  byId("tag-speed").textContent = `${conv.belt_speed_mmps.toFixed(1)} mm/s`;
  byId("tag-torque").textContent = `${conv.motor_torque_nm.toFixed(3)} Nm`;
  byId("tag-current").textContent = `${conv.motor_current_a.toFixed(3)} A`;
  byId("tag-temp").textContent = `${conv.motor_temp_c.toFixed(1)} °C`;
  byId("tag-vib").textContent = `${conv.motor_vibration_mms.toFixed(2)} mm/s`;
  byId("tag-pusher").textContent = `${conv.pusher_pos_mm.toFixed(1)} mm`;
  byId("tag-wal").textContent = `${ot.mqtt_buffered_rows} rows`;
}

function drawTrace(canvasId, series, minY, maxY, thresholdY, strokeColor) {
  const canvas = byId(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const mapY = (v) => {
    const ratio = (v - minY) / Math.max(1e-6, maxY - minY);
    const clamped = Math.max(0, Math.min(1, ratio));
    return h - 6 - clamped * (h - 12);
  };

  if (thresholdY !== null) {
    const ty = mapY(thresholdY);
    ctx.strokeStyle = "rgba(220, 38, 38, 0.55)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, ty);
    ctx.lineTo(w, ty);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (series.length < 2) return;
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  series.forEach((val, idx) => {
    const x = (idx / (HISTORY_LIMIT - 1)) * w;
    const y = mapY(val);
    if (idx === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
}

function renderPdm(snap) {
  const conv = snap.conveyor;
  history.current.push(conv.motor_current_a);
  history.vib.push(conv.motor_vibration_mms);
  history.temp.push(conv.motor_temp_c);
  if (history.current.length > HISTORY_LIMIT) history.current.shift();
  if (history.vib.length > HISTORY_LIMIT) history.vib.shift();
  if (history.temp.length > HISTORY_LIMIT) history.temp.shift();

  byId("ch-current").textContent = `${conv.motor_current_a.toFixed(2)} A`;
  byId("ch-vib").textContent = `${conv.motor_vibration_mms.toFixed(2)} mm/s`;
  byId("ch-temp").textContent = `${conv.motor_temp_c.toFixed(1)} °C`;

  const pdm = snap.pdm;
  const badge = byId("pdm-badge");
  badge.classList.remove("pdm-warn");
  if (!pdm.ready) {
    badge.textContent = "BASELINE WARMUP";
  } else if (pdm.predictive_warning) {
    badge.textContent = `▲ ANOMALY (${pdm.score.toFixed(3)})`;
    badge.classList.add("pdm-warn");
  } else {
    badge.textContent = `NOMINAL (${pdm.score.toFixed(3)})`;
  }

  drawTrace("canvas-current", history.current, 0, 14, 6.0, "#60a5fa");
  drawTrace("canvas-vib", history.vib, 0, 12, 7.1, "#38bdf8");
  drawTrace("canvas-temp", history.temp, 20, 95, 85.0, "#f59e0b");
}

function applySnapshot(snap) {
  lastMessageMs = performance.now();
  renderTopStrip(snap);
  renderSensorsAndAoi(snap);
  renderOeeAndOt(snap);
  renderPdm(snap);
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
    });
  });
}

function setupHoldReset() {
  const btn = byId("btn-reset-hold");
  const fill = byId("reset-progress");
  let startTs = 0;
  let rafId = 0;

  const cancelHold = () => {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    startTs = 0;
    fill.style.width = "0%";
  };

  const step = (now) => {
    if (!startTs) return;
    const pct = Math.min(100, ((now - startTs) / HOLD_RESET_MS) * 100);
    fill.style.width = `${pct}%`;
    if (pct >= 100) {
      cancelHold();
      sendCommand("RESET");
      return;
    }
    rafId = requestAnimationFrame(step);
  };

  btn.addEventListener("pointerdown", () => {
    startTs = performance.now();
    rafId = requestAnimationFrame(step);
  });
  btn.addEventListener("pointerup", cancelHold);
  btn.addEventListener("pointerleave", cancelHold);
  btn.addEventListener("pointercancel", cancelHold);
}

function setupDeadmanJog(buttonId, payloadFactory) {
  const btn = byId(buttonId);
  const stopJog = () => {
    if (jogTimer !== null) {
      clearInterval(jogTimer);
      jogTimer = null;
    }
    btn.classList.remove("holding");
    if (currentState === "MANUAL_JOG") {
      postJson("/api/v1/jog/heartbeat", { active: false });
    }
  };

  btn.addEventListener("pointerdown", () => {
    if (btn.disabled || currentState !== "MANUAL_JOG") return;
    btn.classList.add("holding");
    const sendPulse = () => postJson("/api/v1/jog/heartbeat", payloadFactory());
    sendPulse();
    jogTimer = setInterval(sendPulse, 80);
  });
  btn.addEventListener("pointerup", stopJog);
  btn.addEventListener("pointerleave", stopJog);
  btn.addEventListener("pointercancel", stopJog);
  window.addEventListener("blur", stopJog);
}

function setupControls() {
  byId("btn-start").addEventListener("click", () => sendCommand("START"));
  byId("btn-pause").addEventListener("click", () => sendCommand("PAUSE"));
  byId("btn-stop").addEventListener("click", () => sendCommand("STOP"));
  byId("btn-manual").addEventListener("click", () => sendCommand("ENTER_MANUAL_JOG"));
  byId("btn-home").addEventListener("click", () => sendCommand("HOME"));
  byId("btn-estop").addEventListener("click", () => sendCommand("E_STOP"));
  byId("btn-ack").addEventListener("click", () => postJson("/api/v1/alarms/ack", {}));

  window.addEventListener("keydown", (ev) => {
    if (ev.shiftKey && ev.key === "Escape") {
      ev.preventDefault();
      sendCommand("E_STOP");
    }
  });

  const slider = byId("slider-speed");
  slider.addEventListener("input", () => {
    byId("val-sp-mmps").textContent = slider.value;
  });
  byId("btn-apply-speed").addEventListener("click", () => {
    const mps = Number(slider.value) / 1000.0;
    postJson("/api/v1/setpoint", { belt_speed_sp_mps: mps });
  });

  document.querySelectorAll(".btn-fault").forEach((btn) => {
    btn.addEventListener("click", () => {
      postJson("/api/v1/fault/inject", { action: btn.dataset.fault });
    });
  });

  setupHoldReset();
  setupDeadmanJog("btn-jog-belt", () => ({ active: true, belt_speed_mps: 0.2 }));
  setupDeadmanJog("btn-jog-pusher", () => ({ active: true, pusher_extend: true }));
}

function startHeartbeatMonitor() {
  const badge = byId("heartbeat-badge");
  setInterval(() => {
    if (!lastMessageMs) return;
    const ageMs = performance.now() - lastMessageMs;
    badge.classList.remove("heartbeat-stale", "heartbeat-loss");
    if (ageMs > 10000) {
      badge.textContent = "P1 COMM LOSS";
      badge.classList.add("heartbeat-loss");
    } else if (ageMs > 2000) {
      badge.textContent = `STALE (+${(ageMs / 1000).toFixed(1)}s)`;
      badge.classList.add("heartbeat-stale");
    } else {
      badge.textContent = `LIVE · ${Math.round(ageMs)}ms`;
    }
  }, 400);
}

function startCameraPolling() {
  const overview = byId("img-overview");
  const aoi = byId("img-aoi");
  setInterval(() => {
    const ts = Date.now();
    overview.src = `/api/v1/camera/overview.png?t=${ts}`;
    aoi.src = `/api/v1/camera/aoi.png?t=${ts}`;
  }, 350);
}

function connectTelemetryWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${window.location.host}/ws/telemetry`);
  ws.addEventListener("message", (ev) => {
    try {
      applySnapshot(JSON.parse(ev.data));
    } catch {
      // Ignore malformed frame.
    }
  });
  ws.addEventListener("close", () => {
    setTimeout(connectTelemetryWebSocket, 1000);
  });
}

setupTabs();
setupControls();
startHeartbeatMonitor();
startCameraPolling();
connectTelemetryWebSocket();
