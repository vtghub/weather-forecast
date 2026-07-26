"""The dashboard page: one self-contained HTML file, no external requests.

Kept as a Python string (not a packaged static file) to avoid packaging/
MANIFEST complexity for a single page. Everything — CSS, JS, the SVG chart
renderer — is inline, preserving the framework's offline-first guarantee.
"""

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>weather-forecast dashboard</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #0f1420; --panel: #171e2e; --border: #2a3348; --text: #e6e9f0;
    --muted: #93a0bd; --accent: #5fb0ff; --good: #43c98f; --bad: #ff6b6b;
  }
  @media (prefers-color-scheme: light) {
    :root { --bg: #f5f7fb; --panel: #ffffff; --border: #dde3ef; --text: #1a2233;
            --muted: #5b6579; --accent: #1a73e8; --good: #1e8e5a; --bad: #d33; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.45 -apple-system, "Segoe UI", Roboto, sans-serif; }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 18px; }
  header p { margin: 4px 0 0; color: var(--muted); font-size: 13px; }
  main { display: grid; grid-template-columns: 340px 1fr; gap: 16px; padding: 16px 24px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
           padding: 14px 16px; margin-bottom: 16px; }
  .panel h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase;
              letter-spacing: .04em; color: var(--muted); }
  label { display: block; margin: 10px 0 4px; font-size: 12px; color: var(--muted); }
  input, select { width: 100%; padding: 6px 8px; background: transparent; color: var(--text);
                  border: 1px solid var(--border); border-radius: 6px; font-size: 13px; }
  .row { display: flex; gap: 8px; }
  .row > * { flex: 1; }
  .check-list { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 6px; }
  .check-list label { display: flex; align-items: center; gap: 6px; margin: 0; color: var(--text); }
  .check-list input { width: auto; }
  button { cursor: pointer; border: none; border-radius: 7px; padding: 9px 14px;
           font-size: 13px; font-weight: 600; }
  .primary { background: var(--accent); color: #06121f; width: 100%; margin-top: 12px; }
  .ghost { background: transparent; border: 1px solid var(--border); color: var(--text); }
  .presets { display: flex; gap: 8px; margin-bottom: 10px; }
  .presets button { flex: 1; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 14px; }
  th, td { padding: 5px 8px; text-align: right; border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child { text-align: left; color: var(--muted); }
  .status { font-size: 13px; color: var(--muted); min-height: 18px; margin-bottom: 8px; }
  .status.error { color: var(--bad); }
  svg { width: 100%; height: 320px; background: transparent; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-top: 8px; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .hint { color: var(--muted); font-size: 11.5px; margin-top: 4px; }
</style>
</head>
<body>
<header>
  <h1>weather-forecast</h1>
  <p>Interactive dashboard — configure a run, compare models, inspect a forecast. Everything below calls the same library code as the CLI.</p>
</header>
<main>
  <div>
    <div class="panel">
      <h2>Presets</h2>
      <div class="presets">
        <button class="ghost" id="preset-station" type="button">Station quick look</button>
        <button class="ghost" id="preset-grid" type="button">Grid quick look</button>
      </div>

      <h2>Data source</h2>
      <label>Source</label>
      <select id="source-name"></select>
      <div class="row">
        <div>
          <label>Mode (synthetic)</label>
          <select id="mode"><option value="station">station</option><option value="grid">grid</option></select>
        </div>
        <div>
          <label>Seed</label>
          <input id="seed" type="number" value="42">
        </div>
      </div>
      <div id="stations-block">
        <label id="stations-label">Stations</label>
        <input id="n-stations" type="number" value="5">
      </div>
      <div id="om-fields" style="display:none;">
        <div class="row">
          <div><label>Zip / postal code</label><input id="om-zip" placeholder="90210"></div>
          <div><label>Country (2-letter)</label><input id="om-country" placeholder="US" maxlength="2"></div>
        </div>
        <label>Endpoint</label>
        <select id="om-endpoint">
          <option value="archive">archive (historical, for backtesting)</option>
          <option value="forecast">forecast (recent + upcoming)</option>
        </select>
        <div class="hint">Needs network access to open-meteo.com (this run's sandbox may block it).
          For a quick live forecast without training any models, use
          <code>weather-forecast lookup --zip &lt;zip&gt; --country &lt;cc&gt;</code> on the CLI instead.</div>
      </div>
      <div class="row">
        <div><label>Start</label><input id="start" type="date" value="2023-01-01"></div>
        <div><label>End</label><input id="end" type="date" value="2023-06-30"></div>
      </div>

      <h2>Task</h2>
      <label>Target variable</label>
      <input id="target" value="t2m">
      <label>Lead times (hours, comma-separated)</label>
      <input id="lead-hours" value="1,3,6,12,24">

      <h2>Models</h2>
      <div class="check-list" id="model-list"></div>

      <h2>Metrics</h2>
      <div class="check-list" id="metric-list"></div>

      <button class="primary" id="run" type="button">Run forecast</button>
      <div class="hint">Non-deep models run in a second or two; MLP/LSTM/PINN can take tens of seconds.</div>
    </div>
  </div>

  <div>
    <div class="panel">
      <h2>Status</h2>
      <div class="status" id="status">Configure a run and click "Run forecast".</div>
      <div id="chart-controls" class="row" style="display:none; margin-bottom:10px;">
        <div><label>Station</label><select id="chart-station"></select></div>
        <div><label>Forecast issued at</label><select id="chart-init"></select></div>
      </div>
      <svg id="chart" viewBox="0 0 760 320" preserveAspectRatio="none"></svg>
      <div class="legend" id="legend"></div>
    </div>
    <div class="panel">
      <h2>Skill vs climatology (RMSE, positive = better)</h2>
      <div id="skill-table"><p class="hint">Run a forecast including the "climatology" model to see this.</p></div>
    </div>
    <div class="panel">
      <h2>Metrics</h2>
      <div id="metric-tables"></div>
    </div>
  </div>
</main>

<script>
const COLORS = ["#5fb0ff", "#43c98f", "#f2b84b", "#e26fd8", "#ff8a5c", "#8f9bff", "#5fd0d0"];
let lastResult = null;

async function api(path, opts) {
  const res = await fetch(path, opts);
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || ("HTTP " + res.status));
  return body;
}

function el(tag, attrs, children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  for (const c of children || []) e.appendChild(c);
  return e;
}

function checklist(container, names, checkedNames) {
  container.innerHTML = "";
  for (const name of names) {
    const cb = el("input", {type: "checkbox", value: name});
    if (checkedNames.includes(name)) cb.checked = true;
    const label = el("label", {}, [cb, document.createTextNode(name)]);
    container.appendChild(label);
  }
}

function checked(container) {
  return [...container.querySelectorAll("input:checked")].map(i => i.value);
}

function updateSourceFields() {
  const source = document.getElementById("source-name").value;
  const label = document.getElementById("stations-label");
  const modeRow = document.getElementById("mode").parentElement.parentElement;
  const stationsBlock = document.getElementById("stations-block");
  const omFields = document.getElementById("om-fields");

  modeRow.style.display = source === "synthetic" ? "" : "none";
  stationsBlock.style.display = source === "open_meteo" ? "none" : "";
  omFields.style.display = source === "open_meteo" ? "" : "none";

  if (source === "file") {
    label.textContent = "Path to .csv/.nc";
    document.getElementById("n-stations").value = "";
    document.getElementById("n-stations").type = "text";
  } else if (source === "synthetic") {
    label.textContent = "Stations (synthetic station mode)";
    document.getElementById("n-stations").type = "number";
    if (!document.getElementById("n-stations").value) document.getElementById("n-stations").value = 5;
  }
}

async function loadPlugins() {
  const plugins = await api("/api/plugins");
  const sourceSel = document.getElementById("source-name");
  sourceSel.innerHTML = "";
  for (const name of plugins.data_sources) {
    sourceSel.appendChild(el("option", {value: name, text: name}));
  }
  sourceSel.addEventListener("change", updateSourceFields);
  checklist(document.getElementById("model-list"), plugins.models,
            ["persistence", "climatology", "ridge_ar"]);
  checklist(document.getElementById("metric-list"), plugins.metrics,
            ["rmse", "mae", "bias", "acc", "crps"]);
}

function applyPreset(mode) {
  document.getElementById("source-name").value = "synthetic";
  document.getElementById("mode").value = mode;
  document.getElementById("seed").value = 42;
  document.getElementById("target").value = "t2m";
  document.getElementById("lead-hours").value = "1,3,6,12,24";
  document.getElementById("start").value = mode === "station" ? "2022-07-01" : "2023-03-01";
  document.getElementById("end").value = mode === "station" ? "2023-06-30" : "2023-04-30";
  const models = mode === "station"
    ? ["persistence", "climatology", "ridge_ar", "mlp", "gbm"]
    : ["persistence", "climatology", "hybrid_physics", "grid_pinn"];
  for (const cb of document.querySelectorAll("#model-list input")) {
    cb.checked = models.includes(cb.value);
  }
  updateSourceFields();
}

function buildPayload() {
  const source = document.getElementById("source-name").value;
  let params;
  if (source === "synthetic") {
    params = {
      mode: document.getElementById("mode").value,
      n_stations: Number(document.getElementById("n-stations").value) || 5,
      seed: Number(document.getElementById("seed").value) || 0,
    };
  } else if (source === "file") {
    params = {path: document.getElementById("n-stations").value};
  } else if (source === "open_meteo") {
    params = {
      zip_code: document.getElementById("om-zip").value,
      country: document.getElementById("om-country").value,
      endpoint: document.getElementById("om-endpoint").value,
    };
  } else {
    params = {};
  }
  const leadHours = document.getElementById("lead-hours").value
    .split(",").map(s => Number(s.trim())).filter(n => !Number.isNaN(n));
  return {
    source: {name: source, params},
    data: {start: document.getElementById("start").value, end: document.getElementById("end").value},
    task: {target: document.getElementById("target").value, lead_hours: leadHours},
    split: {train: 0.7, val: 0.1, init_every: "6h"},
    models: checked(document.getElementById("model-list")),
    metrics: checked(document.getElementById("metric-list")),
  };
}

function renderTable(container, title, rows, leadHours) {
  const table = el("table", {});
  const head = el("tr", {}, [el("th", {text: title})].concat(
    leadHours.map(h => el("th", {text: "+" + h + "h"}))));
  table.appendChild(head);
  for (const [model, values] of Object.entries(rows)) {
    const tr = el("tr", {}, [el("td", {text: model})].concat(
      values.map(v => el("td", {text: v === null || v === undefined ? "—" : v.toFixed(3)}))));
    table.appendChild(tr);
  }
  container.appendChild(table);
}

function renderTables(result) {
  const metricsDiv = document.getElementById("metric-tables");
  metricsDiv.innerHTML = "";
  for (const [metric, rows] of Object.entries(result.tables)) {
    metricsDiv.appendChild(el("div", {}, [el("p", {text: metric.toUpperCase(), style: "margin:0 0 4px;color:var(--muted);font-size:11.5px;"})]));
    renderTable(metricsDiv, metric, rows, result.lead_hours);
  }
  const skillDiv = document.getElementById("skill-table");
  skillDiv.innerHTML = "";
  if (result.skill) {
    renderTable(skillDiv, "model", result.skill, result.lead_hours);
  } else {
    skillDiv.appendChild(el("p", {class: "hint", text: "Include \"climatology\" among the models to see skill scores."}));
  }
}

function renderChart(chart) {
  const svg = document.getElementById("chart");
  svg.innerHTML = "";
  const W = 760, H = 320, padL = 46, padR = 12, padT = 12, padB = 24;

  const histTimes = chart.history.times.map(t => new Date(t).getTime());
  const initMs = new Date(chart.init_time).getTime();
  const futureTimes = chart.lead_hours.map(h => initMs + h * 3600 * 1000);
  const allTimes = histTimes.concat(futureTimes);
  const t0 = Math.min(...allTimes), t1 = Math.max(...allTimes);

  let allVals = chart.history.values.filter(v => v !== null);
  for (const f of Object.values(chart.forecasts)) {
    allVals = allVals.concat((f.mean || []).filter(v => v !== null));
    if (f.lo) allVals = allVals.concat(f.lo.filter(v => v !== null));
    if (f.hi) allVals = allVals.concat(f.hi.filter(v => v !== null));
  }
  allVals = allVals.concat(chart.observed_future.filter(v => v !== null));
  const vMin = Math.min(...allVals), vMax = Math.max(...allVals);
  const vPad = (vMax - vMin) * 0.1 || 1;
  const y0 = vMin - vPad, y1 = vMax + vPad;

  const x = t => padL + (t - t0) / (t1 - t0 || 1) * (W - padL - padR);
  const y = v => padT + (1 - (v - y0) / (y1 - y0 || 1)) * (H - padT - padB);

  const ns = "http://www.w3.org/2000/svg";
  const mk = (tag, attrs) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };

  // axes
  svg.appendChild(mk("line", {x1: padL, y1: H - padB, x2: W - padR, y2: H - padB, stroke: "var(--border)"}));
  svg.appendChild(mk("line", {x1: padL, y1: padT, x2: padL, y2: H - padB, stroke: "var(--border)"}));
  for (const frac of [0, 0.5, 1]) {
    const v = y0 + frac * (y1 - y0);
    svg.appendChild(mk("text", {x: 4, y: y(v) + 4, fill: "var(--muted)", "font-size": 10}))
      .textContent = v.toFixed(1);
  }
  // "now" marker at the chosen init time
  svg.appendChild(mk("line", {x1: x(initMs), y1: padT, x2: x(initMs), y2: H - padB,
                             stroke: "var(--muted)", "stroke-dasharray": "3,3"}));

  const points = (xs, ys) => xs.map((xv, i) => x(xv) + "," + y(ys[i])).join(" ");

  // history
  const histPts = histTimes.map((t, i) => [t, chart.history.values[i]]).filter(([, v]) => v !== null);
  if (histPts.length) {
    svg.appendChild(mk("polyline", {
      points: points(histPts.map(p => p[0]), histPts.map(p => p[1])),
      fill: "none", stroke: "var(--text)", "stroke-width": 1.6,
    }));
  }
  // observed future (ground truth), as small circles
  chart.observed_future.forEach((v, i) => {
    if (v === null) return;
    svg.appendChild(mk("circle", {cx: x(futureTimes[i]), cy: y(v), r: 2.6, fill: "var(--text)"}));
  });

  const legend = document.getElementById("legend");
  legend.innerHTML = "";
  legend.appendChild(el("span", {}, [el("span", {class: "swatch", style: "background:var(--text)"}),
                                     document.createTextNode("observed")]));

  const lastHist = histPts.length ? histPts[histPts.length - 1] : [initMs, null];
  let colorIdx = 0;
  for (const [label, f] of Object.entries(chart.forecasts)) {
    const color = COLORS[colorIdx++ % COLORS.length];
    const xs = [lastHist[0], ...futureTimes];
    const ys = [lastHist[1], ...f.mean];
    if (f.lo && f.hi) {
      const bandXs = xs.concat([...xs].reverse());
      const bandYs = [lastHist[1], ...f.lo].concat([...[lastHist[1], ...f.hi]].reverse());
      svg.appendChild(mk("polygon", {points: points(bandXs, bandYs), fill: color, opacity: 0.15}));
    }
    svg.appendChild(mk("polyline", {points: points(xs, ys), fill: "none", stroke: color, "stroke-width": 2}));
    legend.appendChild(el("span", {}, [el("span", {class: "swatch", style: "background:" + color}),
                                       document.createTextNode(label + " (" + f.kind + ")")]));
  }
}

function populateChartControls(chart) {
  const controls = document.getElementById("chart-controls");
  const stationSel = document.getElementById("chart-station");
  const initSel = document.getElementById("chart-init");
  stationSel.innerHTML = "";
  if (chart.layout === "station") {
    for (const s of chart.stations) stationSel.appendChild(el("option", {value: s, text: s}));
    stationSel.value = chart.station;
    stationSel.parentElement.style.display = "";
  } else {
    stationSel.parentElement.style.display = "none";
  }
  initSel.innerHTML = "";
  for (const t of chart.available_init_times) {
    initSel.appendChild(el("option", {value: t, text: new Date(t).toLocaleString()}));
  }
  initSel.value = chart.init_time;
  controls.style.display = "flex";
}

async function runForecast(extra) {
  const status = document.getElementById("status");
  status.className = "status";
  status.textContent = "Running…";
  try {
    const payload = Object.assign(buildPayload(), extra || {});
    const result = await api("/api/run", {
      method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(payload),
    });
    lastResult = {payload, result};
    status.textContent = "Done — " + result.models.length + " model(s), target " + result.target + ".";
    renderTables(result);
    renderChart(result.chart);
    populateChartControls(result.chart);
  } catch (err) {
    status.className = "status error";
    status.textContent = "Error: " + err.message;
  }
}

document.getElementById("run").addEventListener("click", () => runForecast());
document.getElementById("preset-station").addEventListener("click", () => applyPreset("station"));
document.getElementById("preset-grid").addEventListener("click", () => applyPreset("grid"));
document.getElementById("chart-station").addEventListener("change", e => runForecast({station: e.target.value}));
document.getElementById("chart-init").addEventListener("change", e => runForecast({init_time: e.target.value}));

loadPlugins().then(() => applyPreset("station"));
</script>
</body>
</html>
"""
