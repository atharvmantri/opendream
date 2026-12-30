"""Live OpenDream L40S Mission Control Dashboard (stdlib http.server, zero deps).

Serves http://127.0.0.1:4899 with:
- Active stage, animated progress bar, %, elapsed time, ETA
- Realtime Modal L40S cost ticker ($1.95/hr live burn rate + cumulative total)
- Live tail of the active task log + stage checklist + latest benchmark table
"""

from __future__ import annotations

import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS_PATH = ROOT / "results" / "live_status.json"
HOST = "127.0.0.1"
PORT = 4899

# Published Modal L40S pricing ($1.95/hr) + CPU container (~$0.14/hr)
GPU_RATE_PER_HR = {
    "2X L40S": 3.90,
    "L40S": 1.95,
    "H100": 3.95,
    "A100": 2.10,
    "L4": 0.80,
    "T4": 0.59,
    "CPU": 0.14,
    "NONE": 0.0,
}

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OpenDream · Live L40S Mission Control</title>
<style>
  :root {
    --bg: #0b0d10;
    --panel: #12161c;
    --border: #202630;
    --text: #e8edf2;
    --muted: #8b95a5;
    --accent: #3b82f6;
    --accent2: #22c55e;
    --warn: #f59e0b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 32px 24px 64px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    line-height: 1.45;
  }
  .wrap { max-width: 980px; margin: 0 auto; }
  .top {
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; margin-bottom: 24px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--accent2);
    box-shadow: 0 0 12px var(--accent2);
    animation: pulse 1.6s infinite;
  }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
  h1 { font-size: 20px; font-weight: 600; margin: 0; letter-spacing: -0.02em; }
  .pill {
    font-family: var(--mono); font-size: 12px; color: var(--muted);
    background: var(--panel); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 999px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 22px 24px; margin-bottom: 16px;
  }
  .stage-head {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 12px; margin-bottom: 8px; flex-wrap: wrap;
  }
  .stage-name { font-size: 18px; font-weight: 600; }
  .pct { font-family: var(--mono); font-size: 28px; font-weight: 700; color: #fff; }
  .stage-sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
  .bar-bg {
    width: 100%; height: 16px; border-radius: 999px;
    background: #1a2029; border: 1px solid var(--border); overflow: hidden;
  }
  .bar-fill {
    height: 100%; width: 0%;
    background: linear-gradient(90deg, #2563eb, #38bdf8, #22c55e);
    background-size: 200% 100%;
    animation: shimmer 2.4s linear infinite;
    transition: width 0.5s ease;
    border-radius: 999px;
  }
  @keyframes shimmer { 0%{background-position:0% 0%} 100%{background-position:200% 0%} }
  .stats {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 18px;
  }
  @media (max-width: 720px) { .stats { grid-template-columns: repeat(2, 1fr); } }
  .stat {
    background: #0e1217; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px; }
  .val { font-family: var(--mono); font-size: 19px; font-weight: 600; }
  .val.money { color: #4ade80; }
  .val.rate { color: #facc15; font-size: 15px; }
  .stages { display: grid; gap: 8px; }
  .st-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 12px; border-radius: 9px; background: #0e1217; border: 1px solid var(--border);
    font-size: 13px;
  }
  .st-left { display: flex; align-items: center; gap: 10px; }
  .badge {
    font-family: var(--mono); font-size: 11px; padding: 2px 8px; border-radius: 999px;
    text-transform: uppercase; letter-spacing: 0.04em;
  }
  .b-done { background: rgba(34,197,94,.14); color: #4ade80; }
  .b-running { background: rgba(59,130,246,.18); color: #60a5fa; }
  .b-pending { background: rgba(139,149,165,.12); color: var(--muted); }
  .b-failed { background: rgba(239,68,68,.18); color: #f87171; }
  pre {
    margin: 0; padding: 14px; border-radius: 10px;
    background: #080a0d; border: 1px solid var(--border);
    color: #b7c3d4; font-family: var(--mono); font-size: 12px;
    max-height: 260px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 780px) { .grid2 { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 6px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 500; font-size: 11px; text-transform: uppercase; }
  td.num { font-family: var(--mono); }
  .footer { text-align: center; color: var(--muted); font-size: 12px; margin-top: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">
      <div class="dot" id="liveDot"></div>
      <h1>OpenDream · Dreamer-1-7B v2</h1>
    </div>
    <div class="pill" id="gpuPill">Modal · work-20749 · L40S</div>
  </div>

  <div class="card">
    <div class="stage-head">
      <div class="stage-name" id="stageName">Loading…</div>
      <div class="pct" id="pctText">0%</div>
    </div>
    <div class="stage-sub" id="stageSub">Waiting for live status</div>
    <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>

    <div class="stats">
      <div class="stat">
        <div class="label">Time Passed</div>
        <div class="val" id="elapsed">00:00</div>
      </div>
      <div class="stat">
        <div class="label">ETA Remaining</div>
        <div class="val" id="eta">—</div>
      </div>
      <div class="stat">
        <div class="label">Live Modal Cost</div>
        <div class="val money" id="cost">$0.0000</div>
      </div>
      <div class="stat">
        <div class="label">Active Burn Rate</div>
        <div class="val rate" id="rate">$0.00/hr</div>
      </div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="label" style="margin-bottom:12px">Pipeline Stages</div>
      <div class="stages" id="stagesList"></div>
    </div>
    <div class="card">
      <div class="label" style="margin-bottom:12px">Benchmarks (Measured So Far)</div>
      <table>
        <thead><tr><th>Run</th><th>Score</th><th>$/task</th></tr></thead>
        <tbody id="benchBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="stage-head" style="margin-bottom:10px">
      <div class="label" style="margin:0">Live Task Log</div>
      <div class="pill" id="logMeta">auto-refresh 1s</div>
    </div>
    <pre id="logBox">Waiting for logs…</pre>
  </div>

  <div class="footer">OpenDream local monitor · Modal L40S rate: $1.95/hr · CPU stage: $0.14/hr</div>
</div>

<script>
const fmt = (s) => {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2,'0')}:${String(sec).padStart(2,'0')}` : `${String(m).padStart(2,'0')}:${String(sec).padStart(2,'0')}`;
};
let last = null;
let fetchTs = 0;

function render() {
  if (!last) return;
  const dt = (Date.now() - fetchTs) / 1000;
  const isRunning = last.status === 'running';
  const elapsed = (last.elapsed_sec || 0) + (isRunning ? dt : 0);
  const cost = (last.cost_usd || 0) + (isRunning ? dt * (last.rate_per_hr || 0) / 3600 : 0);
  const etaSec = last.eta_sec != null ? Math.max(0, last.eta_sec - (isRunning ? dt : 0)) : null;

  document.getElementById('stageName').textContent = last.stage_title || 'Idle';
  document.getElementById('stageSub').textContent = last.stage_subtitle || '';
  document.getElementById('pctText').textContent = `${Math.round(last.percent || 0)}%`;
  document.getElementById('barFill').style.width = `${Math.max(0, Math.min(100, last.percent || 0))}%`;
  document.getElementById('elapsed').textContent = fmt(elapsed);
  document.getElementById('eta').textContent = etaSec != null ? (isRunning ? `~${fmt(etaSec)}` : 'Done') : '—';
  document.getElementById('cost').textContent = `$${cost.toFixed(4)}`;
  document.getElementById('rate').textContent = isRunning ? `$${(last.rate_per_hr || 0).toFixed(2)}/hr (${last.gpu || 'CPU'})` : '$0.00/hr (idle)';
  document.getElementById('gpuPill').textContent = `Modal · ${last.workspace || 'work-20749'} · ${last.gpu || 'CPU'}`;

  const sl = document.getElementById('stagesList');
  sl.innerHTML = (last.stages || []).map(st => {
    const cls = st.state === 'done' ? 'b-done' : st.state === 'running' ? 'b-running' : st.state === 'failed' ? 'b-failed' : 'b-pending';
    return `<div class="st-row"><div class="st-left"><span class="badge ${cls}">${st.state}</span><span>${st.name}</span></div><span style="font-family:var(--mono);color:var(--muted);font-size:12px">${st.detail || ''}</span></div>`;
  }).join('');

  const bb = document.getElementById('benchBody');
  bb.innerHTML = (last.benchmarks || []).map(b =>
    `<tr><td>${b.run}</td><td class="num">${b.score}</td><td class="num">${b.cost}</td></tr>`
  ).join('');

  const lb = document.getElementById('logBox');
  lb.textContent = last.log_tail || '(no log output yet)';
  lb.scrollTop = lb.scrollHeight;
  document.getElementById('logMeta').textContent = `updated ${new Date().toLocaleTimeString()}`;
}

async function poll() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    last = await r.json();
    fetchTs = Date.now();
    render();
  } catch (e) {}
}
setInterval(render, 250);
setInterval(poll, 2000);
poll();
</script>
</body>
</html>
"""


def _tail_file(path_str: str | None, n_lines: int = 40) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.exists():
        return "(log file not created yet)"
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:])
    except Exception as e:
        return f"(log read error: {e})"


def _infer_stage_pct(log_tail: str, fallback_pct: float) -> tuple[float, str]:
    """Parse live progress lines from active Modal L40S logs (ignoring CUDA graph/weight loads)."""
    filtered = "\n".join(
        ln for ln in log_tail.splitlines()
        if not any(noise in ln for noise in ("Capturing CUDA graphs", "Loading weights", "Loading safetensors"))
    )
    m = re.findall(r"(\d+)%\|", filtered)
    if m:
        pct = float(m[-1])
        return pct, f"live {int(pct)}%"
    m_op = re.findall(r"\[opendojo\] session (\d+)/(\d+)", filtered)
    if m_op:
        a, b = map(int, m_op[-1])
        return round(25 + 75 * a / max(1, b), 1), f"session {a}/{b}"
    m_lme = re.findall(r"\[(?:v\d+ )?ret lme\] (\d+)/(\d+)", filtered)
    if m_lme:
        a, b = map(int, m_lme[-1])
        return round(45 + 30 * a / max(1, b), 1), f"retrieve lme {a}/{b}"
    m_loc = re.findall(r"\[(?:v\d+ )?ret locomo\] (\d+)/(\d+)", filtered)
    if m_loc:
        a, b = map(int, m_loc[-1])
        return round(30 + 15 * a / max(1, b), 1), f"retrieve locomo {a}/{b}"
    return fallback_pct, ""


def build_payload() -> dict:
    if not STATUS_PATH.exists():
        return {"status": "idle", "stage_title": "Waiting", "percent": 0, "elapsed_sec": 0, "cost_usd": 0, "rate_per_hr": 0, "stages": [], "benchmarks": [], "log_tail": ""}
    data = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    now = time.time()
    start_ts = data.get("pipeline_start_ts") or now
    stage_start_ts = data.get("stage_start_ts") or start_ts
    gpu = data.get("gpu", "CPU")
    rate = GPU_RATE_PER_HR.get(gpu.upper(), 0.0)
    is_running = data.get("status") == "running"

    elapsed = max(0.0, now - start_ts) if is_running else float(data.get("elapsed_sec", 0))
    stage_elapsed = max(0.0, now - stage_start_ts)
    base_cost = float(data.get("accumulated_cost_usd", 0.0))
    live_cost = base_cost + (stage_elapsed * rate / 3600.0 if is_running else 0.0)

    log_tail = _tail_file(data.get("log_path"), 45)
    stage_pct, note = _infer_stage_pct(log_tail, float(data.get("stage_percent", 0.0)))
    overall_pct = float(data.get("percent", 0.0))
    raw_eta = data.get("eta_sec")
    if note and data.get("stage_weight") and data.get("stage_base_pct") is not None:
        overall_pct = min(98.0, float(data["stage_base_pct"]) + float(data["stage_weight"]) * (stage_pct / 100.0))
    elif is_running and raw_eta is not None and float(raw_eta) > 0:
        frac = min(1.0, stage_elapsed / max(1.0, float(raw_eta)))
        overall_pct = min(98.0, overall_pct + (98.0 - overall_pct) * frac)

    eta_sec = None
    if raw_eta is not None:
        eta_sec = max(0.0, float(raw_eta) - stage_elapsed) if is_running else 0.0

    return {
        "status": data.get("status", "running"),
        "workspace": data.get("workspace", "work-20749"),
        "gpu": gpu,
        "rate_per_hr": rate,
        "stage_title": data.get("stage_title", ""),
        "stage_subtitle": (data.get("stage_subtitle", "") + (f" · {note}" if note else "")).strip(" ·"),
        "percent": round(overall_pct, 1),
        "elapsed_sec": round(elapsed, 1),
        "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
        "cost_usd": round(live_cost, 5),
        "stages": data.get("stages", []),
        "benchmarks": data.get("benchmarks", []),
        "log_tail": log_tail,
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/api/status"):
            body = json.dumps(build_payload()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"OpenDream dashboard live at http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
