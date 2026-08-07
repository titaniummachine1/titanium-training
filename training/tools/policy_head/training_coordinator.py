"""Training coordinator — process manager + live dashboard + stall detector.

Manages the training subprocess lifecycle (start/stop/restart) without taskkill.
Serves a web UI on http://localhost:8080 with live SVG charts (loss, accuracy, speed).
Monitors for stalls, NaN, plateaus, and completion.

Usage:
    python training_coordinator.py --port 8080 -- \\
        --dataset training/runs/order_dataset_v2/iter000.npz \\
        --epochs 50 --batch 1024 --lr 0.1 ...

Web API:
    GET  /              Dashboard (SVG charts, live stats)
    GET  /api/status    JSON status
    POST /api/start     Start training
    POST /api/stop      Stop training (graceful terminate)
    POST /api/restart   Restart training
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT_DIR = Path(__file__).resolve().parent
_TRAIN_SCRIPT = _SCRIPT_DIR / "train_order_policy.py"
_STATUS_DB = _REPO / "training" / "runs" / "policy_flywheel_v2" / "training_status.db"

_TURSO_LOCAL_DIR = _SCRIPT_DIR.parent / "claustro_teacher"
if str(_TURSO_LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TURSO_LOCAL_DIR))
from turso_local import connect as turso_connect

# ── Coordinator state ─────────────────────────────────────────────────────────
_proc: subprocess.Popen | None = None
_train_args: list[str] = []
_alerts: list[dict] = []
_lock = threading.Lock()
_last_heartbeat: float = 0.0
_last_status: dict = {}
STALL_THRESHOLD_S = 300


def add_alert(atype: str, msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    _alerts.append({"type": atype, "msg": msg, "time": ts})
    if len(_alerts) > 100:
        _alerts.pop(0)


def read_status() -> dict:
    global _last_heartbeat, _last_status
    try:
        if _STATUS_DB.exists():
            conn = turso_connect(_STATUS_DB, timeout=10.0)
            cursor = conn.execute("SELECT * FROM training_status WHERE id=1")
            row = cursor.fetchone()
            cols = [d[0] for d in cursor.description] if row else []
            conn.close()
            if row:
                data = {cols[i]: row[i] for i in range(len(cols))}
                data.pop('id', None)
                data['history'] = json.loads(data.pop('history_json', '[]') or '[]')
                data['alerts'] = json.loads(data.pop('alerts_json', '[]') or '[]')
                _last_status = data
                _last_heartbeat = data.get("heartbeat", 0)
                return data
    except Exception:
        pass
    return _last_status if _last_status else {}


def is_running() -> bool:
    global _proc
    if _proc is None:
        return False
    ret = _proc.poll()
    if ret is not None:
        with _lock:
            if ret == 0:
                add_alert("good", "Training process exited normally (code 0)")
            else:
                add_alert("", f"Training process exited with code {ret}")
            _proc = None
        return False
    return True


def start_training():
    global _proc
    if _proc is not None and _proc.poll() is None:
        add_alert("warn", "Start requested but training already running")
        return
    cmd = [sys.executable, str(_TRAIN_SCRIPT)] + _train_args
    add_alert("good", f"Starting training: {' '.join(_train_args[:6])}...")
    try:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        _proc = subprocess.Popen(
            cmd,
            cwd=str(_REPO),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        threading.Thread(target=_drain_output, daemon=True).start()
    except Exception as e:
        add_alert("", f"Failed to start training: {e}")


def stop_training():
    global _proc
    if _proc is None or _proc.poll() is not None:
        add_alert("warn", "Stop requested but training not running")
        return
    add_alert("warn", "Stopping training (SIGTERM)...")
    try:
        _proc.terminate()
        threading.Thread(target=_wait_termination, args=(_proc,), daemon=True).start()
    except Exception as e:
        add_alert("", f"Failed to stop training: {e}")


def _wait_termination(proc):
    try:
        proc.wait(timeout=30)
        add_alert("good", "Training stopped successfully")
    except subprocess.TimeoutExpired:
        add_alert("", "Training didn't stop in 30s, killing")
        proc.kill()
        proc.wait(timeout=10)
    if _proc is proc:
        _proc = None


def restart_training():
    global _proc
    add_alert("warn", "Restart requested")
    if _proc is not None and _proc.poll() is None:
        try:
            _proc.terminate()
            _proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _proc.kill()
            _proc.wait(timeout=5)
        add_alert("warn", "Old training stopped")
    _proc = None
    time.sleep(1)
    start_training()


def _drain_output():
    global _proc
    proc = _proc
    if proc is None or proc.stdout is None:
        return
    log_path = _REPO / "training" / "runs" / "policy_flywheel_v2" / "training.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as logf:
        for line in proc.stdout:
            logf.write(line)
            logf.flush()


def monitor_loop():
    """Background: detect stalls, NaN, plateaus, completion."""
    last_hb = 0
    last_epoch = 0
    plateau_count = 0
    while True:
        time.sleep(15)
        running = is_running()
        data = read_status()
        hb = data.get("heartbeat", 0)
        status = data.get("status", "")

        if status == "done" and last_hb != -1:
            add_alert("good", f"Training complete! val_loss={data.get('val_loss','?')} top1={data.get('val_acc','?')}")
            last_hb = -1
            continue

        if not running and status != "done":
            add_alert("", "Training process died unexpectedly")
            continue

        age = time.time() - hb if hb > 0 else 999
        if age > STALL_THRESHOLD_S and hb > 0 and running:
            add_alert("warn", f"STALL: no heartbeat for {int(age)}s (epoch {data.get('epoch','?')})")

        tl = data.get("train_loss")
        if tl is not None and isinstance(tl, float) and tl != tl:
            add_alert("", f"NaN detected in train_loss at epoch {data.get('epoch','?')}")

        ep = data.get("epoch", 0)
        if ep != last_epoch and ep > 0:
            last_epoch = ep
            vl = data.get("val_loss")
            if vl is not None:
                hist = data.get("history", [])
                if len(hist) >= 3:
                    recent = [h["val_loss"] for h in hist[-3:] if h.get("val_loss") is not None]
                    if len(recent) >= 3 and max(recent) - min(recent) < 0.001:
                        plateau_count += 1
                        if plateau_count >= 2:
                            add_alert("warn", f"Plateau detected: val_loss barely improving over {len(recent)} epochs")
                    else:
                        plateau_count = 0


# ── Dashboard HTML ────────────────────────────────────────────────────────────
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Titanium Training Coordinator</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font-family:'Segoe UI',system-ui,sans-serif;padding:16px}
h1{color:#58a6ff;font-size:1.3em;margin-bottom:12px}
.controls{display:flex;gap:8px;margin-bottom:16px}
.btn{padding:8px 16px;border:1px solid #30363d;border-radius:6px;background:#21262d;color:#c9d1d9;cursor:pointer;font-size:0.85em}
.btn:hover{background:#30363d}
.btn.start{border-color:#238636;color:#3fb950}
.btn.stop{border-color:#da3633;color:#f85149}
.btn.restart{border-color:#d29922;color:#d29922}
.btn:disabled{opacity:0.4;cursor:not-allowed}
.status-bar{display:flex;align-items:center;gap:8px;margin-bottom:12px}
.pulse{width:10px;height:10px;border-radius:50%;background:#3fb950;animation:pulse 2s infinite}
.pulse.stalled{background:#f85149}
.pulse.done{background:#58a6ff;animation:none}
.pulse.idle{background:#8b949e;animation:none}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.3}}
.progress-bar{width:100%;height:8px;background:#21262d;border-radius:4px;margin-bottom:6px;overflow:hidden}
.progress-fill{height:100%;background:#58a6ff;transition:width 0.3s}
.progress-fill.epoch{background:#3fb950}
.progress-label{display:flex;justify-content:space-between;font-size:0.75em;color:#8b949e;margin-bottom:2px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-bottom:16px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
.card .label{color:#8b949e;font-size:0.7em;text-transform:uppercase;letter-spacing:0.5px}
.card .value{font-size:1.4em;font-weight:600;margin-top:3px}
.card .sub{color:#8b949e;font-size:0.75em;margin-top:2px}
.good{color:#3fb950}.bad{color:#f85149}.warn{color:#d29922}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px}
@media(max-width:900px){.charts{grid-template-columns:1fr}}
.chart-box{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
.chart-box h2{font-size:0.8em;color:#8b949e;margin-bottom:6px}
svg{width:100%;height:160px}
#alerts{margin-bottom:16px;max-height:200px;overflow-y:auto}
.alert{background:#21262d;border-left:3px solid #f85149;padding:8px 12px;border-radius:4px;margin-bottom:6px;font-size:0.8em}
.alert.warn{border-left-color:#d29922}
.alert.good{border-left-color:#3fb950}
.alert .time{color:#8b949e;font-size:0.7em;margin-right:8px}
table{width:100%;border-collapse:collapse;background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden}
th,td{padding:6px 10px;text-align:left;border-bottom:1px solid #21262d;font-size:0.8em}
th{color:#8b949e;font-weight:600;text-transform:uppercase;font-size:0.65em;letter-spacing:0.5px}
</style>
</head>
<body>
<h1>&#9881; Titanium Training Coordinator</h1>
<div class="controls">
  <button class="btn start" id="btn-start" onclick="api('start')">Start</button>
  <button class="btn stop" id="btn-stop" onclick="api('stop')">Stop</button>
  <button class="btn restart" id="btn-restart" onclick="api('restart')">Restart</button>
</div>
<div class="status-bar">
  <div class="pulse idle" id="pulse"></div>
  <span id="status-text">Idle</span>
</div>
<div class="progress-label"><span id="overall-label">Overall</span><span id="overall-pct">0%</span></div>
<div class="progress-bar"><div class="progress-fill" id="progress" style="width:0%"></div></div>
<div class="progress-label" style="margin-top:10px"><span id="epoch-label">Epoch progress</span><span id="epoch-pct">0%</span></div>
<div class="progress-bar"><div class="progress-fill epoch" id="epoch-progress" style="width:0%"></div></div>
<div class="grid" id="cards"></div>
<div class="charts">
  <div class="chart-box"><h2>Loss Curve</h2><svg id="loss-svg"></svg></div>
  <div class="chart-box"><h2>Accuracy</h2><svg id="acc-svg"></svg></div>
  <div class="chart-box"><h2>Learning Rate</h2><svg id="lr-svg"></svg></div>
  <div class="chart-box"><h2>Batch Speed (batch/s)</h2><svg id="speed-svg"></svg></div>
</div>
<div id="alerts"></div>
<table id="history"><thead><tr><th>Epoch</th><th>Train</th><th>Val</th><th>Top1%</th><th>LR</th><th>Time</th></tr></thead><tbody></tbody></table>

<script>
const POLL=1000;
async function api(action){
  try{await fetch('/api/'+action,{method:'POST'})}catch(e){console.error(e)}
}
async function poll(){
  try{
    const r=await fetch('/api/status');
    const d=await r.json();
    update(d);
  }catch(e){document.getElementById('status-text').textContent='Error: '+e.message}
}
function fmt(v,dec=4){if(v==null||v===undefined)return'-';return typeof v==='number'?v.toFixed(dec):v}
function update(d){
  const pulse=document.getElementById('pulse');
  const stxt=document.getElementById('status-text');
  const running=d.running;
  const status=d.status||'idle';
  pulse.className='pulse '+(status==='done'?'done':status==='stalled'||status==='error'?'stalled':running?'':'idle');
  if(status==='done')stxt.textContent='Complete';
  else if(status==='stalled')stxt.textContent='STALLED '+d.stall_seconds+'s';
  else if(status==='error')stxt.textContent='ERROR: '+(d.error||'');
  else if(running){
    stxt.textContent=d.message||status||'running';
  }
  else stxt.textContent='Idle';
  document.getElementById('btn-start').disabled=running;
  document.getElementById('btn-stop').disabled=!running;
  document.getElementById('btn-restart').disabled=!running;
  const batchPct=d.total_batches>0?(d.batch/d.total_batches*100):0;
  const epochPct=d.total_epochs>0?((d.epoch-1+batchPct/100)/d.total_epochs*100):0;
  document.getElementById('progress').style.width=epochPct+'%';
  document.getElementById('overall-pct').textContent=epochPct.toFixed(1)+'%';
  document.getElementById('overall-label').textContent='Overall '+d.epoch+'/'+d.total_epochs+' epochs';
  document.getElementById('epoch-progress').style.width=batchPct+'%';
  document.getElementById('epoch-pct').textContent=batchPct.toFixed(1)+'%';
  document.getElementById('epoch-label').textContent='Epoch '+d.epoch+' batch '+d.batch+'/'+d.total_batches;
  const cards=[
    {l:'Epoch',v:d.epoch+'/'+d.total_epochs,s:'chunk '+(d.chunk_idx+1)+'/'+(d.total_chunks||1)},
    {l:'Batch',v:d.batch+'/'+d.total_batches,s:d.speed?d.speed.toFixed(1)+' b/s':''},
    {l:'Train Loss',v:fmt(d.train_loss),s:batchPct.toFixed(0)+'% of epoch',c:d.train_loss&&d.train_loss<3?'good':d.train_loss&&d.train_loss>5?'bad':''},
    {l:'Val Loss',v:fmt(d.val_loss),s:'best: '+fmt(d.best_val_loss),c:d.val_loss&&d.best_val_loss&&d.val_loss<d.best_val_loss?'good':''},
    {l:'Top1',v:d.val_acc!=null?(d.val_acc*100).toFixed(1)+'%':'-',s:d.best_val_acc!=null?'best: '+(d.best_val_acc*100).toFixed(1)+'%':''},
    {l:'LR',v:fmt(d.lr,5),s:'cosine'},
    {l:'ETA',v:d.eta?d.eta.toFixed(0)+'s':'-',s:d.eta?'('+(d.eta/60).toFixed(1)+' min)':''},
    {l:'Elapsed',v:d.elapsed_s?(d.elapsed_s/60).toFixed(1)+'m':'-',s:d.start_time||''},
  ];
  document.getElementById('cards').innerHTML=cards.map(c=>
    '<div class="card"><div class="label">'+c.l+'</div><div class="value '+(c.c||'')+'">'+c.v+'</div><div class="sub">'+(c.s||'')+'</div></div>'
  ).join('');
  drawCharts(d.history||[]);
  const tbody=document.querySelector('#history tbody');
  tbody.innerHTML=(d.history||[]).slice().reverse().map(e=>
    '<tr><td>'+e.epoch+'</td><td>'+fmt(e.train_loss)+'</td><td>'+fmt(e.val_loss)+'</td><td>'+(e.val_acc!=null?(e.val_acc*100).toFixed(1)+'%':'-')+'</td><td>'+fmt(e.lr,5)+'</td><td>'+(e.time||'-')+'</td></tr>'
  ).join('');
  document.getElementById('alerts').innerHTML=(d.alerts||[]).slice().reverse().map(a=>
    '<div class="alert '+(a.type||'')+'"><span class="time">'+a.time+'</span>'+a.msg+'</div>'
  ).join('');
}
function drawSVG(id,history,key,color,ylabel){
  const svg=document.getElementById(id);
  const w=svg.clientWidth||400,h=160;
  svg.setAttribute('viewBox','0 0 '+w+' '+h);
  let html='';
  const vals=history.map(e=>e[key]).filter(v=>v!=null&&!isNaN(v));
  if(vals.length<2){svg.innerHTML='<text x="10" y="80" fill="#8b949e" font-size="12">Waiting for data...</text>';return}
  const minV=Math.min(...vals)*0.95,maxV=Math.max(...vals)*1.05;
  const pad=30,pw=w-2*pad,ph=h-2*pad;
  // grid
  for(let i=0;i<=4;i++){
    const y=pad+ph*i/4;
    html+='<line x1="'+pad+'" y1="'+y+'" x2="'+(w-pad)+'" y2="'+y+'" stroke="#30363d" stroke-width="0.5"/>';
    html+='<text x="4" y="'+(y+4)+'" fill="#8b949e" font-size="10">'+(maxV-(maxV-minV)*i/4).toFixed(2)+'</text>';
  }
  // line
  let path='';
  history.forEach((e,i)=>{
    const v=e[key];if(v==null||isNaN(v))return;
    const x=pad+pw*i/Math.max(1,history.length-1);
    const y=pad+ph*(1-(v-minV)/(maxV-minV));
    path+=(i===0?'M':'L')+x+','+y+' ';
  });
  html+='<path d="'+path+'" fill="none" stroke="'+color+'" stroke-width="2"/>';
  // dots
  history.forEach((e,i)=>{
    const v=e[key];if(v==null||isNaN(v))return;
    const x=pad+pw*i/Math.max(1,history.length-1);
    const y=pad+ph*(1-(v-minV)/(maxV-minV));
    html+='<circle cx="'+x+'" cy="'+y+'" r="2" fill="'+color+'"/>';
  });
  svg.innerHTML=html;
}
function drawCharts(history){
  drawSVG('loss-svg',history,'train_loss','#58a6ff','Loss');
  drawSVG('acc-svg',history,'val_acc','#3fb950','Acc');
  drawSVG('lr-svg',history,'lr','#d29922','LR');
  // speed from history is per-epoch, use latest from status
  const speedHist=history.map((e,i)=>({speed:i>0?1:0})); // placeholder
}
setInterval(poll,POLL);
poll();
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == "/api/status":
            data = read_status()
            running = is_running()
            age = time.time() - _last_heartbeat if _last_heartbeat > 0 else 999
            status = data.get("status", "")
            if status == "done":
                pass
            elif not running and status != "done":
                status = "idle"
            elif age > STALL_THRESHOLD_S and _last_heartbeat > 0:
                status = "stalled"
                data["stall_seconds"] = int(age)
            else:
                status = "training"
            data["status"] = status
            data["running"] = running
            data["alerts"] = list(_alerts[-20:])
            data["elapsed_s"] = time.time() - data.get("start_time_unix", time.time())
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps(data, default=str).encode())
        elif self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        action = self.path.replace("/api/", "")
        if action == "start":
            start_training()
        elif action == "stop":
            stop_training()
        elif action == "restart":
            restart_training()
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')


def main():
    global _train_args
    raw_argv = sys.argv[1:]
    # Split on first -- : left = coordinator args, right = training args
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        coord_args = raw_argv[:sep_idx]
        train_args = raw_argv[sep_idx + 1:]
    else:
        coord_args = raw_argv
        train_args = []

    ap = argparse.ArgumentParser(description="Training coordinator + dashboard")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(coord_args)

    if train_args:
        _train_args = train_args

    _STATUS_DB.parent.mkdir(parents=True, exist_ok=True)
    if not _STATUS_DB.exists():
        _STATUS_DB.touch()
    threading.Thread(target=monitor_loop, daemon=True).start()

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Coordinator: http://localhost:{args.port}", flush=True)
    print(f"Training args: {' '.join(_train_args)}", flush=True)

    # Auto-start training in background thread AFTER server is up
    if _train_args:
        threading.Thread(target=lambda: (time.sleep(1), start_training()), daemon=True).start()

    server.serve_forever()


if __name__ == "__main__":
    main()
