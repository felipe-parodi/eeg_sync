"""Blind A/B human-verify harness for pose models (defaults to held-out test split)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import threading
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import unquote, urlparse

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import load_yolo

VERDICT_FIELDS = ["id", "image", "frame_path", "left_is_a", "verdict"]
DEFAULT_MANIFEST = TRAINING_DATA_DIR / "frame_manifest.csv"
DEFAULT_OUT = TRAINING_DATA_DIR / "verify"


def filter_rows_by_split(
    rows: List[Dict[str, str]], split: str = "test"
) -> List[Dict[str, str]]:
    """Filter manifest rows to ``split`` (or keep all when ``split == 'all'``)."""
    out = (
        list(rows)
        if split == "all"
        else [r for r in rows if r.get("split", "") == split]
    )
    if not out:
        avail = sorted({r.get("split", "") for r in rows})
        raise ValueError(f"No manifest rows match split={split!r} (available: {avail})")
    return out


def stratified_sample(
    rows: List[Dict[str, str]], n: int, seed: int
) -> List[Dict[str, str]]:
    """Sample ``n`` frames spread evenly across (participant, angle) sessions."""
    groups: Dict[Any, List[Dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["participant"], row["angle"]), []).append(row)
    rng = random.Random(seed)
    for frames in groups.values():
        rng.shuffle(frames)
    order = sorted(groups)
    cur = {k: 0 for k in order}
    picked: List[Dict[str, str]] = []
    while len(picked) < n and any(cur[k] < len(groups[k]) for k in order):
        for k in order:
            if cur[k] < len(groups[k]) and len(picked) < n:
                picked.append(groups[k][cur[k]])
                cur[k] += 1
    return picked


def _write_records(csv_path: Path, records: List[Dict[str, Any]]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=VERDICT_FIELDS)
        w.writeheader()
        w.writerows({f: r.get(f, "") for f in VERDICT_FIELDS} for r in records)


def set_verdict(records: List[Dict[str, Any]], frame_id: Any, verdict: str) -> bool:
    """Set L/R/T (or empty to clear) on the record matching ``frame_id``."""
    norm = str(verdict).strip().upper()
    if norm not in ("L", "R", "T", ""):
        return False
    for r in records:
        if str(r.get("id")) == str(frame_id):
            r["verdict"] = norm
            return True
    return False


def tally(records: List[Dict[str, Any]], name_a: str, name_b: str) -> Dict[str, int]:
    """Map blind L/R verdicts back to model names and count wins/ties."""
    res = {name_a: 0, name_b: 0, "tie": 0, "unjudged": 0}
    for r in records:
        v = str(r.get("verdict", "")).strip().upper()
        la = str(r.get("left_is_a")).lower() in ("true", "1", "yes")
        key = (
            (name_a if la else name_b)
            if v == "L"
            else (
                (name_b if la else name_a)
                if v == "R"
                else "tie" if v == "T" else "unjudged"
            )
        )
        res[key] += 1
    return res


def build_verify_set(
    weights_a: str,
    weights_b: str,
    rows: List[Dict[str, str]],
    out_dir: Path,
    n: int,
    seed: int,
    imgsz: int = 960,
    device: str = "0",
    max_persons: int = 4,
) -> Path:
    """Render blind side-by-side A/B pairs and verdicts.csv; return CSV path."""
    import cv2
    import numpy as np

    from .evaluate import EvalConfig, _draw_pose, _predict_persons

    cfg = EvalConfig(
        weights_b,
        weights_a,
        imgsz=imgsz,
        device=device,
        conf=0.3,
        max_persons=max_persons,
    )
    ma, mb = load_yolo(weights_a), load_yolo(weights_b)
    rng, pdir, recs = random.Random(seed), out_dir / "pairs", []
    pdir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(stratified_sample(rows, n, seed)):
        path = row["frame_path"]
        img = cv2.imread(path)
        if img is None:
            continue
        a, b = _draw_pose(img, _predict_persons(ma, img, cfg)), _draw_pose(
            img, _predict_persons(mb, img, cfg)
        )
        la = rng.random() < 0.5
        left, right = (a, b) if la else (b, a)
        for p, lbl in ((left, "LEFT"), (right, "RIGHT")):
            cv2.putText(
                p, lbl, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
        gap = np.full((left.shape[0], 6, 3), 255, dtype=np.uint8)
        name = f"{idx:03d}_{Path(path).stem}.png"
        cv2.imwrite(str(pdir / name), np.hstack([left, gap, right]))
        recs.append(
            {
                "id": idx,
                "image": name,
                "frame_path": path,
                "left_is_a": la,
                "verdict": "",
            }
        )
    csv_path = out_dir / "verdicts.csv"
    _write_records(csv_path, recs)
    return csv_path


REVIEW_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Pose verify - blind A/B</title>
<style>:root{color-scheme:dark}body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee;display:flex;flex-direction:column;height:100vh}
header{padding:8px 16px;display:flex;align-items:center;gap:16px;border-bottom:1px solid #333}#bar{flex:1;height:12px;background:#333;border-radius:6px;position:relative}
#fill{height:100%;width:0%;background:#4caf50;transition:width .2s;border-radius:6px 0 0 6px}#pos{position:absolute;top:-3px;width:3px;height:18px;background:#fff;border-radius:2px;transform:translateX(-1px);transition:left .15s}
#count{font-variant-numeric:tabular-nums;white-space:nowrap}#toast{position:fixed;left:50%;bottom:84px;transform:translateX(-50%);background:#4caf50;color:#063;font-weight:600;padding:8px 16px;border-radius:8px;opacity:0;transition:opacity .12s;pointer-events:none}
#toast.err{background:#d32f2f;color:#fff}#toast.show{opacity:.96}main{flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;padding:8px}
img{max-width:100%;max-height:100%;object-fit:contain;border:1px solid #333}footer{padding:12px 16px;display:flex;gap:12px;align-items:center;justify-content:center;border-top:1px solid #333;flex-wrap:wrap}
button{font-size:16px;padding:12px 20px;border:none;border-radius:8px;cursor:pointer;color:#fff}#prev,#next{background:#444}#left{background:#1565c0}#tie{background:#616161}#right{background:#6a1b9a}
.cur{outline:3px solid #fff}kbd{background:#000;border:1px solid #555;border-radius:4px;padding:0 6px;font-size:12px}#hint{opacity:.65;font-size:13px;min-width:120px}
#badge{display:none;gap:8px;align-items:center;color:#4caf50;font-size:13px;white-space:nowrap}#badge code{background:#000;color:#eee;padding:3px 8px;border-radius:5px}</style></head><body>
<header><strong>Blind verify</strong><div id="bar"><div id="fill"></div><div id="pos"></div></div><span id="count">0 / 0</span><span id="badge">&#x2713; all judged &mdash; run <code id="cmd"></code></span></header>
<main><img id="img" alt="pair"></main><div id="toast"></div>
<footer><button id="prev">&#x27F5; Prev <kbd>&larr;</kbd></button><button id="left">Left better <kbd>1</kbd></button><button id="tie">Tie <kbd>2</kbd></button><button id="right">Right better <kbd>3</kbd></button><button id="next">Next <kbd>&rarr;</kbd> &#x27F6;</button><span id="hint"></span></footer>
<script>let records=[],i=0,tt=null;const $=id=>document.getElementById(id);
async function load(){const s=await(await fetch('/state')).json();records=s.records;$('cmd').textContent=s.summarize_cmd||'';const u=records.findIndex(r=>!r.verdict);i=u===-1?0:u;render();}
function render(){if(!records.length)return;const r=records[i],j=records.filter(x=>x.verdict).length;$('img').src='/pairs/'+encodeURIComponent(r.image)+'?v='+i;
  $('count').textContent=`pair ${i+1} / ${records.length} · ${j} judged · ${records.length-j} left`;$('fill').style.width=(100*j/records.length)+'%';$('pos').style.left=(records.length>1?100*i/(records.length-1):0)+'%';
  const m={left:'L',tie:'T',right:'R'},lbl={L:'Left',R:'Right',T:'Tie'};for(const id of ['left','tie','right'])$(id).classList.toggle('cur',r.verdict===m[id]);
  $('hint').textContent=r.verdict?'marked: '+lbl[r.verdict]:'unjudged';$('badge').style.display=records.every(x=>x.verdict)?'flex':'none';}
function flash(msg,err=false){const t=$('toast');t.textContent=msg;t.classList.toggle('err',err);t.classList.add('show');if(tt)clearTimeout(tt);tt=setTimeout(()=>t.classList.remove('show'),err?1800:700);}
async function vote(v){const r=records[i],lbl={L:'Left better',R:'Right better',T:'Tie'};
  try{const res=await fetch('/verdict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:r.id,verdict:v})});
    if(!res.ok)throw new Error('HTTP '+res.status);r.verdict=v;flash('\\u2713 saved: '+lbl[v]);i=Math.min(i+1,records.length-1);render();}catch(e){flash('Save failed: '+e.message,true);}}
const move=d=>{i=Math.max(0,Math.min(records.length-1,i+d));render();};
$('left').onclick=()=>vote('L');$('tie').onclick=()=>vote('T');$('right').onclick=()=>vote('R');$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
document.addEventListener('keydown',e=>{const km={ArrowLeft:()=>move(-1),ArrowRight:()=>move(1),'1':()=>vote('L'),'2':()=>vote('T'),'3':()=>vote('R')};if(km[e.key])km[e.key]();});load();</script></body></html>"""


class ReviewState:
    """Thread-safe shared state for the review server."""

    def __init__(
        self, csv_path: Path, pairs_dir: Path, records: List[Dict[str, Any]], cmd: str
    ) -> None:
        self.csv_path, self.pairs_dir = csv_path, pairs_dir.resolve()
        self.records, self.summarize_cmd = records, cmd
        self.lock = threading.Lock()

    def state_json(self) -> bytes:
        recs = [
            {
                "id": r.get("id"),
                "image": r.get("image"),
                "verdict": r.get("verdict", ""),
            }
            for r in self.records
        ]
        return json.dumps(
            {"records": recs, "summarize_cmd": self.summarize_cmd}
        ).encode()

    def save_verdict(self, frame_id: Any, verdict: str) -> bool:
        with self.lock:
            if not set_verdict(self.records, frame_id, verdict):
                return False
            _write_records(self.csv_path, self.records)
            return True


class _ReviewHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, state: ReviewState, **kwargs: Any) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            self._send(200, REVIEW_HTML.encode(), "text/html; charset=utf-8")
        elif path == "/state":
            self._send(200, self.state.state_json(), "application/json")
        elif path.startswith("/pairs/"):
            tgt = (self.state.pairs_dir / Path(path).name).resolve()
            ok = self.state.pairs_dir in tgt.parents and tgt.is_file()
            self._send(
                200 if ok else 404,
                tgt.read_bytes() if ok else b"not found",
                "image/png" if ok else "text/plain",
            )
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if unquote(urlparse(self.path).path) != "/verdict":
            self._send(404, b"not found", "text/plain")
            return
        try:
            data = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
            )
            ok = self.state.save_verdict(data.get("id"), data.get("verdict", ""))
        except (ValueError, KeyError):
            ok = False
        self._send(
            200 if ok else 400, json.dumps({"ok": ok}).encode(), "application/json"
        )


def run_review_server(
    out_dir: Path, name_a: str, name_b: str, port: int, open_browser: bool = True
) -> None:
    """Serve the blind review UI from ``out_dir`` until interrupted."""
    csv_path = out_dir / "verdicts.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"{csv_path} not found -- run 'verify build' first.")
    with csv_path.open(encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))
    cmd = (
        f"python -m pose_training.verify summarize --name-a {name_a} --name-b {name_b}"
    )
    srv = ThreadingHTTPServer(
        ("127.0.0.1", port),
        partial(
            _ReviewHandler, state=ReviewState(csv_path, out_dir / "pairs", records, cmd)
        ),
    )
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    judged = sum(bool(str(r.get("verdict", "")).strip()) for r in records)
    print(f"Review {len(records)} pairs at {url} ({judged} judged). Ctrl+C to stop.")
    if open_browser:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Verdicts saved to", csv_path)
    finally:
        srv.server_close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Blind A/B human-verify harness.")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Render blind A/B pairs + verdicts.csv.")
    b.add_argument("--weights-a", required=True, type=str)
    b.add_argument("--weights-b", required=True, type=str)
    b.add_argument("--manifest", default=str(DEFAULT_MANIFEST), type=str)
    b.add_argument("--split", default="test", type=str)
    b.add_argument("--n", default=150, type=int)
    b.add_argument("--seed", default=0, type=int)
    b.add_argument("--device", default="0", type=str)
    rv = sub.add_parser("review", help="Click through pairs in the browser.")
    rv.add_argument("--port", default=8000, type=int)
    rv.add_argument("--no-open", action="store_true")
    sm = sub.add_parser("summarize", help="Tally a filled-in verdicts.csv.")
    sm.add_argument("--csv", default=str(DEFAULT_OUT / "verdicts.csv"), type=str)
    for sp in (b, rv):
        sp.add_argument("--out-dir", default=str(DEFAULT_OUT), type=str)
    for sp in (b, rv, sm):
        sp.add_argument("--name-a", default="model_a", type=str)
        sp.add_argument("--name-b", default="model_b", type=str)
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    if a.command == "build":
        with open(a.manifest, encoding="utf-8") as fh:
            rows = filter_rows_by_split(list(csv.DictReader(fh)), a.split)
        csv_p = build_verify_set(
            a.weights_a,
            a.weights_b,
            rows,
            Path(a.out_dir),
            a.n,
            a.seed,
            device=a.device,
        )
        print(
            f"Wrote {csv_p}. Run: python -m pose_training.verify review --out-dir {a.out_dir}"
        )
    elif a.command == "review":
        run_review_server(Path(a.out_dir), a.name_a, a.name_b, a.port, not a.no_open)
    else:
        with open(a.csv, encoding="utf-8") as fh:
            res = tally(list(csv.DictReader(fh)), a.name_a, a.name_b)
        print("Verify tally:\n" + "\n".join(f"  {k}: {v}" for k, v in res.items()))


if __name__ == "__main__":
    main()
