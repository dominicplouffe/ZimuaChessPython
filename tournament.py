#!/usr/bin/env python3
"""Round-robin UCI tournament runner with a live web interface.

Plays every engine against every other with color-swapped pairs, real
clock time controls, and full result tracking. Any UCI engine can play —
add third-party engines to engines.json.

Usage:
    .venv/bin/python tournament.py --name night1 \
        --engines engines.json --iterations 10 \
        --base-time 10 --increment 0.1 [--move-cap 5] [--port 8080]

Then open http://127.0.0.1:8080 to watch live games, standings, the
crosstable, and replay any finished game. State is persisted under
tournaments/<name>/ after every game; restarting with the same --name
resumes where it left off.

Games run strictly one at a time: this machine has asymmetric CPU cores
and concurrent games bias results (see matches/README.md).
"""

import argparse
import json
import os
import queue
import random
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

try:
    import chess
    import chess.pgn
except ImportError:
    sys.exit("tournament.py needs python-chess (referee):\n"
             "  .venv/bin/pip install -r requirements.txt\n"
             "then run with .venv/bin/python tournament.py ...")

from match import OPENINGS

MATE_SCORE = 30000
WIN_ADJ_SCORE, WIN_ADJ_PLIES = 700, 4
DRAW_ADJ_SCORE, DRAW_ADJ_PLIES, DRAW_ADJ_MIN_PLY = 15, 8, 100
FLAG_GRACE = 0.15  # seconds of forgiveness on flag fall (I/O overhead)

STATE_LOCK = threading.Lock()
STATE = {
    "name": "",
    "tc": "",
    "engines": [],          # [{name, games, wins, losses, draws, score, elo}]
    "pairwise": {},         # "i-j" -> {w, l, d}  (from i's perspective)
    "games": [],            # per-game records
    "live": None,           # {id, white, black, moves, fens, wtime, btime}
    "total_games": 0,
    "done": False,
    "started": time.time(),
}


# ---------------------------------------------------------------------------
# Engine process (queue-based reader so reads can time out)
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, name, cmd):
        self.name = name
        self.cmd = cmd if isinstance(cmd, list) else shlex.split(cmd)
        self.proc = None
        self.lines = None
        self.last_score = None  # cp, side-to-move perspective
        self.last_info = {}     # latest UCI info: depth, score, nodes, pv, ...

    def start(self):
        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            cwd=os.path.dirname(os.path.abspath(__file__)))
        self.lines = queue.Queue()

        def reader(pipe, q):
            for line in pipe:
                q.put(line.strip())
            q.put(None)

        threading.Thread(target=reader, args=(self.proc.stdout, self.lines),
                         daemon=True).start()
        self.send("uci")
        self.wait_for("uciok", 20)
        self.send("isready")
        self.wait_for("readyok", 20)

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_for(self, token, timeout):
        deadline = time.time() + timeout
        while True:
            remain = deadline - time.time()
            if remain <= 0:
                raise RuntimeError("%s: timeout waiting for %s"
                                   % (self.name, token))
            try:
                line = self.lines.get(timeout=remain)
            except queue.Empty:
                raise RuntimeError("%s: timeout waiting for %s"
                                   % (self.name, token))
            if line is None:
                raise RuntimeError("%s: engine died" % self.name)
            if line.startswith(token):
                return line
            self._note_score(line)

    def _note_score(self, line):
        if not line.startswith("info"):
            return
        t = line.split()
        info = {}
        try:
            for key in ("depth", "seldepth", "nodes", "nps", "time"):
                if key in t:
                    info[key] = int(t[t.index(key) + 1])
            if "score" in t:
                i = t.index("score")
                if t[i + 1] == "cp":
                    info["score_cp"] = int(t[i + 2])
                    self.last_score = info["score_cp"]
                elif t[i + 1] == "mate":
                    n = int(t[i + 2])
                    info["score_mate"] = n
                    self.last_score = MATE_SCORE - abs(n) if n > 0 \
                        else -MATE_SCORE + abs(n)
            if "pv" in t:
                info["pv"] = t[t.index("pv") + 1:]
        except (ValueError, IndexError):
            pass
        if info:
            self.last_info.update(info)

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok", 20)
        self.last_score = None
        self.last_info = {}

    def bestmove(self, moves, wtime, btime, inc, cap):
        """Ask for a move under the given clock (all seconds).
        Returns (uci_move, elapsed_seconds)."""
        pos = "position startpos"
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        self.send("go wtime %d btime %d winc %d binc %d" % (
            max(1, int(wtime * 1000)), max(1, int(btime * 1000)),
            int(inc * 1000), int(inc * 1000)))
        start = time.time()
        stop_sent = False
        hard_deadline = start + min(wtime, cap) + 30 if cap \
            else start + wtime + 30
        while True:
            timeout = 0.1 if (cap and not stop_sent) else 5.0
            try:
                line = self.lines.get(timeout=timeout)
            except queue.Empty:
                line = ""
            if line is None:
                raise RuntimeError("%s: engine died mid-search" % self.name)
            if line:
                self._note_score(line)
                if line.startswith("bestmove"):
                    return line.split()[1], time.time() - start
            now = time.time()
            if cap and not stop_sent and now - start >= cap:
                self.send("stop")
                stop_sent = True
            if now > hard_deadline:
                raise RuntimeError("%s: unresponsive after deadline"
                                   % self.name)

    def quit(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def restart(self):
        self.quit()
        self.start()


# ---------------------------------------------------------------------------
# Game play
# ---------------------------------------------------------------------------

def play_game(game_id, white, black, opening, cfg):
    """Returns a game record dict. Updates STATE['live'] as it goes."""
    board = chess.Board()
    moves = []
    fens = [board.fen()]
    for mv in opening:
        board.push(chess.Move.from_uci(mv))
        moves.append(mv)
        fens.append(board.fen())
    white.new_game()
    black.new_game()
    clocks = {chess.WHITE: cfg["base_time"], chess.BLACK: cfg["base_time"]}
    win_streak = draw_streak = 0
    result, reason = None, None
    t0 = time.time()
    scores = [None] * len(moves)  # white-perspective cp, one per ply
    live_info = {chess.WHITE: {}, chess.BLACK: {}}

    def update_live():
        with STATE_LOCK:
            STATE["live"] = {
                "id": game_id, "white": white.name, "black": black.name,
                "moves": list(moves), "fens": list(fens),
                "wtime": round(clocks[chess.WHITE], 1),
                "btime": round(clocks[chess.BLACK], 1),
                "scores": list(scores),
                "winfo": dict(live_info[chess.WHITE]),
                "binfo": dict(live_info[chess.BLACK]),
            }

    update_live()
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            reason = outcome.termination.name.lower().replace("_", " ")
            break
        if cfg["adjudicate"] and len(moves) >= cfg["max_plies"]:
            result, reason = "1/2-1/2", "adjudicated: max game length"
            break

        mover = white if board.turn == chess.WHITE else black
        side = board.turn
        try:
            mv, elapsed = mover.bestmove(
                moves, clocks[chess.WHITE], clocks[chess.BLACK],
                cfg["increment"], cfg["move_cap"])
        except RuntimeError as exc:
            mover.restart()
            result = "0-1" if side == chess.WHITE else "1-0"
            reason = "forfeit: engine error (%s)" % exc
            break

        clocks[side] -= elapsed
        if clocks[side] < -FLAG_GRACE:
            result = "0-1" if side == chess.WHITE else "1-0"
            reason = "forfeit: flag fell"
            break
        clocks[side] = max(clocks[side], 0.0) + cfg["increment"]

        move = chess.Move.from_uci(mv) if mv != "0000" else None
        if move is None or move not in board.legal_moves:
            result = "0-1" if side == chess.WHITE else "1-0"
            reason = "forfeit: illegal move %s" % mv
            break
        board.push(move)
        moves.append(mv)
        fens.append(board.fen())
        live_info[side] = dict(mover.last_info)
        if mover.last_score is None:
            scores.append(None)
        else:
            scores.append(mover.last_score if side == chess.WHITE
                          else -mover.last_score)
        update_live()

        # Score adjudication (both engines' views, white perspective).
        # With --no-adjudication, games run to a natural finish only.
        if not cfg["adjudicate"]:
            continue
        ws = white.last_score
        bs = -black.last_score if black.last_score is not None else None
        if ws is not None and bs is not None:
            if ws >= WIN_ADJ_SCORE and bs >= WIN_ADJ_SCORE:
                win_streak = win_streak + 1 if win_streak >= 0 else 1
            elif ws <= -WIN_ADJ_SCORE and bs <= -WIN_ADJ_SCORE:
                win_streak = win_streak - 1 if win_streak <= 0 else -1
            else:
                win_streak = 0
            if win_streak >= WIN_ADJ_PLIES:
                result, reason = "1-0", "adjudicated: both agree white wins"
                break
            if win_streak <= -WIN_ADJ_PLIES:
                result, reason = "0-1", "adjudicated: both agree black wins"
                break
            if (len(moves) >= DRAW_ADJ_MIN_PLY and abs(ws) <= DRAW_ADJ_SCORE
                    and abs(bs) <= DRAW_ADJ_SCORE):
                draw_streak += 1
                if draw_streak >= DRAW_ADJ_PLIES:
                    result, reason = "1/2-1/2", "adjudicated: dead draw"
                    break
            else:
                draw_streak = 0

    return {
        "id": game_id, "white": white.name, "black": black.name,
        "result": result, "reason": reason, "plies": len(moves),
        "moves": moves, "opening": " ".join(opening), "scores": scores,
        "duration": round(time.time() - t0, 1),
    }


def write_pgn(rec, cfg, out_dir):
    board = chess.Board()
    for mv in rec["moves"]:
        board.push(chess.Move.from_uci(mv))
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = cfg["name"]
    game.headers["Site"] = "tournament.py"
    game.headers["Round"] = str(rec["id"] + 1)
    game.headers["White"] = rec["white"]
    game.headers["Black"] = rec["black"]
    game.headers["Result"] = rec["result"]
    game.headers["TimeControl"] = "%g+%g" % (cfg["base_time"],
                                             cfg["increment"])
    game.headers["Termination"] = rec["reason"]
    text = str(game) + "\n\n"
    with open(os.path.join(out_dir, "games",
                           "game-%04d.pgn" % (rec["id"] + 1)), "w") as f:
        f.write(text)
    with open(os.path.join(out_dir, "all.pgn"), "a") as f:
        f.write(text)


# ---------------------------------------------------------------------------
# Standings
# ---------------------------------------------------------------------------

def fit_elo(names, games):
    """Simple Bradley-Terry / Elo fit over all results, anchored at mean 0."""
    elo = {n: 0.0 for n in names}
    recs = [(g["white"], g["black"], {"1-0": 1.0, "0-1": 0.0}.get(
        g["result"], 0.5)) for g in games if g["result"]]
    for _ in range(300):
        grad = {n: 0.0 for n in names}
        cnt = {n: 0 for n in names}
        for w, b, s in recs:
            ew = 1.0 / (1.0 + 10 ** ((elo[b] - elo[w]) / 400.0))
            grad[w] += s - ew
            grad[b] += (1.0 - s) - (1.0 - ew)
            cnt[w] += 1
            cnt[b] += 1
        for n in names:
            if cnt[n]:
                elo[n] += 25.0 * grad[n] / cnt[n]
        mean = sum(elo.values()) / len(elo)
        for n in names:
            elo[n] -= mean
    return {n: round(v) for n, v in elo.items()}


def rebuild_standings(cfg, games):
    names = [e["name"] for e in cfg["engines"]]
    stats = {n: {"name": n, "games": 0, "wins": 0, "losses": 0,
                 "draws": 0, "score": 0.0} for n in names}
    pairwise = {}
    for g in games:
        if not g["result"]:
            continue
        w, b, r = g["white"], g["black"], g["result"]
        for n, s in ((w, {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)),
                     (b, {"1-0": 0.0, "0-1": 1.0}.get(r, 0.5))):
            st = stats[n]
            st["games"] += 1
            st["score"] += s
            if s == 1.0:
                st["wins"] += 1
            elif s == 0.0:
                st["losses"] += 1
            else:
                st["draws"] += 1
        key = "%s|%s" % (w, b)
        pw = pairwise.setdefault(key, {"w": 0, "l": 0, "d": 0})
        if r == "1-0":
            pw["w"] += 1
        elif r == "0-1":
            pw["l"] += 1
        else:
            pw["d"] += 1
    elos = fit_elo(names, games)
    table = []
    for n in names:
        st = stats[n]
        st["pct"] = round(100.0 * st["score"] / st["games"], 1) \
            if st["games"] else 0.0
        st["elo"] = elos[n]
        table.append(st)
    table.sort(key=lambda s: (-s["elo"], -s["score"]))
    return table, pairwise


# ---------------------------------------------------------------------------
# Tournament worker
# ---------------------------------------------------------------------------

def build_schedule(cfg):
    """List of (white_idx, black_idx, opening) — deterministic, resumable.

    Openings are assigned per pairing from a book shuffled by book_seed.
    If order_seed is set, the play order of the games is shuffled by it
    (deterministically, so resume still maps game id -> pairing stably)
    instead of the fixed round-robin order.
    """
    n = len(cfg["engines"])
    book = list(OPENINGS)
    random.Random(cfg["book_seed"]).shuffle(book)
    schedule = []
    k = 0
    for _ in range(cfg["iterations"]):
        for i in range(n):
            for j in range(i + 1, n):
                opening = book[k % len(book)].split()
                k += 1
                schedule.append((i, j, opening))
                schedule.append((j, i, opening))
    if cfg.get("order_seed"):
        random.Random(cfg["order_seed"]).shuffle(schedule)
    return schedule


def save_state(out_dir, cfg, games):
    table, pairwise = rebuild_standings(cfg, games)
    with STATE_LOCK:
        STATE["engines"] = table
        STATE["pairwise"] = pairwise
        STATE["games"] = [{k: g[k] for k in
                           ("id", "white", "black", "result", "reason",
                            "plies", "duration")} for g in games]
    tmp = os.path.join(out_dir, "state.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"config": cfg, "games": games}, f)
    os.replace(tmp, os.path.join(out_dir, "state.json"))


def worker(cfg, out_dir, games):
    schedule = build_schedule(cfg)
    with STATE_LOCK:
        STATE["total_games"] = len(schedule)
    engines = {}
    try:
        for e in cfg["engines"]:
            eng = Engine(e["name"], e["cmd"])
            eng.start()
            engines[e["name"]] = eng
        done_ids = {g["id"] for g in games}
        for gid, (wi, bi, opening) in enumerate(schedule):
            if gid in done_ids:
                continue
            white = engines[cfg["engines"][wi]["name"]]
            black = engines[cfg["engines"][bi]["name"]]
            rec = play_game(gid, white, black, opening, cfg)
            games.append(rec)
            games.sort(key=lambda g: g["id"])
            write_pgn(rec, cfg, out_dir)
            save_state(out_dir, cfg, games)
            print("game %d/%d  %s vs %s: %s (%s)" % (
                gid + 1, len(schedule), rec["white"], rec["black"],
                rec["result"], rec["reason"]), flush=True)
    finally:
        for eng in engines.values():
            eng.quit()
    with STATE_LOCK:
        STATE["live"] = None
        STATE["done"] = True
    print("tournament complete.", flush=True)


# ---------------------------------------------------------------------------
# Web interface
# ---------------------------------------------------------------------------

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Zimua Tournament</title><style>
body{font-family:-apple-system,sans-serif;margin:20px;background:#1e1e24;color:#ddd}
h1,h2{color:#fff} a{color:#7ab7ff;text-decoration:none}
table{border-collapse:collapse;margin:10px 0}
td,th{border:1px solid #444;padding:4px 10px;text-align:center}
th{background:#2a2a33} tr:nth-child(even){background:#26262e}
.board{display:grid;grid-template-columns:repeat(8,44px);border:2px solid #555;width:352px}
.sq{width:44px;height:44px;font-size:34px;line-height:44px;text-align:center}
.lt{background:#e8d0aa}.dk{background:#a97a4f}
.sq span{text-shadow:0 0 2px #fff}
.wrap{display:flex;gap:40px;flex-wrap:wrap}
.mv{cursor:pointer;padding:1px 4px}.mv.cur{background:#4a6}
#moves{max-width:360px;line-height:1.7}
button{background:#333;color:#ddd;border:1px solid #555;padding:4px 12px;margin:2px;cursor:pointer}
.small{color:#999;font-size:0.9em}
</style></head><body>
<h1>Zimua Tournament <span class="small" id="tname"></span></h1>
<div id="content"></div>
<script>
// \\uFE0E forces text (not emoji) presentation so CSS colors apply on
// mobile — iOS otherwise renders chess glyphs as emoji.
const WHITE_GLYPH={p:"\\u265F\\uFE0E",n:"\\u265E\\uFE0E",b:"\\u265D\\uFE0E",
  r:"\\u265C\\uFE0E",q:"\\u265B\\uFE0E",k:"\\u265A\\uFE0E"};
function boardHtml(fen){
  let rows=fen.split(" ")[0].split("/"),h='<div class="board">';
  for(let r=0;r<8;r++){let f=0;
    for(const ch of rows[r]){
      if(/\\d/.test(ch)){for(let i=0;i<+ch;i++){h+=sq(r,f++,"");}}
      else{h+=sq(r,f++,ch);}
    }}
  return h+'</div>';
}
function sq(r,f,p){
  let cls=(r+f)%2?"dk":"lt",g="";
  if(p){const w=p===p.toUpperCase();
    g='<span style="color:'+(w?"#fff":"#111")+'">'+WHITE_GLYPH[p.toLowerCase()]+'</span>';}
  return '<div class="sq '+cls+'">'+g+'</div>';
}
function fmtScore(info){
  if(!info)return '?';
  if(info.score_mate!=null)return (info.score_mate>=0?"#":"#-")+Math.abs(info.score_mate);
  if(info.score_cp!=null)return (info.score_cp>0?"+":"")+(info.score_cp/100).toFixed(2);
  return '?';
}
function scoreGraph(scores,idx){
  const W=360,H=120,PAD=6,CAP=1000;
  const n=scores.length,pts=[];
  for(let i=0;i<n;i++){if(scores[i]!=null)pts.push([i,scores[i]]);}
  if(!pts.length)return '<div class="small">no evaluation yet</div>';
  const X=i=>n<=1?W/2:PAD+i*(W-2*PAD)/(n-1);
  const cl=s=>Math.max(-CAP,Math.min(CAP,s));
  const Y=s=>H/2-cl(s)/CAP*(H/2-PAD);
  let d=pts.map((p,k)=>(k?"L":"M")+X(p[0]).toFixed(1)+" "+Y(p[1]).toFixed(1)).join(" ");
  let h='<svg width="'+W+'" height="'+H+'" style="background:#222;border:1px solid #444">';
  h+='<line x1="0" y1="'+(H/2)+'" x2="'+W+'" y2="'+(H/2)+'" stroke="#555" stroke-dasharray="3 3"/>';
  h+='<path d="'+d+'" fill="none" stroke="#7ab7ff" stroke-width="1.5"/>';
  if(idx!=null&&idx>=1){const mx=X(idx-1).toFixed(1);
    h+='<line x1="'+mx+'" y1="0" x2="'+mx+'" y2="'+H+'" stroke="#4a6"/>';}
  return h+'</svg>';
}
function uciRow(name,info){
  info=info||{};
  const pv=(info.pv||[]).slice(0,12).join(" ");
  return '<tr><td style="text-align:left">'+name+'</td><td>'+(info.depth!=null?info.depth:"")+
    '</td><td>'+fmtScore(info)+'</td><td>'+(info.time!=null?(info.time/1000).toFixed(1)+"s":"")+
    '</td><td>'+(info.nodes!=null?info.nodes.toLocaleString():"")+
    '</td><td class="small" style="text-align:left">'+pv+'</td></tr>';
}
function uciTable(winfo,binfo,wname,bname){
  let h='<table><tr><th style="text-align:left">engine</th><th>depth</th><th>score</th>'+
    '<th>time</th><th>nodes</th><th style="text-align:left">pv</th></tr>';
  return h+uciRow(wname,winfo)+uciRow(bname,binfo)+'</table>';
}
function viewer(el,data,live){
  let idx=data.fens.length-1;
  function render(){
    let h='<div class="wrap"><div>'+boardHtml(data.fens[idx]);
    h+='<div><button onclick="V.go(0)">&#9198;</button><button onclick="V.go(V.idx-1)">&#9664;</button>';
    h+='<button onclick="V.go(V.idx+1)">&#9654;</button><button onclick="V.go(1e9)">&#9197;</button> ';
    h+='<span class="small">ply '+idx+'/'+(data.fens.length-1)+'</span></div>';
    if(live)h+='<div class="small">clock W '+live.wtime+'s &middot; B '+live.btime+'s</div>';
    if(live)h+='<div class="small">eval W '+fmtScore(live.winfo)+' &middot; B '+fmtScore(live.binfo)+'</div>';
    h+='</div><div><b>'+data.white+'</b> vs <b>'+data.black+'</b>';
    if(data.result)h+=' &mdash; '+data.result+' <span class="small">('+data.reason+')</span>';
    h+='<div id="moves">';
    data.moves.forEach((m,i)=>{h+='<span class="mv'+(i===idx-1?" cur":"")+'" onclick="V.go('+(i+1)+')">'+
      (i%2==0?((i/2+1)+". "):"")+m+'</span> ';});
    h+='</div></div></div>';
    if(data.scores)h+='<div style="margin-top:10px"><div class="small">evaluation, white perspective (green line = shown ply)</div>'+scoreGraph(data.scores,idx)+'</div>';
    el.innerHTML=h;
  }
  window.V={go:i=>{idx=Math.max(0,Math.min(data.fens.length-1,i));window.V.idx=idx;render();},idx:idx};
  render();
}
async function dash(){
  const s=await (await fetch("/api/state")).json();
  document.getElementById("tname").textContent=s.name+" \\u00B7 "+s.tc;
  let h="";
  const doneGames=s.games.filter(g=>g.result).length;
  h+='<p>'+doneGames+' / '+s.total_games+' games'+(s.done?' \\u2014 FINISHED':'')+'</p>';
  if(s.live){h+='<h2>Live: game '+(s.live.id+1)+'</h2><div id="live"></div>'+
    '<h3>Search output</h3><div id="uci"></div>';}
  h+='<h2>Standings</h2><table><tr><th>#</th><th>engine</th><th>elo</th><th>games</th><th>+</th><th>&minus;</th><th>=</th><th>score%</th></tr>';
  s.engines.forEach((e,i)=>{h+='<tr><td>'+(i+1)+'</td><td>'+e.name+'</td><td>'+e.elo+'</td><td>'+e.games+
    '</td><td>'+e.wins+'</td><td>'+e.losses+'</td><td>'+e.draws+'</td><td>'+e.pct+'</td></tr>';});
  h+='</table>';
  h+='<h2>Crosstable <span class="small">(row engine vs column engine, both colors: W-L-D)</span></h2>';
  h+='<table><tr><th></th>';s.engines.forEach(e=>h+='<th>'+e.name.replace("Zimua ","")+'</th>');h+='</tr>';
  s.engines.forEach(r=>{h+='<tr><th>'+r.name+'</th>';
    s.engines.forEach(c=>{if(r.name===c.name){h+='<td>&mdash;</td>';return;}
      const a=s.pairwise[r.name+"|"+c.name]||{w:0,l:0,d:0};  // row as white
      const b=s.pairwise[c.name+"|"+r.name]||{w:0,l:0,d:0};  // row as black
      const W=a.w+b.l,L=a.l+b.w,D=a.d+b.d;
      h+='<td>'+((W+L+D)?W+'-'+L+'-'+D:'')+'</td>';});
    h+='</tr>';});
  h+='</table>';
  h+='<h2>Games</h2><table><tr><th>#</th><th>white</th><th>black</th><th>result</th><th>reason</th><th>plies</th><th></th></tr>';
  s.games.slice().reverse().forEach(g=>{h+='<tr><td>'+(g.id+1)+'</td><td>'+g.white+'</td><td>'+g.black+
    '</td><td>'+(g.result||"...")+'</td><td class="small">'+(g.reason||"")+'</td><td>'+g.plies+
    '</td><td><a href="/game/'+g.id+'">view</a> <a href="/pgn/'+g.id+'">pgn</a></td></tr>';});
  h+='</table><p><a href="/pgn/all">download all games (PGN)</a></p>';
  document.getElementById("content").innerHTML=h;
  if(s.live){viewer(document.getElementById("live"),
    {fens:s.live.fens,moves:s.live.moves,white:s.live.white,black:s.live.black,
     result:null,scores:s.live.scores},s.live);
    document.getElementById("uci").innerHTML=
      uciTable(s.live.winfo,s.live.binfo,s.live.white,s.live.black);}
}
async function gamePage(id){
  const d=await (await fetch("/api/game/"+id)).json();
  document.getElementById("content").innerHTML=
    '<p><a href="/">&larr; back to tournament</a></p><div id="g"></div>';
  viewer(document.getElementById("g"),d,null);
}
const path=location.pathname;
if(path.startsWith("/game/")){gamePage(path.split("/")[2]);}
else{dash();setInterval(dash,2000);}
</script></body></html>"""


def make_handler(cfg, out_dir, games):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self, text):
            body = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _text(self, text, ctype="application/x-chess-pgn"):
            body = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path.startswith("/game/"):
                return self._html(PAGE)
            if path == "/api/state":
                with STATE_LOCK:
                    return self._json({k: STATE[k] for k in STATE})
            if path.startswith("/api/game/"):
                gid = int(path.split("/")[-1])
                rec = next((g for g in games if g["id"] == gid), None)
                if rec is None:
                    self.send_error(404)
                    return
                board = chess.Board()
                fens = [board.fen()]
                for mv in rec["moves"]:
                    board.push(chess.Move.from_uci(mv))
                    fens.append(board.fen())
                return self._json({
                    "white": rec["white"], "black": rec["black"],
                    "result": rec["result"], "reason": rec["reason"],
                    "moves": rec["moves"], "fens": fens,
                    "scores": rec.get("scores")})
            if path == "/pgn/all":
                fp = os.path.join(out_dir, "all.pgn")
                if os.path.exists(fp):
                    return self._text(open(fp).read())
                self.send_error(404)
                return
            if path.startswith("/pgn/"):
                gid = int(path.split("/")[-1])
                fp = os.path.join(out_dir, "games",
                                  "game-%04d.pgn" % (gid + 1))
                if os.path.exists(fp):
                    return self._text(open(fp).read())
                self.send_error(404)
                return
            self.send_error(404)

    return Handler


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True,
                    help="tournament name (results in tournaments/<name>/)")
    ap.add_argument("--engines", default="engines.json",
                    help="JSON file listing engines: [{name, cmd}, ...]")
    ap.add_argument("--iterations", type=int, default=10,
                    help="color-swapped pairs per pairing "
                         "(10 = 20 games against each opponent)")
    ap.add_argument("--base-time", type=float, default=10.0,
                    help="clock base time per game, seconds")
    ap.add_argument("--increment", type=float, default=0.1,
                    help="clock increment per move, seconds")
    ap.add_argument("--move-cap", type=float, default=0.0,
                    help="optional hard cap per move, seconds (0 = off; "
                         "enforced via UCI stop)")
    ap.add_argument("--max-plies", type=int, default=350)
    ap.add_argument("--no-adjudication", action="store_true",
                    help="disable all adjudication (win/draw by engine "
                         "score agreement and the max-game-length cap); "
                         "every game plays to a natural finish — checkmate, "
                         "stalemate, draw by rule, flag fall, illegal move, "
                         "or crash")
    ap.add_argument("--book-seed", type=int, default=1)
    ap.add_argument("--order-seed", type=int, default=0,
                    help="seed for the play order of games (0 = pick a "
                         "fresh random order per tournament; the chosen "
                         "seed is saved so resuming keeps the same order)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to bind the web UI to (default localhost "
                         "only; use your LAN IP like 192.168.1.20, or "
                         "0.0.0.0 for all interfaces)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    with open(args.engines) as f:
        engines = json.load(f)
    if len(engines) < 2:
        sys.exit("need at least two engines")

    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(root, "tournaments", args.name)
    os.makedirs(os.path.join(out_dir, "games"), exist_ok=True)

    state_fp = os.path.join(out_dir, "state.json")
    saved = None
    if os.path.exists(state_fp):
        with open(state_fp) as f:
            saved = json.load(f)

    # Resolve the play-order seed: reuse the saved one when resuming, honor
    # an explicit --order-seed if given, otherwise pick a fresh random seed
    # so each new tournament plays its games in a different order.
    if saved is not None:
        order_seed = saved["config"].get("order_seed", 0)
    elif args.order_seed:
        order_seed = args.order_seed
    else:
        order_seed = random.SystemRandom().randrange(1, 2 ** 31 - 1)

    cfg = {
        "name": args.name, "engines": engines,
        "iterations": args.iterations, "base_time": args.base_time,
        "increment": args.increment, "move_cap": args.move_cap,
        "max_plies": args.max_plies, "book_seed": args.book_seed,
        "order_seed": order_seed, "adjudicate": not args.no_adjudication,
    }

    games = []
    if saved is not None:
        # Compare only the fields the saved config carries, so tournaments
        # created before order_seed existed still resume cleanly.
        if {k: cfg.get(k) for k in saved["config"]} != saved["config"]:
            sys.exit("tournaments/%s exists with a different config; "
                     "pick a new --name" % args.name)
        games = saved["games"]
        print("resuming: %d games already played" % len(games))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    n = len(engines)
    total = n * (n - 1) * args.iterations
    with STATE_LOCK:
        STATE["name"] = args.name
        STATE["tc"] = "%g+%g%s" % (args.base_time, args.increment,
                                   (" cap %gs" % args.move_cap)
                                   if args.move_cap else "")
        STATE["total_games"] = total
    save_state(out_dir, cfg, games)

    threading.Thread(target=worker, args=(cfg, out_dir, games),
                     daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(cfg, out_dir, games))
    print("tournament '%s': %d engines, %d games, TC %s (order seed %d)" % (
        args.name, n, total, STATE["tc"], cfg["order_seed"]))
    print("watch at  http://%s:%d" % (
        "127.0.0.1" if args.host == "0.0.0.0" else args.host,
        args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down (state saved; rerun same --name to resume)")


if __name__ == "__main__":
    main()
