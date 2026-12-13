#!/usr/bin/env python3
"""Tests for lichess_bot.py -- no network, no engine search.

Run:  python3 tests_lichess.py        (or .venv/bin/python tests_lichess.py)

Everything runs against tests_support/fake_lichess.py (a local scripted
Bot API server) with tests_support/fake_uci_engine.py (an instant engine
that plays the first legal move).  Moves are refereed with python-chess
when installed, otherwise with Zimua's own move generator.
"""

import json
import io
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lichess_bot as lb  # noqa: E402
from tests_support.chessutil import BACKEND, legal_moves  # noqa: E402
from tests_support.fake_explorer import FakeExplorer  # noqa: E402
from tests_support.fake_lichess import FakeLichess, FakeGame  # noqa: E402

FAKE_ENGINE = os.path.join(HERE, "tests_support", "fake_uci_engine.py")


def engine_cmd(extra=""):
    return "%s %s %s" % (shlex.quote(sys.executable), shlex.quote(FAKE_ENGINE),
                         extra)


class Run:
    """lichess_bot.main() in a thread against a FakeLichess."""

    def __init__(self, srv, args=(), engine="", inputs=None, token=None):
        self.srv = srv
        self.out = io.StringIO()
        self.bot = None
        self.code = None
        # a fresh matchmaking state file per run, unless the test gives one
        state = [] if "--mm-state-file" in args else [
            "--mm-state-file", os.path.join(tempfile.mkdtemp(),
                                            "mm_state.json")]
        argv = ["--server", srv.url, "--engine", engine_cmd(engine),
                "--rate-limit-wait", "0.3"] + state + list(args)
        env = {"LICHESS_API_TOKEN": token or srv.token}
        answers = list(inputs or [])

        def fake_input(prompt):
            self.out.write(prompt + "\n")
            return answers.pop(0) if answers else ""

        def target():
            self.code = lb.main(argv, environ=env, stdout=self.out,
                                input_func=fake_input, install_signals=False,
                                on_bot=lambda b: setattr(self, "bot", b))

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def text(self):
        return self.out.getvalue()

    def wait(self, cond, timeout=10.0, what="condition"):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if cond():
                return
            time.sleep(0.02)
        raise AssertionError("timeout waiting for %s\n--- log ---\n%s"
                             % (what, self.text()))

    def join(self, timeout=15.0):
        self.thread.join(timeout)
        if self.thread.is_alive():
            if self.bot:
                self.bot.request_stop(hard=True)
            self.thread.join(5)
            raise AssertionError("bot did not exit\n--- log ---\n"
                                 + self.text())
        assert self.srv.token not in self.text(), "token leaked into log"
        return self.code

    def stop(self, hard=True):
        if self.bot:
            self.bot.request_stop(hard=hard)
        return self.join()


def check(cond, msg, run=None):
    if not cond:
        raise AssertionError(msg + (("\n--- log ---\n" + run.text())
                                    if run else ""))


def chats(srv, gid):
    return [r["form"].get("text") for r in srv.posts("/api/bot/game/%s/chat"
                                                     % gid)]


# ---------------------------------------------------------------------------

def test_token_loading():
    with tempfile.TemporaryDirectory() as d:
        env_path = os.path.join(d, ".env")
        with open(env_path, "w") as f:
            f.write("# my secrets\nOTHER=1\n"
                    "export LICHESS_API_TOKEN=\"lip_fromdotenv\"  \n")
        tok, src = lb.load_token(environ={}, search_dirs=[d])
        check(tok == "lip_fromdotenv" and src == env_path, "dotenv: %r" % tok)
        tok, src = lb.load_token(environ={"LICHESS_API_TOKEN": "lip_env"},
                                 search_dirs=[d])
        check(tok == "lip_env" and "environment" in src, "env wins")
        plain = os.path.join(d, "tok.txt")
        with open(plain, "w") as f:
            f.write("lip_plainfile\n")
        tok, _ = lb.load_token(plain, environ={"LICHESS_API_TOKEN": "x"})
        check(tok == "lip_plainfile", "token-file wins")
        tok, _ = lb.load_token(env_path, environ={})
        check(tok == "lip_fromdotenv", "token-file in .env format")
        with open(env_path, "w") as f:
            f.write("LICHESS_API_TOKEN='lip_quoted' # comment\n")
        check(lb.parse_env_file(env_path)["LICHESS_API_TOKEN"] ==
              "lip_quoted", "quoted value")
        with open(env_path, "w") as f:
            f.write("LICHESS_API_TOKEN=lip_bare # comment\n")
        check(lb.parse_env_file(env_path)["LICHESS_API_TOKEN"] ==
              "lip_bare", "trailing comment")
        empty = tempfile.mkdtemp(dir=d)
        try:
            lb.load_token(environ={}, search_dirs=[empty])
            raise AssertionError("missing token should raise")
        except lb.TokenError as e:
            check("LICHESS_API_TOKEN" in str(e) and "bot:play" in str(e),
                  "helpful error: %s" % e)
    check(lb.mask("lip_abcdefghijkl") == "lip_...", "mask")


def test_missing_token_cli():
    with tempfile.TemporaryDirectory() as d:
        env = {k: v for k, v in os.environ.items()
               if k != "LICHESS_API_TOKEN"}
        p = subprocess.run([sys.executable, os.path.join(HERE,
                                                         "lichess_bot.py"),
                            "--server", "http://127.0.0.1:9"],
                           cwd=d, env=env, capture_output=True, text=True,
                           timeout=20)
        # (the repo-dir .env is also searched; skip if the developer has one)
        if os.path.exists(os.path.join(HERE, ".env")):
            return
        check(p.returncode == 2 and "no Lichess API token" in p.stdout,
              "missing token: %r" % p.stdout)


def test_token_never_logged_subprocess():
    srv = FakeLichess()
    try:
        with tempfile.TemporaryDirectory() as d:
            logf = os.path.join(d, "bot.log")
            srv.add_game(FakeGame("subp0001", end_ply=6))
            env = dict(os.environ, LICHESS_API_TOKEN=srv.token)
            p = subprocess.run(
                [sys.executable, os.path.join(HERE, "lichess_bot.py"),
                 "--server", srv.url, "--engine", engine_cmd(),
                 "--max-total-games", "1", "--log-file", logf],
                cwd=d, env=env, capture_output=True, text=True, timeout=30)
            with open(logf) as f:
                logtext = f.read()
        allout = p.stdout + p.stderr + logtext
        check(p.returncode == 0, "exit code %s\n%s" % (p.returncode, allout))
        check(srv.token not in allout, "token leaked")
        check("game over" in logtext and "lip_..." in logtext,
              "log file content:\n" + logtext)
        check(not srv.errors, "server errors %s" % srv.errors)
    finally:
        srv.close()


def test_not_bot_refuses():
    srv = FakeLichess(title=None)
    try:
        srv.challenge_event("c1")
        run = Run(srv)
        code = run.join()
        check(code == 2, "exit code %s" % code, run)
        check("not a BOT account" in run.text() and "--upgrade" in run.text(),
              "explains upgrade", run)
        check(not srv.posts(), "no POSTs: %s" % srv.posts())
    finally:
        srv.close()


def test_upgrade():
    srv = FakeLichess(title=None)
    try:
        run = Run(srv, ["--upgrade-only"], inputs=["wrongname"])
        check(run.join() == 2, "wrong confirmation -> fail", run)
        check(not srv.posts("/api/bot/account/upgrade"), "not upgraded", run)
        run = Run(srv, ["--upgrade-only"], inputs=["ZimuaBot"])
        check(run.join() == 0, "upgrade ok", run)
        check(len(srv.posts("/api/bot/account/upgrade")) == 1, "upgraded")
        check(srv.account["title"] == "BOT", "now BOT")
    finally:
        srv.close()
    srv = FakeLichess(title=None)
    try:
        run = Run(srv, ["--upgrade-only", "--yes"])
        check(run.join() == 0 and "confirm" not in run.text(),
              "--yes skips prompt", run)
    finally:
        srv.close()


def _args(*extra):
    a = lb.build_parser().parse_args(list(extra))
    a.option_pairs = []
    return a


def test_policy_unit():
    def ch(limit=180, inc=2, variant="standard", rated=False, title=None,
           tc_type="clock"):
        tc = {"type": tc_type}
        if tc_type == "clock":
            tc.update(limit=limit, increment=inc)
        return {"id": "x", "variant": {"key": variant}, "rated": rated,
                "timeControl": tc, "challenger": {"id": "u", "title": title}}

    p = lb.Policy(_args())
    cases = [
        (ch(), None),
        (ch(rated=True), None),
        (ch(title="BOT"), None),
        (ch(variant="chess960"), "standard"),
        (ch(variant="fromPosition"), "standard"),
        (ch(tc_type="correspondence"), "timeControl"),
        (ch(tc_type="unlimited"), "timeControl"),
        (ch(limit=15, inc=0), "tooFast"),
        (ch(limit=0, inc=1), "tooFast"),
        (ch(limit=30, inc=0), None),
        (ch(limit=1800, inc=30), None),
        (ch(limit=3600, inc=0), "tooSlow"),
        (ch(limit=300, inc=45), "tooSlow"),
    ]
    for c, want in cases:
        got = p.decline_reason(c)
        check(got == want, "%s -> %r, want %r" % (c, got, want))
    check(lb.Policy(_args("--allow-from-position")).decline_reason(
        ch(variant="fromPosition")) is None, "fromPosition allowed")
    check(lb.Policy(_args("--rated-only")).decline_reason(ch()) == "rated",
          "rated only")
    check(lb.Policy(_args("--casual-only")).decline_reason(ch(rated=True))
          == "casual", "casual only")
    check(lb.Policy(_args("--no-bots")).decline_reason(ch(title="BOT"))
          == "noBot", "no bots")
    check(lb.Policy(_args("--no-humans")).decline_reason(ch()) == "onlyBot",
          "no humans")
    check(lb.Policy(_args("--min-base", "60", "--max-base", "600"))
          .decline_reason(ch(limit=900)) == "tooSlow", "custom max")
    for r in [w for _, w in cases if w]:
        check(r in lb.DECLINE_REASONS, "valid reason " + r)


def test_challenges_integration():
    srv = FakeLichess()
    try:
        run = Run(srv, ["--no-bots"])
        run.wait(lambda: run.bot and run.bot.user_id, what="login")
        srv.challenge_event("v960", variant="chess960")
        srv.challenge_event("corr", tc_type="correspondence")
        srv.challenge_event("fast", limit=15, inc=0)
        srv.challenge_event("slow", limit=3600, inc=0)
        srv.challenge_event("botc", title="BOT")
        srv.challenge_event("mine", challenger="zimuabot")  # our own
        busy_game = FakeGame("good0001", opponent_delay=None, end_ply=99)
        srv.challenge_games["good0001"] = busy_game
        srv.challenge_event("good0001", rated=True)
        run.wait(lambda: busy_game.connections > 0, what="game start")
        srv.challenge_event("busy")
        run.wait(lambda: len(srv.posts("/api/challenge/busy/decline")) == 1,
                 what="busy decline")
        reasons = {r["path"].split("/")[3]: r["form"].get("reason")
                   for r in srv.posts("/api/challenge/")
                   if r["path"].endswith("/decline")}
        want = {"v960": "standard", "corr": "timeControl", "fast": "tooFast",
                "slow": "tooSlow", "botc": "noBot", "busy": "later"}
        check(reasons == want, "declines %s" % reasons, run)
        check([r["path"] for r in srv.posts("/api/challenge/")
               if r["path"].endswith("/accept")] ==
              ["/api/challenge/good0001/accept"], "accepts", run)
        check(not srv.posts("/api/challenge/mine"), "own challenge ignored")
        # graceful stop: decline new challenges, finish the game, exit 0
        run.bot.request_stop()
        srv.challenge_event("late")
        run.wait(lambda: srv.posts("/api/challenge/late/decline"),
                 what="decline while stopping")
        check(run.thread.is_alive(), "still running while a game is on", run)
        busy_game.opponent_delay = 0.01
        srv._schedule_opponent(busy_game)
        busy_game.end_ply = len(busy_game.moves) + 4
        check(run.join() == 0, "graceful exit code", run)
        check(busy_game.status == "resign" and busy_game.winner == "white",
              "game finished normally: %s" % busy_game.status, run)
        check("declined challenge fast" in run.text() and
              "reason: tooFast" in run.text(), "decline logged", run)
        check(not srv.errors, "server errors %s" % srv.errors, run)
    finally:
        srv.close()


def _play(game, args=(), engine="", srv=None):
    srv = srv or FakeLichess()
    try:
        srv.add_game(game)
        run = Run(srv, ["--max-total-games", "1"] + list(args), engine)
        code = run.join(20)
        return srv, run, code
    finally:
        srv.close()


def _check_clean_game(srv, run, game, code, n_bot_moves):
    check(code == 0, "exit code %s" % code, run)
    check(not srv.errors, "server errors %s" % srv.errors, run)
    check(len(game.bot_moves) == n_bot_moves, "bot moves %s, want %d"
          % (game.bot_moves, n_bot_moves), run)
    check(game.status != "started", "game over", run)


def test_full_game_white():
    g = FakeGame("white001", "white", end_ply=12)
    srv, run, code = _play(g)
    _check_clean_game(srv, run, g, code, 6)
    c = chats(srv, g.id)
    check(c == [lb.DEFAULT_GREETING, "gg"], "chat %s" % c, run)
    check("game over: 1-0 (resign) -- Zimua won as white" in run.text(),
          "result log", run)
    check(run.text().count("depth 1  score +0.00") == 6, "move log", run)


def test_full_game_black():
    g = FakeGame("black001", "black", end_ply=11)
    srv, run, code = _play(g, ["--no-chat"])
    _check_clean_game(srv, run, g, code, 5)
    check(chats(srv, g.id) == [], "--no-chat", run)
    check("Zimua won as black" in run.text(), "result", run)


def test_from_position_white_and_black():
    fen_w = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 45"
    g = FakeGame("fenw0001", "white", initial_fen=fen_w, end_ply=6)
    srv, run, code = _play(g)
    _check_clean_game(srv, run, g, code, 3)
    check("from FEN" in run.text() and "45. " in run.text(), "fen log", run)
    fen_b = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 45"
    g = FakeGame("fenb0001", "black", initial_fen=fen_b, end_ply=5)
    srv, run, code = _play(g)
    _check_clean_game(srv, run, g, code, 3)
    check("45... " in run.text(), "black move numbering", run)


def test_reconnect_mid_game():
    g = FakeGame("recon001", "white", end_ply=12, disconnect_at=(3, 7))
    srv, run, code = _play(g)
    _check_clean_game(srv, run, g, code, 6)
    check(g.connections == 3, "connections %d" % g.connections, run)
    check(run.text().count("reconnected, re-syncing") == 2, "resync log",
          run)


def test_draw_offer_accept():
    fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 45"
    g = FakeGame("drawy001", "white", initial_fen=fen, end_ply=20,
                 draw_offer_at=2, end_status="resign")
    srv, run, code = _play(g, engine="--score 5")
    check(code == 0 and not srv.errors, "clean %s" % srv.errors, run)
    check(len(srv.posts("/api/bot/game/drawy001/draw/yes")) == 1,
          "accepted draw", run)
    check(g.status == "draw" and len(g.bot_moves) == 1, "drawn after 1 move",
          run)
    check("game over: 1/2-1/2 (draw)" in run.text(), "draw log", run)


def test_draw_offer_decline():
    fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 45"
    g = FakeGame("drawn001", "white", initial_fen=fen, end_ply=8,
                 draw_offer_at=2)
    srv, run, code = _play(g, engine="--score 200")
    _check_clean_game(srv, run, g, code, 4)
    check(len(srv.posts("/api/bot/game/drawn001/draw/no")) == 1, "declined",
          run)
    check(not srv.posts("/api/bot/game/drawn001/draw/yes"), "no yes", run)
    # level score but too early (move 2 < 40): declined as well
    g = FakeGame("drawe001", "white", end_ply=8, draw_offer_at=2)
    srv, run, code = _play(g, engine="--score 0")
    _check_clean_game(srv, run, g, code, 4)
    check(len(srv.posts("/api/bot/game/drawe001/draw/no")) == 1,
          "early offer declined", run)


def test_opponent_gone_claim():
    g = FakeGame("gone0001", "white", end_ply=50, gone_at=3)
    srv, run, code = _play(g)
    check(code == 0 and not srv.errors, "clean %s" % srv.errors, run)
    claims = srv.posts("/api/bot/game/gone0001/claim-victory")
    check(len(claims) == 1 and g.status == "timeout" and
          g.winner == "white", "claimed: %s" % g.status, run)


def test_engine_crash_resigns():
    g = FakeGame("crash001", "white", end_ply=50)
    srv, run, code = _play(g, engine="--crash-after 2")
    check(code == 0 and not srv.errors, "clean %s" % srv.errors, run)
    check(len(g.bot_moves) == 2, "two moves before crash", run)
    check(len(srv.posts("/api/bot/game/crash001/resign")) == 1, "resigned",
          run)
    check("engine crashed" in run.text() and "Zimua lost" in run.text(),
          "crash logged", run)


def test_engine_start_failure_aborts():
    g = FakeGame("abort001", "white", end_ply=50)
    srv, run, code = _play(g, ["--no-engine-check"], engine="--fail-start")
    check(code == 0 and not srv.errors, "clean %s" % srv.errors, run)
    check(len(srv.posts("/api/bot/game/abort001/abort")) == 1, "aborted", run)
    check(g.status == "aborted" and not g.bot_moves, "no moves", run)
    # without --no-engine-check the bot refuses to start at all
    srv = FakeLichess()
    try:
        srv.challenge_event("c1")
        run = Run(srv, [], engine="--fail-start")
        check(run.join() == 3, "engine check exit code", run)
        check(not srv.posts("/api/challenge"), "no accept", run)
    finally:
        srv.close()


def test_options_and_validation():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "setoption.log")
        g = FakeGame("opts0001", "white", end_ply=2)
        srv, run, code = _play(g, ["--option", "syzygypath=~/syzygy",
                                   "--option", "Hash=64"],
                               engine="--setoption-log " + shlex.quote(log))
        check(code == 0, "exit", run)
        with open(log) as f:
            lines = f.read()
        home = os.path.expanduser("~")
        check("setoption name SyzygyPath value %s/syzygy" % home in lines and
              "setoption name Hash value 64" in lines and
              "setoption name MoveOverhead value 300" in lines,
              "setoption lines:\n" + lines, run)
    srv = FakeLichess()
    try:
        run = Run(srv, ["--option", "NoSuchOption=1"])
        check(run.join() == 3 and "no UCI option 'NoSuchOption'"
              in run.text(), "unknown option rejected", run)
    finally:
        srv.close()


def test_rate_limit_backoff():
    srv = FakeLichess()
    try:
        srv.rate_limit["/api/account"] = 1
        srv.rate_limit["/api/challenge/c1/accept"] = 1
        g = FakeGame("c1", end_ply=2)
        srv.challenge_games["c1"] = g
        srv.challenge_event("c1")
        run = Run(srv, ["--max-total-games", "1"])
        code = run.join()
        check(code == 0 and g.status == "resign", "game played", run)
        acc = [r["time"] for r in srv.requests if r["path"] == "/api/account"]
        check(len(acc) == 2 and acc[1] - acc[0] >= 0.29,
              "account retried after backoff: %s" % acc, run)
        acp = [r["time"] for r in srv.posts("/api/challenge/c1/accept")]
        check(len(acp) == 2 and acp[1] - acp[0] >= 0.29, "accept retried",
              run)
        check(run.text().count("rate limited (HTTP 429)") == 2, "logged", run)
    finally:
        srv.close()


def test_outgoing_challenge():
    srv = FakeLichess()
    try:
        run = Run(srv, ["--challenge", "someone", "--tc", "1+0", "--rated",
                        "--max-total-games", "1"])
        run.wait(lambda: srv.posts("/api/challenge/someone"),
                 what="challenge")
        post = srv.posts("/api/challenge/someone")[0]
        check(post["form"] == {"clock.limit": "60", "clock.increment": "0",
                               "rated": "true", "color": "random",
                               "variant": "standard"},
              "form %s" % post["form"], run)
        # lichess echoes our own challenge on the event stream: ignore it
        srv.challenge_event("outsome", challenger="zimuabot", limit=60, inc=0)
        g = FakeGame("outsome", "black", end_ply=3)
        srv.add_game(g)
        check(run.join() == 0, "exit", run)
        check(not srv.posts("/api/challenge/outsome"), "no self-accept", run)
        check(len(g.bot_moves) == 1 and not srv.errors, "played", run)
    finally:
        srv.close()


def test_hard_stop_resigns():
    srv = FakeLichess()
    try:
        g = FakeGame("hard0001", "black", opponent_delay=None, end_ply=50)
        srv.add_game(g)
        run = Run(srv)
        run.wait(lambda: g.connections > 0, what="game stream")
        run.wait(lambda: "game start" in run.text(), what="game start")
        code = run.stop(hard=True)
        check(code == 130, "hard exit code %s" % code, run)
        check(len(srv.posts("/api/bot/game/hard0001/resign")) == 1,
              "resigned on hard stop", run)
    finally:
        srv.close()


def test_lost_move_response():
    # the server applies the bot's 2nd move (ply 3) but drops the response
    g = FakeGame("lost0001", "white", end_ply=12, drop_response_at=(3,))
    srv, run, code = _play(g)
    _check_clean_game(srv, run, g, code, 6)
    check(not srv.posts("/api/bot/game/lost0001/resign"), "no resign", run)
    check("confirmed by game state" in run.text() and
          "Zimua won as white" in run.text(), "resynced", run)


def test_move_429_retried_quickly():
    g = FakeGame("m4290001", "white", end_ply=6, move_429=2)
    srv = FakeLichess()
    t = time.time()
    srv, run, code = _play(g, ["--rate-limit-wait", "60"], srv=srv)
    _check_clean_game(srv, run, g, code, 3)
    check(time.time() - t < 15, "no 60 s sleeps on a move 429", run)
    check(not srv.posts("/api/bot/game/m4290001/resign"), "no resign", run)


def test_game_ends_during_search():
    # opponent resigns while the bot is thinking about its 2nd move
    g = FakeGame("oppr0001", "white", end_ply=50, opp_resign_at=2)
    srv, run, code = _play(g, engine="--delay 0.6")
    check(code == 0, "exit %s" % code, run)
    gposts = [r["path"] for r in srv.posts("/api/bot/game/oppr0001/")
              if "/chat" not in r["path"]]
    check(len(gposts) == 2 and gposts[1].startswith(
        "/api/bot/game/oppr0001/move/"), "one late move, no resign: %s"
          % gposts, run)
    check("resigning" not in run.text() and "Zimua won" in run.text(),
          "no resign log", run)


def test_stop_waits_for_accepted_challenge():
    srv = FakeLichess()
    try:
        srv.start_delay = 1.0
        g = FakeGame("pend0001", "white", end_ply=6)
        srv.challenge_games["pend0001"] = g
        run = Run(srv)
        run.wait(lambda: run.bot and run.bot.user_id, what="login")
        srv.challenge_event("pend0001")
        run.wait(lambda: srv.posts("/api/challenge/pend0001/accept"),
                 what="accept")
        run.bot.request_stop()
        check(run.join() == 0, "exit", run)
        check(g.status == "resign" and len(g.bot_moves) == 3 and
              not srv.errors, "pending game played: %s %s"
              % (g.status, g.bot_moves), run)
    finally:
        srv.close()


def test_malformed_events_survive():
    srv = FakeLichess()
    try:
        srv.push_event(["not", "a", "dict"])
        srv.push_event({"type": "challenge", "challenge": {
            "id": "bad1", "timeControl": {"type": "clock", "limit": None}}})
        srv.push_event({"type": "challenge", "challenge": None})
        srv.push_event({"type": "gameStart", "game": None})
        g = FakeGame("malf0001", "black", end_ply=5)
        srv.add_game(g)
        run = Run(srv, ["--max-total-games", "1"])
        check(run.join() == 0, "exit", run)
        check(len(g.bot_moves) == 2 and g.status == "resign" and
              not srv.errors, "game played: %s" % g.bot_moves, run)
        check(srv.posts("/api/challenge/bad1/decline"), "bad1 declined", run)
    finally:
        srv.close()


def test_redirect_refused_and_https_required():
    import http.server
    got = []

    class Other(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            got.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    target = "http://127.0.0.1:%d/steal" % other.server_address[1]

    class Redir(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()

    red = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redir)
    threading.Thread(target=red.serve_forever, daemon=True).start()
    try:
        api = lb.Lichess("http://127.0.0.1:%d" % red.server_address[1],
                         "lip_SECRET", lb.Log(io.StringIO()))
        try:
            api.account()
            raise AssertionError("redirect followed")
        except lb.ApiError as e:
            check(e.status == 302, "status %s" % e.status)
        check(got == [], "token forwarded: %s" % got)
    finally:
        for s in (other, red):
            s.shutdown()
            s.server_close()
    lb.check_server_url("https://lichess.org")
    lb.check_server_url("http://localhost:9663")
    for bad in ("http://lichess.org", "ftp://x", "lichess.org"):
        try:
            lb.check_server_url(bad)
            raise AssertionError("accepted " + bad)
        except ValueError:
            pass


def test_sigint_process_group_finishes_game():
    import signal
    if os.name != "posix":
        return
    srv = FakeLichess()
    try:
        with tempfile.TemporaryDirectory() as d:
            logf = os.path.join(d, "bot.log")
            g = FakeGame("ctrl0001", "white", end_ply=16,
                         opponent_delay=0.15)
            srv.add_game(g)
            env = dict(os.environ, LICHESS_API_TOKEN=srv.token)
            p = subprocess.Popen(
                [sys.executable, os.path.join(HERE, "lichess_bot.py"),
                 "--server", srv.url, "--engine", engine_cmd(),
                 "--log-file", logf],
                cwd=d, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, start_new_session=True)

            def logtext():
                try:
                    with open(logf) as f:
                        return f.read()
                except OSError:
                    return ""
            deadline = time.time() + 15
            while "1. " not in logtext() and time.time() < deadline:
                time.sleep(0.05)
            os.killpg(p.pid, signal.SIGINT)   # what a terminal Ctrl+C does
            out, err = p.communicate(timeout=30)
            text = logtext()
        check(p.returncode == 0, "exit %s\n%s%s" % (p.returncode, text, err))
        check(not srv.posts("/api/bot/game/ctrl0001/resign") and
              g.status == "resign" and g.winner == "white" and
              len(g.bot_moves) == 8, "game finished: %s %s\n%s"
              % (g.status, g.bot_moves, text))
        check("engine crashed" not in text and "Traceback" not in err and
              "Exception ignored" not in err, "clean:\n%s\n%s" % (text, err))
    finally:
        srv.close()


def test_hard_stop_resign_no_backoff():
    srv = FakeLichess()
    try:
        g = FakeGame("hard0002", "black", opponent_delay=None, end_ply=50)
        srv.add_game(g)
        srv.rate_limit["/api/bot/game/hard0002/resign"] = 5
        run = Run(srv, ["--rate-limit-wait", "60"])
        run.wait(lambda: "game start" in run.text(), what="game start")
        t = time.time()
        code = run.stop(hard=True)
        check(code == 130 and time.time() - t < 8, "hard stop took %.1fs"
              % (time.time() - t), run)
    finally:
        srv.close()


def test_miniboard():
    b = lb.MiniBoard()
    for m in "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6".split():
        b.push(m)
    check(b.push("e1h1") == "e1g1", "king-takes-rook normalised")
    check(b.sq[lb.MiniBoard.idx("f1")] == "R", "rook moved")
    check(b.push("e8e7") == "e8e7" and b.fullmove == 5, "plain move")
    b = lb.MiniBoard("r3k3/8/8/8/8/8/8/4K3 b q - 0 30")
    check(b.push("e8c8") == "e8c8" and b.sq[lb.MiniBoard.idx("d8")] == "r",
          "queenside castle")
    check(b.white_to_move and b.fullmove == 31, "side/fullmove")
    b = lb.MiniBoard("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    b.push("e5d6")
    check(b.sq[lb.MiniBoard.idx("d5")] is None, "en passant capture")
    check(lb.parse_tc("3+2") == (180, 2) and lb.parse_tc("0.5+0") == (30, 0),
          "parse_tc")


def test_help_mentions_flags():
    h = lb.build_parser().format_help()
    for flag in ("--upgrade", "--option", "--max-games", "--no-bots",
                 "--challenge", "--draw-accept-cp", "--server",
                 "--matchmaking", "--mm-tc", "--mm-rated",
                 "--mm-rating-range", "--mm-idle", "--mm-timeout",
                 "--mm-decline-cooldown", "--mm-avoid-repeat",
                 "--mm-allow-repeat", "--mm-block", "--mm-max-online",
                 "--mm-max-per-hour", "--mm-max-per-day",
                 "--mm-state-file", "--book", "--book-max-ply",
                 "--book-min-games", "--book-pick", "--book-speeds",
                 "--book-ratings", "--book-timeout", "--book-min-clock",
                 "--explorer-server"):
        check(flag in h, "help has " + flag)


# ---------------------------------------------------------------------------
# matchmaking

MM = ["--matchmaking", "--mm-idle", "0.1", "--mm-tc", "3+2"]

# The real etiquette floors and back-offs (15 s gaps, 10 s minimum idle,
# 60 s after a 429, ...) would make the tests slow: shrink them here; the
# tests that check the floors themselves put the real values back.
REAL_MM = {k: getattr(lb, k) for k in (
    "MM_RETRY_GAP", "MM_MAX_GAP", "MM_MIN_IDLE", "MM_MIN_TIMEOUT",
    "MM_MIN_429_PAUSE", "MM_MAX_429_PAUSE", "MM_FETCH_TIMEOUT",
    "MM_CANCEL_RETRY")}
FAST_MM = {"MM_RETRY_GAP": 0.05, "MM_MAX_GAP": 0.4, "MM_MIN_IDLE": 0.0,
           "MM_MIN_TIMEOUT": 0.0, "MM_MIN_429_PAUSE": 0.0,
           "MM_MAX_429_PAUSE": 5.0, "MM_FETCH_TIMEOUT": 15.0,
           "MM_CANCEL_RETRY": 0.2}


class mm_consts:
    """with mm_consts(MM_RETRY_GAP=...): temporarily set lb constants."""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: getattr(lb, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(lb, k, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(lb, k, v)


for _k, _v in FAST_MM.items():
    setattr(lb, _k, _v)


def test_mm_speed_and_tc_parsing():
    cases = [((15, 0), "ultraBullet"), ((0, 1), "bullet"),
             ((60, 0), "bullet"), ((60, 3), "blitz"), ((180, 2), "blitz"),
             ((300, 3), "blitz"), ((300, 5), "rapid"), ((600, 0), "rapid"),
             ((900, 10), "rapid"), ((1500, 0), "classical"),
             ((1800, 30), "classical")]
    for (base, inc), want in cases:
        got = lb.speed_of(base, inc)
        check(got == want, "%s+%s -> %s, want %s" % (base, inc, got, want))
    check(lb.parse_tc_list("3+2, 5+3,3+2") == [(180, 2), (300, 3)],
          "tc list")
    check(lb.parse_tc_list("0.5+0") == [(30, 0)], "fractional minutes")
    for bad in ("", ",", "3", "3+x", "a+1", "3+-1"):
        try:
            lb.parse_tc_list(bad)
            raise AssertionError("accepted %r" % bad)
        except ValueError:
            pass
    ok, bad = lb.matchmaking_tcs(_args("--mm-tc", "0.25+0,3+2,60+0,5+45"),
                                 lb.Policy(_args()))
    check(ok == [(180, 2)] and [r for _, r in bad] ==
          ["ultraBullet: bots may not play it", "tooSlow", "tooSlow"],
          "validated: %s %s" % (ok, bad))
    ok, bad = lb.matchmaking_tcs(_args("--mm-tc", "1+0,3+2"),
                                 lb.Policy(_args("--min-base", "120")))
    check(ok == [(180, 2)] and bad[0][1] == "tooFast", "min-base")
    ok, _ = lb.matchmaking_tcs(_args("--mm-rated"),
                               lb.Policy(_args("--casual-only")))
    check(ok == [], "rated vs --casual-only")
    ok, _ = lb.matchmaking_tcs(_args(), lb.Policy(_args("--rated-only")))
    check(ok == [], "casual vs --rated-only")


def test_mm_rating_and_candidates():
    acc = {"perfs": {"blitz": {"rating": 1800, "games": 40},
                     "bullet": {"rating": 2000, "games": 3, "prov": True}}}
    check(lb.our_rating(acc, "blitz") == (1800, True), "established")
    check(lb.our_rating(acc, "bullet") == (1500, False), "provisional")
    check(lb.our_rating(acc, "rapid") == (1500, False), "no rating")
    check(lb.our_rating({}, "blitz") == (1500, False), "no perfs")
    U = FakeLichess.bot_user
    online = [U("Near", 1700), U("Far", 2200), U("Low", 1490),
              U("Edge", 1500), U("Prov", 1800, prov=True),
              U("NoBlitz", 1800, speed="bullet"),
              U("Tos", 1800, tosViolation=True),
              U("Closed", 1800, disabled=True),
              U("ZimuaBot", 1800), U("Blocked", 1800), U("Cool", 1800),
              U("LastOne", 1800), {"id": "human", "username": "Human",
                                   "title": "GM", "perfs": {}},
              "junk", U("Near", 1700)]
    exclude = {"zimuabot", "blocked", "cool", "lastone"}
    got = lb.mm_candidates(online, "blitz", 1500, 2100, exclude)
    names = [c["name"] for c in got]
    check(names == ["Near", "Edge", "Prov", "NoBlitz"], "candidates %s"
          % names)
    by = {c["name"]: c for c in got}
    check(by["Prov"]["prov"] and by["NoBlitz"]["prov"] and
          by["NoBlitz"]["rating"] == 1500 and not by["Near"]["prov"],
          "provisional flags %s" % got)
    # block list matches the username case-insensitively, even if the id
    # differs
    got = lb.mm_candidates([U("Someone", 1500)], "blitz", 0, 3000,
                           {"someone"})
    check(got == [], "blocked by name")
    # weighted choice prefers established ratings (3:1)
    import random
    rng = random.Random(1)
    cands = [{"name": "a", "prov": False}, {"name": "b", "prov": True}]
    n = sum(lb.pick_candidate(cands, rng)["name"] == "a"
            for _ in range(2000))
    check(1300 < n < 1700, "weighting %d/2000" % n)


def _mm_srv():
    srv = FakeLichess()
    srv.account["perfs"] = {"blitz": {"rating": 1600, "games": 50}}
    return srv


def test_mm_refuses_bad_config():
    for extra, msg in ((["--mm-tc", "0.25+0,60+0"], "refusing to start"),
                       (["--mm-rated", "--casual-only"],
                        "refusing to start"),
                       (["--no-bots"], "--no-bots"),
                       (["--mm-tc", "3+x"], "bad time control")):
        srv = _mm_srv()
        try:
            run = Run(srv, ["--matchmaking"] + extra)
            check(run.join() == 2 and msg in run.text(), "refused %s"
                  % extra, run)
            check(not srv.requests, "no requests before validation", run)
        finally:
            srv.close()


def test_mm_cycle_plays_game():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("ZimuaBot", 1600),
                           srv.bot_user("TooStrong", 2500),
                           srv.bot_user("Partner", 1700)]
        srv.mm_outcomes = {"partner": ("accept", {"bot_color": "white",
                                                  "end_ply": 6})}
        run = Run(srv, MM + ["--max-total-games", "1", "--mm-rated"])
        check(run.join() == 0, "exit", run)
        posts = srv.challenge_posts()
        check(len(posts) == 1 and posts[0]["path"] ==
              "/api/challenge/Partner", "one challenge: %s"
              % [p["path"] for p in posts], run)
        check(posts[0]["form"] == {"clock.limit": "180",
                                   "clock.increment": "2", "rated": "true",
                                   "color": "random", "variant": "standard"},
              "form %s" % posts[0]["form"], run)
        q = [r["query"] for r in srv.requests
             if r["path"] == "/api/bot/online"]
        check(q and q[0].get("nb") == "200", "online query %s" % q, run)
        g = srv.games["mm000001"]
        check(g.status == "resign" and len(g.bot_moves) == 3 and
              not srv.errors, "game played %s" % srv.errors, run)
        t = run.text()
        check("matchmaking: challenged Partner (1700) 3+2 rated" in t and
              "matchmaking: Partner accepted our challenge" in t and
              "matchmaking on: 3+2 (blitz)" in t, "logged", run)
        check(not srv.posts("/api/challenge/mm000001/accept"),
              "own echoed challenge not accepted", run)
    finally:
        srv.close()


def test_mm_decline_cooldown_then_other():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("NoA", 1600),
                           srv.bot_user("NoB", 1650),
                           srv.bot_user("Yes", 1550)]
        srv.mm_outcomes = {"noa": ("decline", "later"),
                           "nob": ("decline", "casual"),
                           "yes": ("accept", {"end_ply": 4})}
        run = Run(srv, MM + ["--max-total-games", "1"])
        check(run.join() == 0, "exit", run)
        names = [p["path"].split("/")[3] for p in srv.challenge_posts()]
        check(names[-1] == "Yes" and len(names) == len(set(names)),
              "never re-challenged a decliner: %s" % names, run)
        t = run.text()
        for n in names[:-1]:
            check("matchmaking: %s declined our challenge" % n in t,
                  "decline logged", run)
    finally:
        srv.close()
    # all decline: each challenged once, then "no suitable opponent"
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("NoA", 1600),
                           srv.bot_user("NoB", 1650)]
        srv.mm_outcomes = {"noa": ("decline", "later"),
                           "nob": ("decline", None)}
        run = Run(srv, MM)
        run.wait(lambda: "no suitable opponent" in run.text(),
                 what="no opponent left")
        time.sleep(0.4)
        names = sorted(p["path"].split("/")[3]
                       for p in srv.challenge_posts())
        check(names == ["NoA", "NoB"], "once each: %s" % names, run)
        check("declined our challenge mm000001 (later)" in run.text() or
              "declined our challenge mm000002 (later)" in run.text(),
              "reason logged", run)
        check(run.stop(hard=False) == 0, "graceful exit", run)
    finally:
        srv.close()


def test_mm_ignored_timeout_cancel():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.mm_outcomes = {"sleepy": "ignore"}
        run = Run(srv, MM + ["--mm-timeout", "0.5"])
        run.wait(lambda: srv.posts("/api/challenge/mm000001/cancel"),
                 what="cancel")
        sent = srv.challenge_posts()[0]["time"]
        cancel = srv.posts("/api/challenge/mm000001/cancel")[0]["time"]
        check(cancel - sent >= 0.45, "cancelled after timeout %.2f"
              % (cancel - sent), run)
        run.wait(lambda: "no suitable opponent" in run.text(),
                 what="cooldown after timeout")
        check(len(srv.challenge_posts()) == 1, "not re-challenged", run)
        check("not accepted within 0.5s: cancelled" in run.text(),
              "timeout logged", run)
        check(run.stop(hard=False) == 0, "exit", run)
        check(not srv.errors, "errors %s" % srv.errors, run)
    finally:
        srv.close()


def test_mm_missing_scope_disables():
    srv = _mm_srv()
    try:
        srv.scopes = {"bot:play"}
        srv.online_bots = [srv.bot_user("Partner", 1600)]
        srv.mm_outcomes = {"partner": ("accept", {})}
        g = FakeGame("inc00001", "black", end_ply=5)
        srv.challenge_games["inc00001"] = g
        run = Run(srv, MM + ["--max-total-games", "1"])
        run.wait(lambda: "Matchmaking is DISABLED" in run.text(),
                 what="disabled")
        check("challenge:write" in run.text(), "explains scope", run)
        srv.challenge_event("inc00001")
        check(run.join() == 0, "exit", run)
        check(g.status == "resign" and len(g.bot_moves) == 2,
              "incoming game played", run)
        check(len(srv.challenge_posts()) == 1, "tried once only", run)
        check(run.text().count("Matchmaking is DISABLED") == 1, "once", run)
    finally:
        srv.close()


def test_mm_no_challenge_while_playing():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.mm_outcomes = {"sleepy": "ignore"}
        g = FakeGame("busy0001", "white", opponent_delay=None, end_ply=50)
        srv.add_game(g)
        run = Run(srv, MM + ["--mm-idle", "0.3"])
        run.wait(lambda: g.bot_moves, what="first move")
        time.sleep(0.8)
        check(not srv.challenge_posts() and not
              [r for r in srv.requests if r["path"] == "/api/bot/online"],
              "no matchmaking during a game", run)
        srv.finish(g, "resign", "white")
        t_end = time.time()
        run.wait(lambda: srv.challenge_posts(), what="challenge after game")
        check(srv.challenge_posts()[0]["time"] - t_end >= 0.25,
              "waited --mm-idle after the game", run)
        check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_graceful_stop_cancels_pending():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.mm_outcomes = {"sleepy": "ignore"}
        run = Run(srv, MM)
        run.wait(lambda: "matchmaking: challenged Sleepy" in run.text(),
                 what="challenge")
        run.bot.request_stop()
        check(run.join() == 0, "exit", run)
        check(len(srv.posts("/api/challenge/mm000001/cancel")) == 1,
              "pending challenge cancelled", run)
        check(srv.out_challenges["mm000001"]["status"] == "canceled",
              "server side", run)
    finally:
        srv.close()
    # hard stop cancels as well
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.mm_outcomes = {"sleepy": "ignore"}
        run = Run(srv, MM)
        run.wait(lambda: "matchmaking: challenged Sleepy" in run.text(),
                 what="challenge")
        check(run.stop(hard=True) == 130, "hard exit", run)
        check(len(srv.posts("/api/challenge/mm000001/cancel")) == 1,
              "cancelled on hard stop", run)
    finally:
        srv.close()


def test_mm_incoming_accepted_cancels_outgoing():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.mm_outcomes = {"sleepy": "ignore"}
        g = FakeGame("inc00002", "white", end_ply=6)
        srv.challenge_games["inc00002"] = g
        run = Run(srv, MM + ["--max-total-games", "1"])
        run.wait(lambda: "matchmaking: challenged Sleepy" in run.text(),
                 what="challenge")
        srv.challenge_event("inc00002")
        check(run.join() == 0, "exit", run)
        check(len(srv.posts("/api/challenge/mm000001/cancel")) == 1,
              "outgoing cancelled", run)
        acc = srv.posts("/api/challenge/inc00002/accept")[0]["time"]
        can = srv.posts("/api/challenge/mm000001/cancel")[0]["time"]
        check(can >= acc, "cancel after accept", run)
        check(g.status == "resign" and len(g.bot_moves) == 3 and
              not srv.errors, "incoming game played", run)
        check("incoming challenge" in run.text(), "logged", run)
    finally:
        srv.close()


def test_mm_avoid_repeat():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Partner", 1600)]
        srv.mm_outcomes = {"partner": ("accept", {"end_ply": 4})}
        run = Run(srv, MM)
        run.wait(lambda: srv.games.get("mm000001") and
                 srv.games["mm000001"].status != "started",
                 what="first game")
        run.wait(lambda: "no suitable opponent" in run.text(),
                 what="no repeat")
        check(len(srv.challenge_posts()) == 1, "not challenged again", run)
        check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Partner", 1600)]
        srv.mm_outcomes = {"partner": ("accept", {"end_ply": 4})}
        run = Run(srv, MM + ["--mm-allow-repeat", "--max-total-games", "2"])
        check(run.join() == 0, "exit", run)
        check(len(srv.challenge_posts("Partner")) == 2 and
              srv.games["mm000002"].status == "resign", "two games", run)
    finally:
        srv.close()


def test_mm_block_and_rating_fallback():
    srv = FakeLichess()   # no perfs at all: 1500 +/- range
    try:
        srv.online_bots = [srv.bot_user("Blocked", 1500),
                           srv.bot_user("Strong", 1900),
                           srv.bot_user("Ok", 1750)]
        srv.mm_outcomes = {"ok": ("accept", {"end_ply": 4})}
        run = Run(srv, MM + ["--mm-block", "BLOCKED,someone",
                             "--mm-rating-range", "250",
                             "--max-total-games", "1"])
        check(run.join() == 0, "exit", run)
        check([p["path"] for p in srv.challenge_posts()] ==
              ["/api/challenge/Ok"], "only Ok", run)
        check("blocked: blocked, someone" in run.text(), "describe", run)
    finally:
        srv.close()
    srv = FakeLichess()
    try:
        srv.online_bots = [srv.bot_user("Strong", 1900)]
        run = Run(srv, MM + ["--mm-rating-range", "250"])
        run.wait(lambda: "no suitable opponent" in run.text(), what="none")
        check("no blitz rating of ours: assuming 1500" in run.text() and
              "blitz 1250-1750" in run.text(), "fallback logged", run)
        check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_rate_limited_challenge_backs_off():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Partner", 1600)]
        srv.mm_outcomes = {"partner": ("accept", {"end_ply": 4})}
        srv.rate_limit["/api/challenge/Partner"] = 1
        run = Run(srv, MM + ["--max-total-games", "1",
                             "--rate-limit-wait", "0.6"])
        check(run.join() == 0, "exit", run)
        t = [p["time"] for p in srv.challenge_posts()]
        check(len(t) == 2 and t[1] - t[0] >= 0.55, "backoff %s" % t, run)
        check("pausing matchmaking for 0.6s" in run.text(), "logged", run)
        check("; 0 challenge(s) counted in the last 24h" in run.text(),
              "a refused challenge is not counted", run)
        check("Lichess sent no ratelimit.seconds; response: "
              '{"error": "Too many requests"}' in run.text(), "body", run)
    finally:
        srv.close()


def test_parse_ratelimit():
    pr = lb.parse_ratelimit
    check(pr('{"error":"x","ratelimit":{"key":"challenge.bot.day",'
             '"seconds":3725}}') == (3725.0, "challenge.bot.day"), "full")
    check(pr('{"ratelimit":{"seconds":1.5}}') == (1.5, None), "no key")
    for bad in ('', 'nope', '[]', '{"error":"x"}', '{"ratelimit":5}',
                '{"ratelimit":{"seconds":"10"}}',
                '{"ratelimit":{"seconds":-1}}',
                '{"ratelimit":{"seconds":true}}'):
        check(pr(bad)[0] is None, "ignored %r" % bad)
    check(lb.fmt_duration(3725) == "1h 2m 5s", "h m s")
    check(lb.fmt_duration(0) == "0s" and lb.fmt_duration(120) == "2m",
          "short")
    e = lb.ApiError(429, "Too many requests", 3725.0, "challenge.bot.day")
    check(lb.fmt_ratelimit(e) == " (Lichess: limit 'challenge.bot.day' "
          "resets in 1h 2m 5s = 3725s)", lb.fmt_ratelimit(e))
    e = lb.ApiError(429, "x", body='{"error":\n "Too many requests"}')
    check(lb.fmt_ratelimit(e) == " (Lichess sent no ratelimit.seconds; "
          'response: {"error": "Too many requests"})', lb.fmt_ratelimit(e))
    check(lb.fmt_ratelimit(lb.ApiError(429, "x")).endswith("response: "
          "empty)"), "no body")


def test_mm_429_honours_ratelimit_seconds():
    """The pause is Lichess's `ratelimit.seconds`, not our own back-off,
    and both the value and the pause are printed."""
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Partner", 1600)]
        srv.mm_outcomes = {"partner": ("accept", {"end_ply": 4})}
        srv.rate_limit["/api/challenge/Partner"] = 1
        srv.rate_limit_info["/api/challenge/Partner"] = {
            "key": "challenge.bot.day", "seconds": 1.2}
        run = Run(srv, MM + ["--max-total-games", "1",
                             "--rate-limit-wait", "0.1"])
        check(run.join() == 0, "exit", run)
        t = [p["time"] for p in srv.challenge_posts()]
        check(len(t) == 2 and t[1] - t[0] >= 1.15,
              "waited ratelimit.seconds %s" % t, run)
        check("limit 'challenge.bot.day' resets in 1s = 1.2s" in run.text(),
              "printed ratelimit", run)
        check("pausing matchmaking for 1.2s" in run.text(), "pause", run)
    finally:
        srv.close()


def test_mm_429_ratelimit_bounds():
    class A:
        rate_limit_wait = 60.0
    mm = lb.Matchmaker.__new__(lb.Matchmaker)
    mm.args, mm.hits429, mm.next_attempt = A(), 0, 0.0
    with mm_consts(MM_MIN_429_PAUSE=60.0, MM_MAX_429_PAUSE=900.0):
        check(mm._pause_429(5) == 60.0, "floor")
        check(mm._pause_429(4000) == 4000.0, "beyond our own 15 min cap")
        check(mm._pause_429(10 ** 7) == lb.MM_MAX_SERVER_429_PAUSE, "cap")
        mm.hits429 = 0
        check(mm._pause_429() == 60.0 and mm._pause_429() == 120.0,
              "no ratelimit: doubling back-off as before")


def test_mm_daily_cap():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("N%d" % i, 1600) for i in range(6)]
        srv.mm_outcomes = {"n%d" % i: ("decline", "later") for i in range(6)}
        srv.answer_delay = 0.02
        with mm_consts(MM_RETRY_GAP=0.1):
            run = Run(srv, MM + ["--mm-max-per-day", "2"])
            run.wait(lambda: "--mm-max-per-day" in run.text(),
                     what="daily cap")
            time.sleep(0.5)
            check(len(srv.challenge_posts()) == 2, "capped at 2: %d" %
                  len(srv.challenge_posts()), run)
            check("2 challenge(s) sent in the last 24h" in run.text(),
                  "logged", run)
            check("[challenge mm000001; 1/2 today]" in run.text(),
                  "daily count on the challenge line", run)
            check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_daily_count_survives_restart():
    """The day's challenge times are saved: after a restart the daily cap
    still counts them; old times and another account's are ignored."""
    path = os.path.join(tempfile.mkdtemp(), "state.json")
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("N%d" % i, 1600) for i in range(6)]
        srv.mm_outcomes = {"n%d" % i: ("decline", "later") for i in range(6)}
        srv.answer_delay = 0.02
        args = MM + ["--mm-max-per-day", "3", "--mm-state-file", path]
        with mm_consts(MM_RETRY_GAP=0.1):
            run = Run(srv, args)
            run.wait(lambda: len(srv.challenge_posts()) >= 2,
                     what="2 challenges")
            check(run.stop(hard=False) == 0, "exit", run)
            n = len(srv.challenge_posts())
            with open(path) as f:
                st = json.load(f)
            check(st["user"] == srv.account["id"].lower() and
                  len(st["posted"]) == n, "saved %s" % st)
            # a time older than a day is dropped on load
            st["posted"].insert(0, time.time() - lb.MM_DAY - 5)
            with open(path, "w") as f:
                json.dump(st, f)
            run = Run(srv, args)
            run.wait(lambda: "--mm-max-per-day" in run.text(),
                     what="daily cap after restart")
            time.sleep(0.3)
            check(len(srv.challenge_posts()) == 3, "capped at 3 in all: %d"
                  % len(srv.challenge_posts()), run)
            check("%d challenge(s) sent in the last 24h restored from" % n
                  in run.text(), "restore logged", run)
            check(run.stop(hard=False) == 0, "exit", run)
            with open(path, "w") as f:
                json.dump({"user": "someone-else",
                           "posted": [time.time()] * 5}, f)
            n = len(srv.challenge_posts())
            run = Run(srv, args)
            run.wait(lambda: len(srv.challenge_posts()) > n,
                     what="other account's times ignored")
            check("restored" not in run.text(), "nothing restored", run)
            check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_429_without_reset_waits_for_the_day():
    class A:
        rate_limit_wait = 60.0
    mm = lb.Matchmaker.__new__(lb.Matchmaker)
    mm.args, mm.hits429, mm.next_attempt = A(), 0, 0.0
    now = time.time()
    with mm_consts(MM_MIN_429_PAUSE=60.0, MM_MAX_429_PAUSE=3600.0):
        # oldest challenge 20h ago: Lichess's day frees up in about 4h
        mm.posted = [now - 20 * 3600, now - 3600, now]
        p = mm._pause_429(daily=True, before=now)
        check(abs(p - 4 * 3600) < 5, "until the oldest is a day old: %g" % p)
        # just restarted (only the refused POST known): plain back-off
        mm.hits429, mm.posted = 0, [now]
        check(mm._pause_429(daily=True, before=now) == 60.0, "back-off")
        # oldest almost a day old: the back-off still applies
        mm.hits429, mm.posted = 2, [now - lb.MM_DAY + 10, now]
        check(mm._pause_429(daily=True, before=now) == 240.0, "doubling")
        mm.hits429 = 10
        check(mm._pause_429() == 3600.0, "doubling capped at 1h")


def test_mm_opponent_daily_bot_limit():
    """HTTP 400 with bot.vsBot.day: that bot is left alone until Lichess's
    reset (not just --mm-decline-cooldown), and it is not our failure."""
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Busy", 1600)]
        srv.mm_outcomes = {"busy": ("vsbot_limit", 7200)}
        with mm_consts(MM_RETRY_GAP=0.05):
            run = Run(srv, MM + ["--mm-decline-cooldown", "0"])
            run.wait(lambda: "not challenging it for" in run.text(),
                     what="opponent limit")
            run.wait(lambda: "no suitable opponent" in run.text(),
                     what="busy bot skipped")
            check(len(srv.challenge_posts()) == 1, "asked once", run)
            check("limit 'bot.vsBot.day' resets in 2h = 7200s" in
                  run.text() and "not challenging it for 2h" in run.text(),
                  "logged", run)
            check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_stop_while_accepted_plays_game():
    # the opponent accepts, the gameStart is late (event-stream latency) and
    # a graceful stop comes in between: the cancel fails, the bot must wait
    # for the game and play it instead of exiting
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Late", 1600)]
        srv.mm_outcomes = {"late": ("accept", {"end_ply": 4})}
        srv.answer_delay = 0.3
        srv.mm_start_delay = 0.6
        run = Run(srv, MM)
        run.wait(lambda: srv.out_challenges.get("mm000001", {})
                 .get("status") == "accepted", what="accepted")
        run.bot.request_stop()
        check(run.join() == 0, "exit", run)
        g = srv.games["mm000001"]
        check(g.status == "resign" and len(g.bot_moves) == 2 and
              not srv.errors, "game played, not abandoned %s %s"
              % (g.status, srv.errors), run)
        t = run.text()
        check("may just have been accepted" in t and
              "Late accepted our challenge" in t, "logged", run)
    finally:
        srv.close()


def test_mm_lost_create_response_adopted():
    # the challenge is created but the POST gets no answer: no second
    # challenge while it may be open; its echo is adopted and cancelled
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Lost", 1600)]
        srv.mm_outcomes = {"lost": "ignore", "other": "ignore"}
        srv.mm_drop_create = {"lost"}
        run = Run(srv, MM + ["--mm-timeout", "0.5"])
        run.wait(lambda: srv.challenge_posts(), what="first challenge")
        srv.online_bots.append(srv.bot_user("Other", 1600))
        run.wait(lambda: len(srv.challenge_posts()) >= 2,
                 what="second challenge")
        posts = srv.challenge_posts()
        check(posts[0]["path"].endswith("/Lost") and
              posts[1]["path"].endswith("/Other"),
              "never re-challenged Lost: %s" % [p["path"] for p in posts],
              run)
        cancels = srv.posts("/api/challenge/mm000001/cancel")
        check(cancels and cancels[0]["time"] < posts[1]["time"] and
              srv.out_challenges["mm000001"]["status"] == "canceled",
              "orphan cancelled before the next challenge", run)
        # Adopted either way, depending on whether the echoed challenge
        # event arrives before or after the failed POST returns.
        check("found our challenge mm000001" in run.text() or
              "found it on the event stream (mm000001)" in run.text(),
              "adopted", run)
        run.bot.request_stop()
        check(run.join() == 0, "exit", run)
        check(all(c["status"] != "created"
                  for c in srv.out_challenges.values()),
              "nothing left open %s" % srv.out_challenges, run)
    finally:
        srv.close()


def test_mm_declined_incoming_do_not_reset_idle():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.mm_outcomes = {"sleepy": "ignore"}
        run = Run(srv, MM + ["--mm-idle", "1.0"])
        t0 = time.time()
        i = 0
        while time.time() - t0 < 3 and not srv.challenge_posts():
            i += 1
            srv.challenge_event("v%07d" % i, variant="chess960")
            time.sleep(0.3)
        check(srv.challenge_posts(), "challenged despite %d declined "
              "incoming challenges" % i, run)
        check(srv.posts("/api/challenge/v0000001/decline"), "declined", run)
        check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_online_stall_bounded():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        srv.online_stall = 1.5   # keep-alive lines only
        with mm_consts(MM_FETCH_TIMEOUT=0.5):
            run = Run(srv, MM)
            run.wait(lambda: "cannot fetch online bots" in run.text(),
                     what="fetch deadline")
            check("took too long" in run.text(), "deadline logged", run)
            run.wait(lambda: len([r for r in srv.requests if r["path"] ==
                                  "/api/bot/online"]) >= 2, what="refetch")
            t = time.time()
            run.bot.request_stop()
            check(run.join() == 0, "exit", run)
            check(time.time() - t < 1.5, "stop not held up by the fetch "
                  "(%.2fs)" % (time.time() - t), run)
        check(not srv.challenge_posts(), "no challenge", run)
    finally:
        srv.close()


def test_mm_floors_and_request_rate():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Sleepy", 1600)]
        with mm_consts(**REAL_MM):
            run = Run(srv, ["--matchmaking", "--mm-idle", "0",
                            "--mm-timeout", "0"])
            run.wait(lambda: "waiting for challenges" in run.text(),
                     what="start")
            time.sleep(0.8)
            check(run.stop(hard=False) == 0, "exit", run)
        t = run.text()
        check("--mm-idle 0 raised to 10 s" in t and
              "--mm-timeout 0 raised to 15 s" in t, "clamped", run)
        check(not [r for r in srv.requests
                   if r["path"] == "/api/bot/online"], "idle floor", run)
    finally:
        srv.close()
    # nothing to challenge, --mm-idle 0: the retry gap still applies
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Strong", 2900)]
        with mm_consts(MM_RETRY_GAP=0.5):
            run = Run(srv, MM + ["--mm-idle", "0"])
            time.sleep(1.6)
            n = len([r for r in srv.requests
                     if r["path"] == "/api/bot/online"])
            check(1 <= n <= 4, "%d fetches in 1.6s" % n, run)
            check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_cancel_429_keeps_one_challenge():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("S1", 1600), srv.bot_user("S2", 1600)]
        srv.mm_outcomes = {"s1": "ignore", "s2": "ignore"}
        srv.rate_limit["/api/challenge/mm000001/cancel"] = 1
        run = Run(srv, MM + ["--mm-timeout", "0.3", "--rate-limit-wait",
                             "0.6"])
        run.wait(lambda: len(srv.challenge_posts()) >= 2, timeout=10,
                 what="second challenge")
        cancels = srv.posts("/api/challenge/mm000001/cancel")
        second = srv.challenge_posts()[1]["time"]
        check(len(cancels) == 2 and cancels[1]["time"] - cancels[0]["time"]
              >= 0.55, "cancel retried after the 429 pause", run)
        check(cancels[1]["time"] < second and
              second - cancels[0]["time"] >= 0.55,
              "no new challenge while the first was open", run)
        check(run.stop(hard=False) == 0, "exit", run)
        check(all(c["status"] != "created"
                  for c in srv.out_challenges.values()),
              "nothing left open %s" % srv.out_challenges, run)
    finally:
        srv.close()


def test_mm_lichess_clock_validation():
    ok, bad = lb.matchmaking_tcs(_args("--mm-tc", "1.2+0,3+2,3+61,200+0"),
                                 lb.Policy(_args("--max-base", "20000")))
    check(ok == [(180, 2)] and len(bad) == 3 and
          all(r.startswith("Lichess") for _, r in bad), "%s %s" % (ok, bad))
    check(lb.lichess_clock_ok(90, 0) and lb.lichess_clock_ok(15, 1) and
          not lb.lichess_clock_ok(72, 0) and lb.lichess_clock_ok(10800, 60),
          "clock rule")
    srv = _mm_srv()
    try:
        run = Run(srv, ["--matchmaking", "--mm-tc", "1.2+0"])
        check(run.join() == 2 and "refusing to start" in run.text() and
              "Lichess only accepts" in run.text(), "refused", run)
    finally:
        srv.close()
    # rejected at run time anyway: the time control is dropped, not the bot
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("A", 1600), srv.bot_user("B", 1600)]
        srv.mm_outcomes = {"a": "ignore", "b": "ignore"}
        srv.bad_clock_limits = {180, 300}
        run = Run(srv, MM[:-1] + ["3+2,5+3"])
        run.wait(lambda: "matchmaking is DISABLED" in run.text(),
                 what="disabled")
        time.sleep(0.3)
        lims = sorted(p["form"]["clock.limit"] for p in srv.challenge_posts())
        check(lims == ["180", "300"], "each tc tried once: %s" % lims, run)
        check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_backoff_and_hourly_cap():
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("N%d" % i, 1600) for i in range(6)]
        srv.mm_outcomes = {"n%d" % i: ("decline", "later") for i in range(6)}
        srv.answer_delay = 0.02
        with mm_consts(MM_RETRY_GAP=0.3, MM_MAX_GAP=5.0):
            run = Run(srv, MM + ["--mm-max-per-hour", "3"])
            run.wait(lambda: "--mm-max-per-hour" in run.text(),
                     what="hourly cap")
            time.sleep(0.3)
            t = [p["time"] for p in srv.challenge_posts()]
            check(len(t) == 3, "capped at 3: %d" % len(t), run)
            gaps = [round(b - a, 2) for a, b in zip(t, t[1:])]
            # declines: a fixed gap (no doubling) — a "no" from one bot
            # says nothing about the next
            check(all(0.3 <= g < 0.55 for g in gaps),
                  "fixed gap after declines: %s" % gaps, run)
            check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


def test_mm_backoff_doubles_on_timeouts():
    """Unanswered challenges (timeouts) still back off 1x, 2x, 4x."""
    srv = _mm_srv()
    try:
        srv.online_bots = [srv.bot_user("Q%d" % i, 1600) for i in range(6)]
        srv.mm_outcomes = {"q%d" % i: "ignore" for i in range(6)}
        with mm_consts(MM_RETRY_GAP=0.3, MM_MAX_GAP=5.0, MM_MIN_TIMEOUT=0.0):
            run = Run(srv, MM + ["--mm-timeout", "0.1"])
            run.wait(lambda: len(srv.challenge_posts()) >= 3,
                     what="three challenges", timeout=20)
            t = [p["time"] for p in srv.challenge_posts()][:3]
            gaps = [round(b - a, 2) for a, b in zip(t, t[1:])]
            # gap = timeout (0.1) + back-off (0.3, then 0.6)
            check(gaps[0] >= 0.35 and gaps[1] >= 0.65 and
                  gaps[1] - gaps[0] >= 0.2,
                  "back-off doubles on timeouts: %s" % gaps, run)
            check(run.stop(hard=False) == 0, "exit", run)
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# opening book (--book) against tests_support/fake_explorer.py

def _alt_book(games=500):
    """Explorer answer: the LAST legal move (the fake engine and the fake
    opponent play the first), so book moves are recognisable."""
    def responder(db, moves):
        legal = legal_moves("startpos", moves)
        return [(legal[-1], games)] if legal else []
    return responder


def _book_args(ex, *extra):
    return ["--book", "masters", "--explorer-server", ex.url] + list(extra)


def _bot_plies(game):
    """[(ply, move)] of the bot's moves."""
    first = 0 if game.bot_color == "white" else 1
    return [(p, game.moves[p]) for p in range(first, len(game.moves), 2)]


def _is_book_move(game, ply):
    legal = legal_moves("startpos", game.moves[:ply])
    return game.moves[ply] == legal[-1] and legal[-1] != legal[0]


def test_book_white_and_black_then_engine():
    for color, end in (("white", 12), ("black", 11)):
        ex = FakeExplorer(_alt_book())
        try:
            g = FakeGame("book" + color[0] + "001", color, end_ply=end)
            srv, run, code = _play(g, _book_args(ex, "--book-max-ply", "6"))
            _check_clean_game(srv, run, g, code, 6 if color == "white"
                              else 5)
            for p, _ in _bot_plies(g):
                check(_is_book_move(g, p) == (p < 6), "%s ply %d: %s"
                      % (color, p, g.moves), run)
            book_plies = [p for p, _ in _bot_plies(g) if p < 6]
            check(ex.plays() == [",".join(g.moves[:p]) for p in book_plies],
                  "explorer queries %s" % ex.plays(), run)
            check(all(r["db"] == "masters" and r["auth"] is None and
                      r["query"].get("topGames") == "0"
                      for r in ex.requests), "anonymous masters queries",
                  run)
            t = run.text()
            check(t.count("  book: ") == 3 and "masters, 500 games, weighted"
                  in t and t.count("depth 1") == len(_bot_plies(g)) - 3,
                  "book/engine log lines", run)
            check("ply limit 6" in t, "left at the ply limit", run)
        finally:
            ex.close()


def test_book_lichess_db_params():
    ex = FakeExplorer(_alt_book())
    try:
        g = FakeGame("bookl001", "white", end_ply=4)
        srv, run, code = _play(g, ["--book", "lichess", "--explorer-server",
                                   ex.url, "--book-speeds", "rapid,blitz",
                                   "--book-ratings", "2200"])
        _check_clean_game(srv, run, g, code, 2)
        q = ex.requests[0]["query"]
        check(ex.requests[0]["db"] == "lichess" and q["speeds"] ==
              "rapid,blitz" and q["ratings"] == "2200" and
              q["variant"] == "standard" and q["recentGames"] == "0",
              "lichess query %s" % q, run)
        check(_is_book_move(g, 0) and _is_book_move(g, 2), "book moves",
              run)
    finally:
        ex.close()


def test_book_min_games_leaves_book():
    ex = FakeExplorer(_alt_book(games=10))
    try:
        g = FakeGame("bookm001", "white", end_ply=8)
        srv, run, code = _play(g, _book_args(ex))
        _check_clean_game(srv, run, g, code, 4)
        check(len(ex.requests) == 1, "one query, then out of book: %s"
              % ex.plays(), run)
        check(not any(_is_book_move(g, p) for p, _ in _bot_plies(g)),
              "engine moves only", run)
        check("no explorer move with at least 50 games" in run.text(),
              "log", run)
    finally:
        ex.close()
    # the threshold is a flag
    ex = FakeExplorer(_alt_book(games=10))
    try:
        g = FakeGame("bookm002", "white", end_ply=4)
        srv, run, code = _play(g, _book_args(ex, "--book-min-games", "10"))
        _check_clean_game(srv, run, g, code, 2)
        check(_is_book_move(g, 0), "10 games are enough now", run)
    finally:
        ex.close()


def test_book_pick_weighted_and_best():
    import random
    e = FakeExplorer.entry
    data = {"moves": [e("d2d4", 300), e("e2e4", 600), e("c2c4", 100),
                      e("g1f3", 5), {"uci": 7}, "junk",
                      {"uci": "b2b3", "white": "x"}]}
    cands = lb.book_candidates(data, 50)
    check(cands == [("e2e4", 600), ("d2d4", 300), ("c2c4", 100)],
          "candidates %s" % cands)
    check(lb.book_candidates({}, 50) == [] and
          lb.pick_book_move([], "best", random.Random(1)) is None, "empty")
    check(lb.pick_book_move(cands, "best", random.Random(1)) ==
          ("e2e4", 600), "best = most played")
    counts = {}
    rng = random.Random(7)
    for _ in range(4000):
        m = lb.pick_book_move(cands, "weighted", rng)[0]
        counts[m] = counts.get(m, 0) + 1
    for m, want in (("e2e4", 0.6), ("d2d4", 0.3), ("c2c4", 0.1)):
        check(abs(counts[m] / 4000.0 - want) < 0.04, "weighted %s" % counts)
    seq = [lb.pick_book_move(cands, "weighted", random.Random(3))
           for _ in range(2)]
    check(seq[0] == seq[1], "seeded rng is deterministic")
    # integration: --book-pick best plays the most played move
    ex = FakeExplorer(lambda db, moves: [
        (m, 100 + i) for i, m in enumerate(legal_moves("startpos", moves))])
    try:
        g = FakeGame("bookp001", "white", end_ply=4)
        srv, run, code = _play(g, _book_args(ex, "--book-pick", "best"))
        _check_clean_game(srv, run, g, code, 2)
        check(_is_book_move(g, 0) and _is_book_move(g, 2) and
              "best)" in run.text(), "best pick", run)
    finally:
        ex.close()


def test_book_timeout_and_errors_fall_back():
    ex = FakeExplorer(_alt_book())
    ex.delay = 0.6
    try:
        g = FakeGame("bookt001", "white", end_ply=12)
        t = time.time()
        srv, run, code = _play(g, _book_args(ex, "--book-timeout", "0.2"))
        _check_clean_game(srv, run, g, code, 6)
        check(len(ex.requests) == 3, "3 lookups, then out of the book: %s"
              % ex.plays(), run)
        check(not any(_is_book_move(g, p) for p, _ in _bot_plies(g)),
              "engine moves", run)
        check("3 failed lookups in a row" in run.text(), "log", run)
        check(time.time() - t < 10, "timeouts bounded", run)
    finally:
        ex.close()
    # one malformed answer: engine for that move, then the book again
    ex = FakeExplorer(_alt_book())
    ex.malformed = 1
    try:
        g = FakeGame("booke001", "white", end_ply=6)
        srv, run, code = _play(g, _book_args(ex))
        _check_clean_game(srv, run, g, code, 3)
        check([_is_book_move(g, p) for p, _ in _bot_plies(g)] ==
              [False, True, True], "engine, book, book: %s" % g.moves, run)
        check("malformed JSON" in run.text(), "log", run)
    finally:
        ex.close()


def test_book_rate_limit_backoff():
    ex = FakeExplorer(_alt_book())
    ex.rate_limit = 1
    try:
        g = FakeGame("bookr001", "white", end_ply=10)
        srv, run, code = _play(g, _book_args(ex))   # default 60 s pause
        _check_clean_game(srv, run, g, code, 5)
        check(len(ex.requests) == 1, "no lookups during the back-off: %s"
              % ex.plays(), run)
        check("rate limit (HTTP 429)" in run.text(), "log", run)
    finally:
        ex.close()
    ex = FakeExplorer(_alt_book())
    ex.rate_limit = 1
    try:
        g = FakeGame("bookr002", "white", end_ply=14, opponent_delay=0.15)
        with mm_consts(BOOK_MIN_429_PAUSE=0.0):
            srv, run, code = _play(g, _book_args(
                ex, "--book-rate-limit-wait", "0.4"))
        _check_clean_game(srv, run, g, code, 7)
        times = [r["time"] for r in ex.requests]
        check(len(times) >= 2 and times[1] - times[0] >= 0.4,
              "resumed after the pause: %s" % times, run)
        flags = [_is_book_move(g, p) for p, _ in _bot_plies(g)]
        check(not flags[0] and any(flags), "engine first, book later: %s"
              % flags, run)
    finally:
        ex.close()


def test_book_rate_limit_floor():
    # the hidden test flag cannot shorten the 60 s back-off
    ex = FakeExplorer(_alt_book())
    ex.rate_limit = 1
    try:
        g = FakeGame("bookr003", "white", end_ply=8, opponent_delay=0.1)
        srv, run, code = _play(g, _book_args(
            ex, "--book-rate-limit-wait", "0"))
        _check_clean_game(srv, run, g, code, 4)
        check(len(ex.requests) == 1, "still paused: %s" % ex.plays(), run)
        check("no book lookups for 60s" in run.text(), "log", run)
    finally:
        ex.close()


def test_book_login_retries_with_token_and_remembers():
    for use_403 in (False, True):
        srv = FakeLichess()
        ex = FakeExplorer(_alt_book(), require_token=srv.token)
        ex.auth_403 = use_403
        try:
            g = FakeGame("booka%03d" % use_403, "white", end_ply=8)
            srv, run, code = _play(g, _book_args(ex), srv=srv)
            _check_clean_game(srv, run, g, code, 4)
            auths = [r["auth"] for r in ex.requests]
            check(auths == [None] + ["Bearer " + srv.token] * 4,
                  "one anonymous try, then always the token (%d)"
                  % len(auths), run)
            check(all(_is_book_move(g, p) for p, _ in _bot_plies(g)),
                  "book moves", run)
            check("requires a login" in run.text(), "log", run)
        finally:
            ex.close()


def test_book_token_only_to_allowed_hosts():
    ok = ("https://explorer.lichess.ovh", "https://explorer.lichess.ovh/",
          "https://EXPLORER.lichess.ovh:443", "http://127.0.0.1:8080",
          "http://localhost:9", "https://localhost")
    bad = ("http://explorer.lichess.ovh", "https://explorer.lichess.ovh:8443",
           "https://explorer.lichess.ovh.evil.example", "https://evil.example",
           "https://lichess.org", "https://user@explorer.lichess.ovh",
           "https://explorer.lichess.ovh:x", "ftp://localhost",
           "http://127.0.0.2:80")
    for u in ok:
        check(lb.explorer_token_allowed(u), "allowed " + u)
    for u in bad:
        check(not lb.explorer_token_allowed(u), "refused " + u)
    token = "lip_SECRET_explorer_123"
    # an explorer that wants a login on a host the token may not go to
    try:
        ex = FakeExplorer(_alt_book(), require_token=token, host="127.0.0.2")
    except OSError:
        ex = None   # no 127.0.0.2 on this system: unit checks only
    if ex:
        out = io.StringIO()
        try:
            e = lb.Explorer(ex.url, token, lb.Log(out, secrets=[token]))
            for _ in range(2):
                try:
                    e.lookup(lb.Explorer.path_for("masters", []))
                    raise AssertionError("lookup succeeded")
                except lb.BookUnavailable as err:
                    check(err.kind == "disabled", "disabled: %s" % err)
            check([r["auth"] for r in ex.requests] == [None],
                  "token not sent: %s" % len(ex.requests))
            check("disabled for this session" in out.getvalue() and
                  token not in out.getvalue(), out.getvalue())
        finally:
            ex.close()
    # redirects are refused: the token never follows one
    other = FakeExplorer(_alt_book())
    red = FakeExplorer(_alt_book())
    red.redirect_to = other.url + "/masters?play="
    out = io.StringIO()
    try:
        e = lb.Explorer(red.url, token, lb.Log(out, secrets=[token]))
        e.use_token = True
        try:
            e.lookup(lb.Explorer.path_for("masters", []))
            raise AssertionError("redirect followed")
        except lb.BookUnavailable as err:
            check(err.kind == "error" and "redirect" in str(err), str(err))
        check(other.requests == [], "nothing reached the redirect target")
        check(token not in out.getvalue(), "token logged")
    finally:
        other.close()
        red.close()
    # in a real game against a non-allowed explorer: engine plays, no token
    srv = FakeLichess()
    ex = FakeExplorer(_alt_book(), require_token=srv.token)
    try:
        g = FakeGame("bookx001", "white", end_ply=6)
        real = lb.explorer_token_allowed
        lb.explorer_token_allowed = lambda url: False   # pretend: not ours
        try:
            srv, run, code = _play(g, _book_args(ex), srv=srv)
        finally:
            lb.explorer_token_allowed = real
        _check_clean_game(srv, run, g, code, 3)
        check([r["auth"] for r in ex.requests] == [None],
              "one anonymous request only: %s" % len(ex.requests), run)
        check("leaving the opening book" in run.text(), "log", run)
    finally:
        ex.close()


def test_book_skipped_from_position_and_low_clock():
    ex = FakeExplorer(_alt_book())
    try:
        fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 45"
        g = FakeGame("bookf001", "white", initial_fen=fen, end_ply=4)
        srv, run, code = _play(g, _book_args(ex))
        _check_clean_game(srv, run, g, code, 2)
        check(ex.requests == [], "no lookups for fromPosition", run)
        g = FakeGame("bookc001", "white", end_ply=6, clock=(15000, 0))
        srv, run, code = _play(g, _book_args(ex))
        _check_clean_game(srv, run, g, code, 3)
        check(ex.requests == [], "no lookups with 15 s on the clock", run)
        check("clock below 20s" in run.text(), "log", run)
    finally:
        ex.close()


def test_book_illegal_move_ignored():
    ex = FakeExplorer(lambda db, moves: [("e2e5", 900)])
    try:
        g = FakeGame("booki001", "white", end_ply=10)
        srv, run, code = _play(g, _book_args(ex))
        _check_clean_game(srv, run, g, code, 5)   # no illegal POST
        check(len(ex.requests) == 3 and "is not legal here" in run.text(),
              "illegal book move ignored 3 times, then out", run)
    finally:
        ex.close()
    # king-takes-rook castling from the explorer is normalised
    b = lb.MiniBoard()
    for m in "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6".split():
        b.push(m)
    check(b.normalize("e1h1") == "e1g1" and "e1g1" in b.legal_moves() and
          b.normalize("e2e4") == "e2e4", "normalize")


def test_book_cache_across_games():
    ex = FakeExplorer(_alt_book())
    srv = FakeLichess()
    try:
        g1 = FakeGame("bookh001", "white", end_ply=8)
        g2 = FakeGame("bookh002", "white", end_ply=8)
        srv.add_game(g1)
        run = Run(srv, ["--max-total-games", "2"] + _book_args(
            ex, "--book-max-ply", "6"))
        run.wait(lambda: g1.status != "started", what="game 1")
        srv.add_game(g2)
        code = run.join(20)
        check(code == 0 and not srv.errors, "clean %s" % srv.errors, run)
        check(g1.moves == g2.moves, "same game twice", run)
        check(len(ex.requests) == 3 and run.bot.book.cache_hits == 3,
              "second game from the cache: %d requests, %d hits"
              % (len(ex.requests), run.bot.book.cache_hits), run)
        check(run.text().count("  book: ") == 6, "6 book moves", run)
    finally:
        ex.close()
        srv.close()


def test_book_draw_offer_declined():
    ex = FakeExplorer(_alt_book())
    try:
        # these settings would accept any draw with a known score
        g = FakeGame("bookd001", "white", end_ply=8, draw_offer_at=2)
        srv, run, code = _play(g, _book_args(
            ex, "--draw-after-move", "0", "--draw-accept-cp", "100000"),
            engine="--score 0")
        _check_clean_game(srv, run, g, code, 4)
        check(len(srv.posts("/api/bot/game/bookd001/draw/no")) == 1 and
              not srv.posts("/api/bot/game/bookd001/draw/yes"),
              "declined while in book", run)
        check("our last score ?" in run.text(), "unknown score logged", run)
    finally:
        ex.close()


def test_book_non_finite_counts():
    # json.loads turns Infinity / 1e999 into float('inf'): such entries
    # are skipped (no OverflowError, no resignation)
    data = json.loads('{"moves": [{"uci": "e2e4", "white": 1e999, '
                      '"draws": 0, "black": 0}, {"uci": "d2d4", "white": '
                      'Infinity, "draws": 1, "black": 1}, {"uci": "c2c4", '
                      '"white": true, "draws": 100, "black": 2.5}, '
                      '{"uci": "g1f3", "white": 40, "draws": 30, '
                      '"black": 30}]}')
    got = lb.book_candidates(data, 1)
    check(got == [("g1f3", 100)], "candidates %s" % got)
    bad = {"white": 1, "draws": 1, "black": 1, "moves": [
        {"uci": "e2e4", "white": float("inf"), "draws": 0, "black": 0}]}
    ex = FakeExplorer(lambda db, moves: bad)
    try:
        g = FakeGame("binf0001", "white", end_ply=6)
        srv, run, code = _play(g, _book_args(ex, "--book-min-games", "1"))
        _check_clean_game(srv, run, g, code, 3)
        check("internal error" not in run.text() and
              "resigning" not in run.text() and
              "Zimua won" in run.text(), "no resignation", run)
        check(not any(_is_book_move(g, p) for p, _ in _bot_plies(g)),
              "engine moves", run)
        check("no explorer move with at least 1 games" in run.text(),
              "left the book", run)
    finally:
        ex.close()


def test_book_lookup_deadline():
    # a server that keeps the connection busy (one header line / body byte
    # at a time) costs at most --book-timeout per move, not the whole
    # trickle
    for mode in ("trickle_headers", "trickle_body"):
        ex = FakeExplorer(_alt_book())
        setattr(ex, mode, 0.1)
        try:
            g = FakeGame("bookd%s" % mode[8], "white", end_ply=8)
            t = time.time()
            srv, run, code = _play(g, _book_args(ex, "--book-timeout",
                                                 "0.3"))
            took = time.time() - t
            _check_clean_game(srv, run, g, code, 4)
            check(len(ex.requests) == 3, "%s: 3 lookups, then out of the "
                  "book: %s" % (mode, ex.plays()), run)
            check(not any(_is_book_move(g, p) for p, _ in _bot_plies(g)),
                  "engine moves", run)
            check("no answer within 0.3s" in run.text() and
                  "3 failed lookups in a row" in run.text(), "log", run)
            check(took < 3.5, "%s: game took %.1fs" % (mode, took), run)
        finally:
            ex.close()
    # the login retry shares the deadline with the anonymous attempt
    srv = FakeLichess()
    ex = FakeExplorer(_alt_book(), require_token=srv.token)
    ex.delay = 0.6
    try:
        # (the opponent waits until the late answer to the first lookup
        # has arrived and the token decision is made)
        g = FakeGame("bookd003", "white", end_ply=6, opponent_delay=0.6)
        srv, run, code = _play(g, _book_args(ex, "--book-timeout", "0.9"),
                               srv=srv)
        _check_clean_game(srv, run, g, code, 3)
        flags = [_is_book_move(g, p) for p, _ in _bot_plies(g)]
        check(flags == [False, True, True], "engine (anonymous try + retry "
              "too slow), then book with the token: %s" % flags, run)
        check(run.text().count("no answer within 0.9s") == 1, "log", run)
    finally:
        ex.close()


def test_book_args_validation():
    srv = FakeLichess()
    try:
        for bad in (["--book-speeds", "blitz,hyper"],
                    ["--book-ratings", "2100"],
                    ["--explorer-server", "http://explorer.example"],
                    ["--book-timeout", "0"], ["--book-max-ply", "-1"]):
            run = Run(srv, ["--book", "masters"] + bad)
            check(run.join() == 2 and "error:" in run.text(),
                  "rejected %s" % bad, run)
        check(not srv.requests, "nothing sent")
    finally:
        srv.close()


def test_miniboard_legal_moves():
    import random
    rng = random.Random(11)
    fens = ["startpos",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq "
            "- 0 1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"]
    for i in range(6):
        fen = fens[i % len(fens)]
        b = lb.MiniBoard(lb.START_FEN if fen == "startpos" else fen)
        moves = []
        for _ in range(40):
            want = sorted(legal_moves(fen, moves))
            got = sorted(b.legal_moves())
            check(want == got, "%s %s: %s" % (fen, moves,
                                              set(want) ^ set(got)))
            if not want:
                break
            m = rng.choice(want)
            moves.append(m)
            b.push(m)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


def main():
    # optional arguments: run only the tests whose name contains one
    only = sys.argv[1:]
    tests = [t for t in TESTS
             if not only or any(o in t.__name__ for o in only)]
    t0 = time.time()
    print("lichess_bot tests (move referee: %s)" % BACKEND)
    failed = 0
    for fn in tests:
        t = time.time()
        try:
            fn()
            print("  ok    %-40s %.2fs" % (fn.__name__, time.time() - t))
        except Exception:
            failed += 1
            print("  FAIL  %s" % fn.__name__)
            traceback.print_exc()
    print("%d/%d passed in %.1fs" % (len(tests) - failed, len(tests),
                                     time.time() - t0))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
