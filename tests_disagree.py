#!/usr/bin/env python3
"""Tests for disagree.py's pure helpers (no Stockfish, no search).

    .venv/bin/python tests_disagree.py
"""

import unittest

import chess

import disagree as d


class Helpers(unittest.TestCase):
    def test_blocked_pawns(self):
        self.assertEqual(d.blocked_pawns(chess.Board()), 0)
        # French Advance chain: d4/d5 and e5/e6 locked head-on.
        b = chess.Board("rnbqkbnr/pp3ppp/4p3/2ppP3/3P4/8/PPP2PPP/RNBQKBNR "
                        "w KQkq - 0 4")
        self.assertEqual(d.blocked_pawns(b), 2)
        # A pawn on the 8th rank cannot exist, but shifting must not wrap.
        b = chess.Board("4k3/8/8/8/8/8/P7/4K3 w - - 0 1")
        self.assertEqual(d.blocked_pawns(b), 0)

    def test_tags(self):
        b = chess.Board("4k3/8/3p4/2pPp3/2P1P3/8/8/4K3 w - - 0 1")
        tags = d.position_tags(b, "e1d2", "endgame")
        self.assertEqual(tags, ["endgame", "closed", "quiet"])
        b = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
        self.assertNotIn("quiet", d.position_tags(b, "e4d5", "endgame"))

    def test_result_for(self):
        self.assertEqual(d.result_for("1-0", chess.WHITE), "win")
        self.assertEqual(d.result_for("1-0", chess.BLACK), "loss")
        self.assertEqual(d.result_for("0-1", chess.BLACK), "win")
        self.assertEqual(d.result_for("1/2-1/2", chess.BLACK), "draw")
        self.assertIsNone(d.result_for("*", chess.WHITE))

    def test_split_is_stable_and_balanced(self):
        a = d.game_split(["e2e4", "e7e5"], 0.5)
        self.assertEqual(a, d.game_split(["e2e4", "e7e5"], 0.5))
        self.assertEqual(d.game_split(["e2e4"], 1.0), "test")
        self.assertEqual(d.game_split(["e2e4"], 0.0), "train")
        n = sum(d.game_split([str(i)], 0.5) == "test" for i in range(2000))
        self.assertTrue(900 < n < 1100, n)

    def test_zimua_score(self):
        M, B = 100000, 99000
        self.assertEqual(d.zimua_score(37, M, B), (37, None))
        self.assertEqual(d.zimua_score(M - 1, M, B), (None, 1))
        self.assertEqual(d.zimua_score(M - 5, M, B), (None, 3))
        self.assertEqual(d.zimua_score(-(M - 2), M, B), (None, -1))

    def test_win_scale(self):
        self.assertAlmostEqual(d.win((0, None)), 50.0)
        # Zimua +75 at scale 0.75 is Stockfish +100.
        self.assertAlmostEqual(d.win((75, None), 0.75), d.win((100, None)))
        self.assertEqual(d.win((None, 3)), 100.0)
        self.assertEqual(d.win((None, -2)), 0.0)

    def test_kind(self):
        self.assertEqual(d.kind_of(12, 0, 10), "eval")
        self.assertEqual(d.kind_of(-12, 0, 10), "eval")
        self.assertEqual(d.kind_of(3, 15, 10), "search")
        self.assertEqual(d.kind_of(11, 15, 10), "both")
        self.assertIsNone(d.kind_of(9, None, 10))

    def test_runs_and_onsets(self):
        W, B = chess.WHITE, chess.BLACK

        def p(ply, side, gap, loss=0.0):
            return {"ply": ply, "side": side, "gap": gap, "move_loss": loss}
        fl = [p(10, B, 11), p(12, B, 15), p(14, B, 30), p(40, B, 12),
              p(11, W, 20), p(60, B, -13, 25)]
        runs = d.find_runs(fl, 8)
        self.assertEqual([[x["ply"] for x in r] for r in runs],
                         [[10, 12, 14], [11], [40], [60]])
        onsets = d.pick_onsets(runs, 2)
        # Worst two runs (30 and 25), reported at their onsets, ply order.
        self.assertEqual([(o["ply"], o["run_len"], o["run_max"])
                          for o in onsets], [(10, 3, 30), (60, 1, 25)])
        self.assertEqual(len(d.pick_onsets(runs, 0)), 4)

    def test_help_renders(self):
        # Formats every help string; a stray "%" crashes argparse (at
        # startup on Python 3.14+, only for --help before that).
        import contextlib
        import io
        for cmd in ("build", "score"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), \
                    self.assertRaises(SystemExit) as cm:
                d.main([cmd, "--help"])
            self.assertEqual(cm.exception.code, 0)
            self.assertIn("win%", out.getvalue())


if __name__ == "__main__":
    unittest.main()
