#!/usr/bin/env python3
"""Freeze the current main.py as an immutable engine version.

Usage:  python snapshot.py 1.1 [--net PATH | --no-net]

Creates versions/zimua-1.1.py — an exact copy of main.py with its VERSION
constant stamped to "1.1" so it identifies itself correctly over UCI.

NNUE: the network main.py currently loads by default (nnue/zimua.nnue, or
PATH given with --net) is copied to versions/zimua-1.1.nnue and the copy's
DEFAULT_EVALFILE constant is rewritten to "zimua-1.1.nnue", which the
frozen engine resolves next to itself.  The snapshot is therefore
self-contained: retraining nnue/zimua.nnue later does not change it.  With
no network available (or --no-net) DEFAULT_EVALFILE becomes "" and the
snapshot always uses the hand-crafted eval unless EvalFile is set.

Frozen versions are never edited; they exist as fixed baselines for
match testing (see match.py).
"""

import os
import re
import shutil
import stat
import sys


WRAPPER = """#!/bin/sh
# Zimua %(version)s UCI engine. Prefers PyPy (~3x faster search); falls back to
# system Python. Paths resolve relative to this script so it is portable.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ENGINE="$DIR/zimua-%(version)s.py"
PYPY=$(command -v pypy3 2>/dev/null)
[ -z "$PYPY" ] && [ -x /opt/homebrew/bin/pypy3 ] && PYPY=/opt/homebrew/bin/pypy3
if [ -n "$PYPY" ]; then
    exec "$PYPY" "$ENGINE"
fi
exec python3 "$ENGINE"
"""


def find_default_net(root, code):
    """Path of the net main.py would load by default, or None."""
    m = re.search(r'^DEFAULT_EVALFILE = "([^"]*)"$', code, flags=re.M)
    if not m or not m.group(1):
        return None
    for cand in (os.path.join(root, m.group(1)),
                 os.path.join(root, "nnue", m.group(1))):
        if os.path.isfile(cand):
            return cand
    return None


def main():
    args = sys.argv[1:]
    net_arg, no_net = None, False
    if "--no-net" in args:
        no_net = True
        args.remove("--no-net")
    if "--net" in args:
        i = args.index("--net")
        if i + 1 >= len(args):
            sys.exit("error: --net needs a path")
        net_arg = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1 or (no_net and net_arg):
        print(__doc__)
        sys.exit(1)
    version = args[0]
    if not re.fullmatch(r"[0-9A-Za-z.\-]+", version):
        sys.exit("error: version must be alphanumeric/dots/dashes, "
                 "e.g. 1.1 or 1.2-e1")

    root = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(root, "main.py")
    dst_dir = os.path.join(root, "versions")
    dst = os.path.join(dst_dir, "zimua-%s.py" % version)

    if os.path.exists(dst):
        sys.exit("error: %s already exists; frozen versions are immutable. "
                 "Pick a new version number." % os.path.relpath(dst, root))

    with open(src) as f:
        code = f.read()
    stamped, n = re.subn(r'^VERSION = "[^"]*"$',
                         'VERSION = "%s"' % version, code,
                         count=1, flags=re.M)
    if n != 1:
        sys.exit("error: could not find the VERSION constant in main.py")

    # -- network ------------------------------------------------------------
    net_src = None
    if not no_net:
        net_src = net_arg if net_arg else find_default_net(root, code)
        if net_arg and not os.path.isfile(net_arg):
            sys.exit("error: --net %s does not exist" % net_arg)
    net_dst = os.path.join(dst_dir, "zimua-%s.nnue" % version)
    if net_src is not None:
        if os.path.exists(net_dst):
            sys.exit("error: %s already exists; frozen versions are "
                     "immutable." % os.path.relpath(net_dst, root))
        sys.path.insert(0, root)
        import main as engine  # validate with the engine's own loader
        try:
            net = engine.load_network(net_src)
        except (OSError, ValueError) as exc:
            sys.exit("error: %s is not a valid network: %s" % (net_src, exc))
        evalfile = os.path.basename(net_dst)
    else:
        evalfile = ""
    stamped, n = re.subn(r'^DEFAULT_EVALFILE = "[^"]*"$',
                         'DEFAULT_EVALFILE = "%s"' % evalfile, stamped,
                         count=1, flags=re.M)
    if n != 1:
        sys.exit("error: could not find the DEFAULT_EVALFILE constant "
                 "in main.py")

    os.makedirs(dst_dir, exist_ok=True)
    if net_src is not None:
        shutil.copyfile(net_src, net_dst)
    with open(dst, "w") as f:
        f.write(stamped)
    os.chmod(dst, os.stat(dst).st_mode | stat.S_IXUSR | stat.S_IXGRP)

    # Wrapper script so UCI GUIs (BanksiaGUI, Arena, ...) can register this
    # version as a plain executable engine. Prefers PyPy (~3x faster search),
    # falls back to system Python. Paths resolve relative to the script so it
    # works on any machine; Homebrew's PyPy is checked explicitly because GUI
    # apps on macOS don't inherit Homebrew's PATH.
    wrapper = os.path.join(dst_dir, "zimua-%s.sh" % version)
    with open(wrapper, "w") as f:
        f.write(WRAPPER % {"version": version})
    os.chmod(wrapper, os.stat(wrapper).st_mode | stat.S_IXUSR | stat.S_IXGRP)

    print("froze main.py -> %s (id name Zimua %s)"
          % (os.path.relpath(dst, root), version))
    print("GUI wrapper    -> %s" % os.path.relpath(wrapper, root))
    if net_src is not None:
        shape = "H=%d" % net.hidden
        if getattr(net, "buckets", 1) > 1:
            shape += ", B=%d" % net.buckets
        if getattr(net, "format", 1) == 3:
            shape += ", KB=%d%s" % (net.king_buckets,
                                    ", mirror" if net.mirror else "")
        print("network        -> %s (from %s, %s)"
              % (os.path.relpath(net_dst, root), net_src, shape))
    else:
        print("network        -> none: snapshot uses the hand-crafted eval")
    print("next: python match.py --e1 main.py --e2 %s"
          % os.path.relpath(dst, root))


if __name__ == "__main__":
    main()
