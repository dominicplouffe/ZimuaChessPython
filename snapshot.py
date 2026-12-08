#!/usr/bin/env python3
"""Freeze the current main.py as an immutable engine version.

Usage:  python snapshot.py 1.1

Creates versions/zimua-1.1.py — an exact copy of main.py with its VERSION
constant stamped to "1.1" so it identifies itself correctly over UCI.
Frozen versions are never edited; they exist as fixed baselines for
match testing (see match.py).
"""

import os
import re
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


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    version = sys.argv[1]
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

    os.makedirs(dst_dir, exist_ok=True)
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
    print("next: python match.py --e1 main.py --e2 %s"
          % os.path.relpath(dst, root))


if __name__ == "__main__":
    main()
