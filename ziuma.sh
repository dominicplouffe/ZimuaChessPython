#!/bin/sh
# Zimua dev engine (main.py). Prefers PyPy (~3x faster search); falls back
# to system Python. Absolute paths because GUI apps don't have brew's PATH.
PYPY=/opt/homebrew/bin/pypy3
ENGINE=/Users/dominic/projects/zimua-chess/main.py
if [ -x "$PYPY" ]; then
    exec "$PYPY" "$ENGINE"
fi
exec /usr/bin/python3 "$ENGINE"
