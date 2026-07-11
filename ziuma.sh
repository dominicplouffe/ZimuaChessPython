#!/bin/sh
# Zimua dev engine (main.py). Prefers PyPy (~3x faster search); falls back
# to system Python. Paths resolve relative to this script so it is portable.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ENGINE="$DIR/main.py"
PYPY=$(command -v pypy3 2>/dev/null)
if [ -n "$PYPY" ]; then
    exec "$PYPY" "$ENGINE"
fi
exec python3 "$ENGINE"
