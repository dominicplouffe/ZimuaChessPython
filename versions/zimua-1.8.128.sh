#!/bin/sh
# Zimua 1.8.128 UCI engine. Prefers PyPy (~3x faster search); falls back to
# system Python. Paths resolve relative to this script so it is portable.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ENGINE="$DIR/zimua-1.8.128.py"
PYPY=$(command -v pypy3 2>/dev/null)
[ -z "$PYPY" ] && [ -x /opt/homebrew/bin/pypy3 ] && PYPY=/opt/homebrew/bin/pypy3
if [ -n "$PYPY" ]; then
    exec "$PYPY" "$ENGINE"
fi
exec python3 "$ENGINE"
