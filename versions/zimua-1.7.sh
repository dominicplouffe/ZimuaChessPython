#!/bin/sh
PYPY=/opt/homebrew/bin/pypy3
ENGINE="/Users/dominic/projects/zimua-chess/versions/zimua-1.7.py"
if [ -x "$PYPY" ]; then
    exec "$PYPY" "$ENGINE"
fi
exec /usr/bin/python3 "$ENGINE"
