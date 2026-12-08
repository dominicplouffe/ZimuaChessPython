#!/bin/sh
# Start a tournament in the background and print the watch URL.
#
# Usage:
#   ./tournament.sh <name> [extra tournament.py args...]
# Examples:
#   ./tournament.sh night1
#   ./tournament.sh long --iterations 50 --base-time 60 --increment 0.6
#
# Stop with:  kill $(cat tournaments/<name>/pid)
# Restarting with the same name resumes where it left off.

cd "$(dirname "$0")" || exit 1
NAME="$1"
if [ -z "$NAME" ]; then
    echo "usage: ./tournament.sh <name> [tournament.py args...]" >&2
    exit 1
fi
shift
if [ ! -x .venv/bin/python ]; then
    echo "no virtualenv found; set it up first:" >&2
    echo "  python -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi
mkdir -p "tournaments/$NAME"
LOG="tournaments/$NAME/tournament.log"
# The log is appended across runs; remember where this run starts so we
# report this run's URL, not an old one.
START=$(( $( [ -f "$LOG" ] && wc -l < "$LOG" || echo 0 ) + 1 ))
nohup .venv/bin/python tournament.py --name "$NAME" "$@" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "tournaments/$NAME/pid"
echo "tournament '$NAME' running in background (pid $PID)"
echo "log:   $LOG"
sleep 2
tail -n +"$START" "$LOG" | grep -m1 "watch at" \
    || echo "server not up yet (or failed) - check $LOG"
