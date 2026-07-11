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
mkdir -p "tournaments/$NAME"
LOG="tournaments/$NAME/tournament.log"
nohup .venv/bin/python tournament.py --name "$NAME" "$@" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "tournaments/$NAME/pid"
echo "tournament '$NAME' running in background (pid $PID)"
echo "log:   $LOG"
sleep 2
grep -m1 "watch at" "$LOG" || echo "watch at  http://127.0.0.1:8080"
