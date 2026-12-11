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

# Refuse to start a second copy of a tournament that is still running
# (both would play the same games and fight over the web UI port).
PIDFILE="tournaments/$NAME/pid"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "tournament '$NAME' is already running (pid $(cat "$PIDFILE"))." >&2
    echo "  stop it first:  kill $(cat "$PIDFILE")" >&2
    exit 1
fi

# Check the engine list now, in the foreground, so a typo is reported here
# instead of only in the background log.
ENGINES=engines.json
PREV=
for ARG in "$@"; do
    [ "$PREV" = "--engines" ] && ENGINES="$ARG"
    case "$ARG" in --engines=*) ENGINES="${ARG#--engines=}" ;; esac
    PREV="$ARG"
done
.venv/bin/python - "$ENGINES" <<'EOF' || exit 1
import json, os, shlex, sys
path = sys.argv[1]
try:
    with open(path) as f:
        engines = json.load(f)
except OSError as exc:
    sys.exit("error: cannot read %s: %s" % (path, exc.strerror))
except ValueError as exc:
    sys.exit("error: %s is not valid JSON: %s\n"
             "  (a common cause is a missing comma between two entries)"
             % (path, exc))
if not isinstance(engines, list) or len(engines) < 2:
    sys.exit("error: %s must be a list of at least two engines" % path)
problems, names = [], set()
for i, e in enumerate(engines, 1):
    if not isinstance(e, dict) or not e.get("name") or not e.get("cmd"):
        problems.append("entry %d needs a \"name\" and a \"cmd\"" % i)
        continue
    if e["name"] in names:
        problems.append("entry %d: duplicate name %r" % (i, e["name"]))
    names.add(e["name"])
    opts = e.get("options", {})
    if not isinstance(opts, dict) or not all(
            isinstance(k, str) and isinstance(v, (str, int, float, bool))
            for k, v in opts.items()):
        problems.append("entry %d (%s): \"options\" must be an object of "
                        "name: value pairs" % (i, e["name"]))
    prog = shlex.split(e["cmd"])[0]
    if os.sep in prog and not os.access(prog, os.X_OK):
        problems.append("entry %d (%s): %s not found or not executable"
                        % (i, e["name"], prog))
if problems:
    sys.exit("error: problems in %s:\n  %s" % (path, "\n  ".join(problems)))
EOF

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
