#!/bin/sh
# One pass of the pipeline (`flair run`), started by launchd: see ops/install_passage.sh.
# The pass is skipped, and the reason logged, when:
#   - the Mac is on battery (a pass loads SigLIP and an 8B vision model);
#   - the previous pass is still running;
#   - the collector has brought no listing since the last pass (FLAIR_FORCE=1 runs it anyway).
# Log: ~/.local/state/flair/passages.log. FLAIR_RUN_ARGS is passed to `flair run` (e.g. "--to score").
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STATE="$HOME/.local/state/flair"
LOG="$STATE/passages.log"
SEEN="$STATE/last_listing_seen"
DB="${FLAIR_DB:-$ROOT/data/vinted.sqlite}"
mkdir -p "$STATE"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
notify() {
    [ -n "${FLAIR_QUIET:-}" ] || osascript -e "display notification \"$1\" with title \"Flair\"" >/dev/null 2>&1
}

if pmset -g batt | grep -q "Battery Power"; then
    log "skipped: on battery"
    exit 0
fi
LOCK="$STATE/passage.lock"  # pid of the running pass; left behind by a crash, it no longer blocks
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    log "skipped: previous pass still running"
    exit 0
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

newest=$(sqlite3 "file:$DB?mode=ro" "SELECT MAX(first_seen_at) FROM listings") || {
    log "failed: cannot read $DB"
    notify "Passage impossible : base illisible ($DB)."
    exit 1
}
if [ -z "${FLAIR_FORCE:-}" ] && [ "$newest" = "$(cat "$SEEN" 2>/dev/null)" ]; then
    log "skipped: no new listing since $(date -r "$newest" '+%d/%m %H:%M')"
    exit 0
fi

log "start: newest listing seen $(date -r "$newest" '+%d/%m %H:%M')"
t0=$(date +%s)
# shellcheck disable=SC2086  # FLAIR_RUN_ARGS holds several arguments
"$ROOT/.venv/bin/flair" run --db "$DB" ${FLAIR_RUN_ARGS:-} >> "$LOG" 2>&1
code=$?
took=$(( ($(date +%s) - t0) / 60 ))
if [ "$code" -eq 0 ]; then
    echo "$newest" > "$SEEN"
    lag=$(( ($(date +%s) - newest) / 60 ))
    log "done in $took min; newest listing seen $lag min before the shortlist"
    notify "Passage terminé en $took min : shortlist prête."
else
    log "failed ($code) after $took min"
    notify "Passage en échec ($code) après $took min : voir $LOG"
fi
exit "$code"
