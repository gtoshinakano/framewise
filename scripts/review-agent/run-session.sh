#!/bin/sh
# Run the review agent headless in session mode (working for the person) with one request, e.g.
#   scripts/review-agent/run-session.sh "Aishiteruze Baby Episode 4" 2-12
#   scripts/review-agent/run-session.sh "Aishiteruze Baby Episode 4" 2-12 "only the voices"
# It asks the agent to do the person's manual work on those cuts until they are ready for the performance beats
# (framewise_worklist), then report. Environment: FW_AGENT_MODEL (default the global omp's default model),
# FW_THINKING (default low), FW_MAX_TIME (default 60m). Transcript: scripts/review-agent/runs/session-*.log.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
[ $# -ge 2 ] || { echo "usage: $0 EPISODE CUTS [instruction]" >&2; exit 1; }
EPISODE=$1 CUTS=$2 EXTRA=${3:-}
"$HERE/setup-profile.sh" >/dev/null
MODEL=${FW_AGENT_MODEL:-$(cd / && omp --profile framewise-review config get modelRoles --json |
  python3 -c 'import json, sys; print((json.load(sys.stdin).get("value") or {}).get("default", ""))')}
[ -n "$MODEL" ] || { echo "no model: set FW_AGENT_MODEL" >&2; exit 1; }
FW_AGENT_MODEL=$(printf '%s' "${MODEL#*/}" | sed -E 's/:(off|minimal|low|medium|high|xhigh|max|auto)$//')
export FW_AGENT_MODEL
mkdir -p "$HERE/runs"
PROMPT="Work on $EPISODE. Do all my manual work on cuts $CUTS until they are ready for the performance beats: start with framewise_worklist(cuts=\"$CUTS\") and follow it until it says done, then report. $EXTRA"
echo "model: $MODEL"
cd "$REPO"
# A provider outage (NIM answered "503 content safety screening is temporarily unavailable" ten times and ended run A9)
# starts the agent again: its work is in the app, so the new run picks up from the worklist. FW_RESTARTS (default 10).
tries=0
while :; do
  LOG="$HERE/runs/session-$(printf '%s' "$EPISODE" | tr -c 'A-Za-z0-9' '_')-$CUTS-$(date +%Y%m%d-%H%M%S).log"
  echo "log: $LOG"
  status=0
  omp --profile framewise-review -p --model "$MODEL" --thinking "${FW_THINKING:-low}" --max-time "${FW_MAX_TIME:-60m}" \
    --only-mcp framewise-review --no-lsp --tools read --approval-mode yolo --no-session \
    --append-system-prompt "$HERE/omp/REVIEWER.md" "$PROMPT" >"$LOG" 2>&1 || status=$?
  echo "transcript: $LOG (exit $status)"
  tries=$((tries + 1))
  if ! tail -c 4000 "$LOG" | grep -q -e 'Retry budget exhausted' -e ' 503 ' -e ' 429 ' -e 'ECONNRESET' -e 'fetch failed'; then
    break
  fi
  [ "$tries" -le "${FW_RESTARTS:-10}" ] || { echo "gave up after $tries runs"; break; }
  # a rate limit (429) needs a real pause: 2, 4, 8, then 15 minutes
  wait=$((120 * (1 << (tries - 1)))); [ "$wait" -le 900 ] || wait=900
  echo "provider error: starting again in $wait s"; sleep "$wait"
done
