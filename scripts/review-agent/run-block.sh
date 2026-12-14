#!/bin/sh
# Run the review agent (OMP, profile framewise-review) on one block of cuts, headless.
#   scripts/review-agent/run-block.sh EPISODE_ID FROM_CUT TO_CUT [extra instruction]
# Environment: FW_AGENT_MODEL (default openrouter/upstage/solar-mini-4-5), FW_MAX_TIME (default 45m),
# FW_THINKING (default off). The OpenRouter key is read from the repo's .env when not set.
# The transcript goes to scripts/review-agent/runs/<episode>-<from>-<to>-<time>.log (ignored by git).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
[ $# -ge 3 ] || { echo "usage: $0 EPISODE_ID FROM_CUT TO_CUT [instruction]" >&2; exit 1; }
EPISODE=$1 FROM=$2 TO=$3 EXTRA=${4:-}
if [ -z "${OPENROUTER_API_KEY:-}" ] && [ -f "$REPO/.env" ]; then
  OPENROUTER_API_KEY=$(sed -n 's/^OPENROUTER_API_KEY=//p' "$REPO/.env" | tail -1 | tr -d '"'"'")
  export OPENROUTER_API_KEY
fi
[ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY is not set" >&2; exit 1; }
[ -f "$HOME/.omp/profiles/framewise-review/agent/mcp.json" ] || "$HERE/setup-profile.sh"
MODEL=${FW_AGENT_MODEL:-openrouter/upstage/solar-mini-4-5}
export FW_AGENT_MODEL="${MODEL#openrouter/}"
mkdir -p "$HERE/runs"
LOG="$HERE/runs/$EPISODE-$FROM-$TO-$(date +%Y%m%d-%H%M%S).log"
PROMPT="Review block: episode $EPISODE, cuts $FROM to $TO. Start with framewise_start_block and follow do_now until the block is ready or only the person's decisions remain, then framewise_finish_block. $EXTRA"
cd "$REPO"
omp --profile framewise-review -p --model "$MODEL" --thinking "${FW_THINKING:-off}" --max-time "${FW_MAX_TIME:-45m}" \
  --only-mcp framewise-review --no-lsp --tools read --approval-mode yolo \
  --append-system-prompt "$HERE/omp/REVIEWER.md" "$PROMPT" 2>&1 | tee "$LOG"
echo "transcript: $LOG"
