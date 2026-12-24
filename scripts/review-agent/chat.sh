#!/bin/sh
# Talk to the review agent (OMP, profile framewise-review) interactively: it works for you, cut by cut, on the episode you
# name ("Work on Episode 3 of Seishun Buta Yarou", "check every first frame for unknown boxes", "what is still missing for
# the Cut summary of cuts 1 to 43"). An optional first message starts the conversation:
#   scripts/review-agent/chat.sh                      # then type: work on episode 3 of SBY
#   scripts/review-agent/chat.sh "Work on Episode 3 of Seishun Buta Yarou"
# Environment: FW_AGENT_MODEL (default: the global omp's default model), FW_THINKING (default off), FW_CUTS (a cut range such
# as 2-60: the session owns only those cuts, so two agents can work one episode side by side; EP5_FIXES B4). Changes are undoable
# agent decisions (tier reviewer) under one session run per episode; see docs/review-agent.md "Working with the person".
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
if [ -z "${OPENROUTER_API_KEY:-}" ] && [ -f "$REPO/.env" ]; then
  OPENROUTER_API_KEY=$(sed -n 's/^OPENROUTER_API_KEY=//p' "$REPO/.env" | tail -1 | tr -d '"'"'")
  export OPENROUTER_API_KEY
fi
"$HERE/setup-profile.sh" >/dev/null
MODEL=${FW_AGENT_MODEL:-$(cd / && omp --profile framewise-review config get modelRoles --json |
  python3 -c 'import json, sys; print((json.load(sys.stdin).get("value") or {}).get("default", ""))')}
[ -n "$MODEL" ] || { echo "the global omp has no default model (modelRoles.default); set FW_AGENT_MODEL" >&2; exit 1; }
FW_AGENT_MODEL=$(printf '%s' "${MODEL#*/}" | sed -E 's/:(off|minimal|low|medium|high|xhigh|max|auto)$//')
export FW_AGENT_MODEL
cd "$REPO"
if [ -n "${FW_CUTS:-}" ]; then
  RANGE=$(mktemp)
  printf 'Your cuts are %s. Pass cuts: "%s" to framewise_focus, and work only on those cuts; another agent owns the rest.\n' "$FW_CUTS" "$FW_CUTS" > "$RANGE"
  set -- --append-system-prompt "$RANGE" "$@"
fi
set -- --profile framewise-review --model "$MODEL" --thinking "${FW_THINKING:-off}" --only-mcp framewise-review --no-lsp \
  --tools read --append-system-prompt "$HERE/omp/REVIEWER.md" "$@"
exec omp "$@"
