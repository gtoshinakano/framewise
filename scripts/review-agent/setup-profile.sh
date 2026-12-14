#!/bin/sh
# Install (or refresh) the OMP profile "framewise-review" from scripts/review-agent/omp/.
# The profile lives in ~/.omp/profiles/framewise-review/agent/; auth, sessions and settings stay separate from the
# default profile. OPENROUTER_API_KEY must be in the environment when omp runs (run-block.sh reads it from .env).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
DEST="${OMP_PROFILE_DIR:-$HOME/.omp/profiles/framewise-review/agent}"
mkdir -p "$DEST"
cp "$HERE/omp/config.yml" "$DEST/config.yml"
sed "s#__REPO__#$REPO#g" "$HERE/omp/mcp.json" > "$DEST/mcp.json"
echo "framewise-review profile installed in $DEST"
echo "MCP server: $REPO/scripts/review-agent/framewise_review_mcp.py"
