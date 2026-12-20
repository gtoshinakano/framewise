#!/bin/sh
# Install (or refresh) the OMP profile "framewise-review" from scripts/review-agent/omp/.
# The profile lives in ~/.omp/profiles/framewise-review/agent/; sessions and history stay separate from the default
# profile, but its providers and models are the global omp's:
#   * ~/.omp/agent/models.yml (every custom provider, model and key) and ~/.omp/agent/.env (keys named by variable)
#     are linked in, because a profile does not read them;
#   * the global model settings (default and other roles, presets, tags, enabled/disabled, provider order, fallback
#     chains) are copied into the profile's config.yml, with omp/config.yml on top (it sets no model by default).
# run-block.sh calls this before every run, so a model chosen in the global omp is the agent's next run's model.
# Stored logins (`omp login`, OAuth) are per profile; the global omp has none today. OPENROUTER_API_KEY is read from
# the environment or the repo's .env by run-block.sh.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
DEST="${OMP_PROFILE_DIR:-$HOME/.omp/profiles/framewise-review/agent}"
MODELS="${OMP_MODELS_FILE:-$HOME/.omp/agent/models.yml}"
mkdir -p "$DEST"
umask 077
# The global layer only (no project .omp of the current directory), as OMP itself reads it.
GLOBAL=$(cd / && omp config list --scope global --json)
printf '%s' "$GLOBAL" | python3 -c '
import json, sys, yaml
KEYS = ("modelRoles", "modelPresets", "modelTags", "enabledModels", "disabledProviders", "modelProviderOrder",
        "retry.fallbackChains")
own_path, dest = sys.argv[1], sys.argv[2]
glob = json.load(sys.stdin)
own = yaml.safe_load(open(own_path)) or {}
config = {}
for key in KEYS:
    if key in glob and "value" in glob[key]:
        node = config
        *parents, last = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = glob[key]["value"]
def overlay(base, top):
    for k, v in top.items():
        base[k] = overlay(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base
overlay(config, own)
with open(dest, "w") as f:
    f.write("# Written by scripts/review-agent/setup-profile.sh: the global omp model settings + omp/config.yml.\n"
            "# Edit those instead; this file is rewritten before every run-block.sh run.\n")
    yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True, width=1 << 16)
roles = config.get("modelRoles") or {}
print("default model:", roles.get("default", "(none set: omp picks the first available)"))
' "$HERE/omp/config.yml" "$DEST/config.yml"
# FW_SEE_IMAGES=1 sends batch sheets to the deciding model itself (it must take images); 0 (default) sends only the local
# vision model's answers about them.
sed -e "s#__REPO__#$REPO#g" -e "s#__SEE_IMAGES__#${FW_SEE_IMAGES:-0}#g" "$HERE/omp/mcp.json" > "$DEST/mcp.json"
if [ -f "$MODELS" ]; then
  ln -sfn "$MODELS" "$DEST/models.yml"
  echo "models: $DEST/models.yml -> $MODELS"
else
  echo "warning: $MODELS not found; the profile only knows OMP's built-in providers" >&2
fi
# Provider keys that models.yml names by variable (e.g. NVIDIA_API_KEY) live in the global ~/.omp/agent/.env, which a
# profile does not read either; without it the variable name itself goes out as the bearer token (401 "Invalid JWT").
ENVFILE="${OMP_ENV_FILE:-$HOME/.omp/agent/.env}"
if [ -f "$ENVFILE" ]; then
  ln -sfn "$ENVFILE" "$DEST/.env"
  echo "env: $DEST/.env -> $ENVFILE"
fi
echo "framewise-review profile installed in $DEST"
echo "MCP server: $REPO/scripts/review-agent/framewise_review_mcp.py"
