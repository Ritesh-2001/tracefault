#!/bin/zsh
# Run one variant for every model, one process at a time. Safe to repeat: cached calls are skipped.
# Usage: zsh scripts/run_stage.sh <variant>
set -u
cd "${0:A:h}/.."
variant=${1:?Give a variant such as base}
data=${TRACEFAULT_DATA:-$HOME/local-data/datasets/tracefault/agentrx}
runs=${TRACEFAULT_RUNS:-$HOME/local-data/runs/tracefault}
export HF_HUB_OFFLINE=1
mkdir -p "$runs/logs" "$runs/predictions"
log="$runs/logs/$variant-$(date +%Y%m%dT%H%M%S).log"
exec > >(tee -a "$log") 2>&1
caffeinate -is -w $$ &

note() { print -r -- "## $(date '+%F %T') $*"; }

note "stage $variant, commit $(git rev-parse --short HEAD), log $log"
uv run --no-sync python scripts/freeze.py --data "$data" || { note "freeze check failed"; exit 1; }

kinds=("4B full_trace" "4B local_step" "9B full_trace" "9B local_step" "27B full_trace")
[[ $variant == swap_labels ]] && kinds=("4B local_step" "9B local_step")
for item in $kinds; do
  for attempt in {1..6}; do
    note "start $item (attempt $attempt)"
    uv run --no-sync python scripts/run_judges.py ${=item} --variant "$variant" \
      --data "$data" --out "$runs/predictions" --execute
    code=$?
    note "end $item, exit $code, $(sysctl -n vm.swapusage)"
    (( code == 3 )) || break
    sleep 60  # A safety stop. Let memory settle, then resume from the cache.
  done
  (( code == 0 )) || { note "stopped early"; exit $code; }
done
note "stage $variant complete"
