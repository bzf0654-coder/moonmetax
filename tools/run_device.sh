#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
artifacts="${1:-generated}"
run_id="${2:-$(date -u +%Y%m%dT%H%M%SZ)}"
result_dir="$root/results/$run_id"
mkdir -p "$result_dir"
if test -f "$result_dir/exit_code"; then
  echo "Run already completed: $result_dir" >&2
  exit 2
fi
exec 9>"${MOONMETAX_DEVICE_LOCK:-/data/moonmetax-20261210/device.lock}"
flock -n 9 || { echo 'Device runner is already in use' >&2; exit 3; }
mx-smi > "$result_dir/mx-smi.txt"
set +e
python3 tools/device_validate.py "$artifacts" --output "$result_dir/validation.json" > "$result_dir/validation.log" 2>&1
code=$?
printf '%s\n' "$code" > "$result_dir/exit_code"
exit "$code"
