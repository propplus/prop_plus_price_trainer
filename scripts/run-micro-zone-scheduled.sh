#!/usr/bin/env bash
# One scheduled run of the Micro-Zone batch. Installs no schedule by itself.
#
# Calls the batch exactly once and ends with its exit status. It never retries
# and never adds --force-delete: a refusal or kept old rows need a person to
# read the log. With no argument it runs the batch from the repo root; arguments
# replace that whole command, e.g.
#
#   scripts/run-micro-zone-scheduled.sh uv run python -m src.micro_zone_batch --window-months 9
set -euo pipefail

cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then
    set -- uv run python -m src.micro_zone_batch
fi

# `||` keeps `set -e` from ending the script before the status is reported.
status=0
"$@" || status=$?

case "$status" in
    0) result="OK" ;;
    3) result="COMMITTED with old rows left in the month (exit 3): check the batch log" ;;
    *) result="FAILED (exit $status): check the batch log" ;;
esac
echo "micro-zone scheduled run: $result" >&2
exit "$status"
