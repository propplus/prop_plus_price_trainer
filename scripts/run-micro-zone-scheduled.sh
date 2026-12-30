#!/usr/bin/env bash
# One scheduled run of the Micro-Zone batch. Installs no schedule by itself.
#
# Calls the batch exactly once and ends with its exit status. It never retries
# and never adds --force-delete: a refusal or kept old rows need a person to
# read the log. With no argument it runs the batch from the repo root; arguments
# replace that whole command, e.g.
#
#   scripts/run-micro-zone-scheduled.sh uv run python -m src.micro_zone_batch --window-months 9
#
# It does not start the command, and ends with 2, if an argument is
# --force-delete or --skip-posts; with 1 if BOT_MGR_DB_URL_READONLY is missing
# or empty. The command gets its environment from `uv run`, with `.env` in the
# repo root as the env file unless UV_ENV_FILE names another. A variable that is
# already set, even to nothing, wins over the file.
set -euo pipefail
# No tracing, however it was asked for: a trace prints uv's answer below, which
# can quote a line of the env file. It also takes xtrace out of an inherited
# SHELLOPTS, so the shells this one starts do not trace either.
set +x

cd "$(dirname "$0")/.."

refuse() { # status reason
    echo "micro-zone scheduled run: FAILED (exit $1): $2; the batch was not started" >&2
    exit "$1"
}

# The batch's argparse takes any prefix of a long flag, so prefixes go too.
for arg in "$@"; do
    case "${arg%%=*}" in
        --?*)
            for flag in --force-delete --skip-posts; do
                case "$flag" in
                    "${arg%%=*}"*) refuse 2 "$flag is only for a run by hand" ;;
                esac
            done
            ;;
    esac
done

if [ "$#" -eq 0 ]; then
    set -- uv run python -m src.micro_zone_batch
fi

# An empty UV_ENV_FILE is an error to uv.
if [ -z "${UV_ENV_FILE:-}" ]; then
    unset UV_ENV_FILE
    if [ -f .env ]; then
        export UV_ENV_FILE=.env
    fi
fi

# Ask `uv run` itself whether the URL is set, so that no second reading of the
# env file can disagree with the command's. Only "set" or nothing comes back.
answer=$(uv run sh -c 'echo "posts-url=${BOT_MGR_DB_URL_READONLY:+set}."' 2>&1) || true
case "$answer" in
    # uv goes on past a line it cannot parse, and its warning quotes that line.
    *"environment file"*)
        refuse 1 "uv could not read the env file in full (its message is not shown: it can quote a secret)" ;;
    *"posts-url=set."*) ;;
    *"posts-url=."*) refuse 1 "BOT_MGR_DB_URL_READONLY is missing or empty" ;;
    *) refuse 1 "uv run failed (see why with: uv run true)" ;;
esac

# `||` keeps `set -e` from ending the script before the status is reported.
# `sh` in between keeps the shell's own statuses for a command it cannot start.
status=0
uv run sh -c 'exec "$@"' sh "$@" || status=$?

case "$status" in
    0) result="OK" ;;
    3) result="COMMITTED with old rows left in the month (exit 3): check the batch log" ;;
    *) result="FAILED (exit $status): check the batch log" ;;
esac
echo "micro-zone scheduled run: $result" >&2
exit "$status"
