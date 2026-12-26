#!/bin/sh
# Starts Habit Watch without any network access, so nothing can leave this computer.
# The MediaPipe library contains a Google logging address; this blocks it.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then uv sync || exit 1; fi
if unshare --map-current-user -n true 2>/dev/null; then
    exec unshare --map-current-user -n .venv/bin/python -m habitwatch "$@"
fi
echo "Note: network blocking isn't available here, starting without it." >&2
exec .venv/bin/python -m habitwatch "$@"
