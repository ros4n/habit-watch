#!/bin/sh
# Trains the double-check model on the clips you recorded in the app.
cd "$(dirname "$0")" || exit 1
exec uv run --group train python -m habitwatch.train "$@"
