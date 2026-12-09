#!/usr/bin/env bash
# Local archive check, not publication approval. --go writes a local ZIP only.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  ""|--go) ;;
  *) echo "Usage: ./release.sh [--go]" >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then exit 2; fi
HEAD_SHA="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "Release blocked: clean worktree required." >&2
  exit 2
fi
# Uses the existing project test entry point; dependency setup may require network.
./run.sh test -q -ra -o xfail_strict=true
exec "$PWD/.venv/bin/python" runners/release_check.py --expected-head "$HEAD_SHA" "$@"
