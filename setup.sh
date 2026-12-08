#!/usr/bin/env bash
# Checks the tools and fetches NVIDIA's Agent Memory Benchmark at the revision the published run used: a sparse,
# partial clone of NVIDIA/nemoclaw-community holding only examples/tools/agent-memory-benchmark, in vendor/.
# Then checks every file this repository reads against SHA256SUMS. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

REPO="https://github.com/NVIDIA/nemoclaw-community.git"
REVISION="d21c68131a6eb4fc6f297791739e46e487735745"   # d21c681, 2026-11-30
SUBDIR="examples/tools/agent-memory-benchmark"
VENDOR="vendor/nemoclaw-community"

need() { command -v "$1" >/dev/null 2>&1 || { echo "missing: $1 ($2)"; exit 1; }; }
need git "https://git-scm.com"
need python3 "Python 3.9 or newer"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else "Python 3.9 or newer is needed")'

if [ ! -d "$VENDOR/.git" ]; then
  mkdir -p vendor
  git clone --quiet --filter=blob:none --no-checkout "$REPO" "$VENDOR"
fi
git -C "$VENDOR" sparse-checkout set --no-cone "/$SUBDIR/" >/dev/null
if ! git -C "$VENDOR" cat-file -e "$REVISION^{commit}" 2>/dev/null; then
  git -C "$VENDOR" fetch --quiet origin "$REVISION" 2>/dev/null || git -C "$VENDOR" fetch --quiet origin
fi
git -C "$VENDOR" checkout --quiet --force --detach "$REVISION"
test "$(git -C "$VENDOR" rev-parse HEAD)" = "$REVISION" || { echo "benchmark checkout is not at $REVISION"; exit 1; }
echo "benchmark: $VENDOR/$SUBDIR at $REVISION"

AMB_BENCH="$VENDOR/$SUBDIR" python3 amb.py verify

echo
echo "Ready. Offline: python3 -m unittest discover -s tests; python3 amb.py compare --published."
echo "A run of your own: python3 amb.py load --dry-run 2, then load --yes, check --wait, ask --yes (README)."
