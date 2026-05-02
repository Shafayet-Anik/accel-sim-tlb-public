#!/bin/bash
# Clean rebuild: remove stale binary and all object files, then recompile.
set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

source "$REPO_ROOT/setup_environment.sh"

echo "=== Removing stale binary and object files ==="
rm -f "$REPO_ROOT/bin/release/accel-sim.out"

# Remove all .o files so every translation unit recompiles from source
find "$REPO_ROOT/build" "$REPO_ROOT/gpgpu-sim/build" -name "*.o" -delete 2>/dev/null || true

echo "=== Building ==="
make -j"$(nproc)" 2>&1 | grep -v "^makedepend" | grep -v "^ar rcs"

echo "=== Binary: $(ls -lh "$REPO_ROOT/bin/release/accel-sim.out") ==="
