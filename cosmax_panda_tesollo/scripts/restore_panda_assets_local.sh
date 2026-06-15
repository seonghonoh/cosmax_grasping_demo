#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST_DIR="$PROJECT_ROOT/assets/panda"
SRC_DIR="${1:-${PANDA_ASSET_DIR:-}}"

if [ -z "$SRC_DIR" ]; then
  cat >&2 <<'EOF'
[restore_panda_assets_local] ERROR: missing Panda asset source directory.
Usage:
  bash scripts/restore_panda_assets_local.sh /path/to/panda/assets

Or set:
  PANDA_ASSET_DIR=/path/to/panda/assets bash scripts/restore_panda_assets_local.sh

The source directory must contain:
  panda_arm.urdf
  meshes/
EOF
  exit 2
fi

if [ ! -d "$SRC_DIR" ]; then
  echo "[restore_panda_assets_local] ERROR: source directory not found: $SRC_DIR" >&2
  exit 2
fi

if [ ! -f "$SRC_DIR/panda_arm.urdf" ]; then
  echo "[restore_panda_assets_local] ERROR: missing source file: $SRC_DIR/panda_arm.urdf" >&2
  exit 2
fi

if [ ! -d "$SRC_DIR/meshes" ]; then
  echo "[restore_panda_assets_local] ERROR: missing source directory: $SRC_DIR/meshes" >&2
  exit 2
fi

mkdir -p "$DEST_DIR"

# Copy with symlink dereferencing because IsaacSim assets are often exposed
# through local symlinks. Restored files remain local and are gitignored.
cp -L "$SRC_DIR/panda_arm.urdf" "$DEST_DIR/panda_arm.urdf"
rm -rf "$DEST_DIR/meshes"
cp -aL "$SRC_DIR/meshes" "$DEST_DIR/meshes"

echo "[restore_panda_assets_local] restored Panda assets into: $DEST_DIR"
echo "[restore_panda_assets_local] restored files are local-only and ignored by git."
