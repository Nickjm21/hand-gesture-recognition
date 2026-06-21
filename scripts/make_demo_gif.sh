#!/usr/bin/env bash
#
# Convert a screen recording into an optimized README demo GIF.
#
# Usage:
#   scripts/make_demo_gif.sh path/to/recording.mov
#
# Produces docs/demo.gif using a two-pass palette for good quality at a
# small file size. Requires ffmpeg (`brew install ffmpeg`).

set -euo pipefail

SRC="${1:?usage: scripts/make_demo_gif.sh <recording.mov>}"
OUT="docs/demo.gif"
FPS=12      # frame rate; lower = smaller file
WIDTH=720   # output width in px; height scales automatically

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "error: ffmpeg not found. Install it with: brew install ffmpeg" >&2
  exit 1
fi

mkdir -p docs
palette="$(mktemp -t demo_palette).png"
trap 'rm -f "$palette"' EXIT

# Pass 1: generate an optimal color palette from the source.
ffmpeg -y -i "$SRC" \
  -vf "fps=$FPS,scale=$WIDTH:-1:flags=lanczos,palettegen" "$palette"

# Pass 2: render the GIF using that palette.
ffmpeg -y -i "$SRC" -i "$palette" \
  -lavfi "fps=$FPS,scale=$WIDTH:-1:flags=lanczos[x];[x][1:v]paletteuse" "$OUT"

echo "Wrote $OUT ($(du -h "$OUT" | cut -f1))"
