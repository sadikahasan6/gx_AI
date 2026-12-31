#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

APP="gx_ai"
DIST="dist"
mkdir -p "$DIST"
# Clear old archives and checksums so files from removed targets do not stay in the release.
rm -f "$DIST"/${APP}-*.tar.gz "$DIST"/${APP}-*.zip "$DIST/checksums.txt"

targets=(
  "linux-x64:x86_64-linux-musl"
  "linux-arm64:aarch64-linux-musl"
  "darwin-x64:x86_64-macos"
  "darwin-arm64:aarch64-macos"
  "windows-x64:x86_64-windows"
  "windows-arm64:aarch64-windows"
)

echo "==> Building gx_ai release binaries"
rm -rf zig-out

for t in "${targets[@]}"; do
  name="${t%%:*}"
  target="${t##*:}"
  echo "==> $name ($target)"
  zig build -Dtarget="$target" -Doptimize=ReleaseFast

  pkg="$DIST/pkg-$name"
  rm -rf "$pkg"
  mkdir -p "$pkg"

  case "$name" in
    windows-*)
      cp zig-out/bin/${APP}.exe "$pkg/${APP}.exe"
      [ -f asset/gx_ai-local.model ] && cp asset/gx_ai-local.model "$pkg/gx_ai-local.model"
      (cd "$pkg" && python3 -c 'import os, sys, zipfile
out = sys.argv[1]
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for name in sorted(os.listdir(".")):
        if os.path.isfile(name):
            zf.write(name, arcname=name)
' "../${APP}-${name}.zip")
      ;;
    *)
      cp zig-out/bin/${APP} "$pkg/${APP}"
      chmod +x "$pkg/${APP}"
      [ -f asset/gx_ai-local.model ] && cp asset/gx_ai-local.model "$pkg/gx_ai-local.model"
      tar -czf "$DIST/${APP}-${name}.tar.gz" -C "$pkg" .
      ;;
  esac
  rm -rf "$pkg"
done

echo "==> Version file"
VER=$(grep -oP '\.version = "\K[^"]+' build.zig.zon)
printf '%s\n' "$VER" > "$DIST/version"

echo "==> Checksums"
(cd "$DIST" && (sha256sum ${APP}-*.tar.gz ${APP}-*.zip version 2>/dev/null || shasum -a 256 ${APP}-*.tar.gz ${APP}-*.zip version) > checksums.txt)
cat "$DIST/checksums.txt"
echo "==> Done. Files in $DIST/"
ls -lh "$DIST"
