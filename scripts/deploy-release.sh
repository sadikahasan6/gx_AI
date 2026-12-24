#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

./scripts/build-release.sh

TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

git clone --branch pages --depth 1 git@codeberg.org:sadikahasan6/gx_AI.git "$TMP/pages"
mkdir -p "$TMP/pages/dist"
cp -f dist/* "$TMP/pages/dist/"
# publish version for `gx_ai upgrade` checks
VERSION=$(sed -n 's/^[[:space:]]*\.version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' build.zig.zon | head -n 1)
[ -n "$VERSION" ] || { echo "error: could not read .version from build.zig.zon" >&2; exit 1; }
printf '%s\n' "$VERSION" > "$TMP/pages/version"
# keep the install page
if [ -f "$TMP/pages/index.html" ]; then
  echo "Keeping existing pages/index.html"
fi

cd "$TMP/pages"
git add -A
if git diff --staged --quiet; then
  echo "No changes to deploy."
  exit 0
fi
git -c user.name="Sadik Hasan" -c user.email="sadik@example.com" commit -m "Deploy gx_ai release assets"
git push origin pages

echo "Deployed. Site: https://sadikahasan6.codeberg.page/gx_ai/"
