#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REPO="sadikahasan6/gx_AI"

VERSION=$(sed -n 's/^[[:space:]]*\.version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' build.zig.zon | head -n 1)
[ -n "$VERSION" ] || { echo "error: could not read .version from build.zig.zon" >&2; exit 1; }
TAG="v${VERSION}"

command -v gh >/dev/null 2>&1 || { echo "error: gh CLI is required to deploy releases" >&2; exit 1; }
gh auth status --hostname github.com >/dev/null 2>&1 || { echo "error: gh CLI is not logged in to github.com" >&2; exit 1; }

./scripts/build-release.sh

TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

# publish version for `gx_ai upgrade` checks
printf '%s\n' "$VERSION" > "$TMP/version"

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "Updating GitHub release $TAG"
  gh release upload "$TAG" --repo "$REPO" --clobber dist/* "$TMP/version"
else
  echo "Creating GitHub release $TAG"
  gh release create "$TAG" --repo "$REPO" --verify-tag --title "gx_ai $VERSION" --notes "gx_ai $VERSION" dist/* "$TMP/version"
fi

echo "Deployed. Release: https://github.com/$REPO/releases/tag/$TAG"
