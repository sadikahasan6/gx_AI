#!/bin/sh
set -eu

APP_NAME="gx_ai"
FOLDER_NAME="gx_ai"
BASE_URL="${GX_AI_BASE_URL:-https://github.com/sadikahasan6/gx_AI/releases/latest/download}"
INSTALL_DIR="$HOME/.$FOLDER_NAME/bin"
MODEL_DIR="$HOME/.$FOLDER_NAME/model"

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  BOLD=$(printf '\033[1m'); GREEN=$(printf '\033[32m'); CYAN=$(printf '\033[36m')
  DIM=$(printf '\033[2m'); RED=$(printf '\033[31m'); RESET=$(printf '\033[0m')
else
  BOLD=""; GREEN=""; CYAN=""; DIM=""; RED=""; RESET=""
fi
ok() { printf "%b\n" "${GREEN}✓${RESET} $*"; }
info() { printf "%b\n" "${CYAN}➜${RESET} $*"; }
fail() { printf "%b\n" "${RED}error:${RESET} $*" >&2; exit 1; }

OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)

case "$OS" in
  darwin)  OS="darwin" ;;
  linux)   OS="linux" ;;
  freebsd) OS="freebsd" ;;
  *)       fail "Unsupported OS: $OS" ;;
esac

case "$ARCH" in
  x86_64 | amd64)  ARCH="x64" ;;
  arm64 | aarch64) ARCH="arm64" ;;
  *)               fail "Unsupported architecture: $ARCH" ;;
esac

TARGET="${APP_NAME}-${OS}-${ARCH}"
URL="${BASE_URL}/${TARGET}.tar.gz"

download() {
  if command -v curl >/dev/null 2>&1; then
    if [ -t 2 ]; then
      curl -fL --progress-bar "$URL" -o "$1"
    else
      curl -fsSL "$URL" -o "$1"
    fi
  elif command -v fetch >/dev/null 2>&1; then
    fetch -o "$1" "$URL"
  else
    fail "install curl (or use fetch on FreeBSD) to download $URL"
  fi
}

verify_checksum() {
  sums_file="$TMP_DIR/checksums.txt"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$BASE_URL/checksums.txt" -o "$sums_file"
  elif command -v fetch >/dev/null 2>&1; then
    fetch -o "$sums_file" "$BASE_URL/checksums.txt"
  else
    fail "cannot verify download (need curl or fetch)"
  fi
  expected=$(awk -v n="$2" '$2 == n {print $1; exit}' "$sums_file")
  [ -n "$expected" ] || fail "no checksum published for $2; refusing to install"
  if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$1" | awk '{print $1}')
  elif command -v shasum >/dev/null 2>&1; then
    actual=$(shasum -a 256 "$1" | awk '{print $1}')
  elif command -v openssl >/dev/null 2>&1; then
    actual=$(openssl dgst -sha256 "$1" | awk '{print $NF}')
  else
    fail "no sha256 tool (sha256sum, shasum, or openssl) to verify download"
  fi
  [ "$actual" = "$expected" ] || fail "checksum mismatch for $2 (expected $expected, got $actual); refusing to install"
  ok "Checksum verified"
}

mkdir -p "$INSTALL_DIR" "$MODEL_DIR"
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

FROM_SOURCE=0
info "Downloading ${BOLD}$TARGET.tar.gz${RESET}"
if download "$TMP_DIR/$TARGET.tar.gz" 2>/dev/null; then
  verify_checksum "$TMP_DIR/$TARGET.tar.gz" "$TARGET.tar.gz"
  tar -xzf "$TMP_DIR/$TARGET.tar.gz" -C "$INSTALL_DIR"
  chmod +x "$INSTALL_DIR/$APP_NAME"
  ok "Installed binary to $INSTALL_DIR/$APP_NAME"
else
  info "No release binary found; building from source"
  command -v git >/dev/null 2>&1 || fail "git is required for source build"
  command -v zig >/dev/null 2>&1 || fail "zig is required for source build (Zig 0.17.1+)"
  SRC_DIR="$HOME/.$FOLDER_NAME/src"
  if [ -d "$SRC_DIR/.git" ]; then
    git -C "$SRC_DIR" pull --ff-only
  else
    rm -rf "$SRC_DIR"
    git clone "https://github.com/sadikahasan6/gx_AI.git" "$SRC_DIR"
  fi
  (cd "$SRC_DIR" && zig build -Doptimize=ReleaseFast)
  cp "$SRC_DIR/zig-out/bin/gx_ai" "$INSTALL_DIR/$APP_NAME"
  chmod +x "$INSTALL_DIR/$APP_NAME"
  FROM_SOURCE=1
  ok "Built and installed binary to $INSTALL_DIR/$APP_NAME"
fi

if [ "$OS" = "darwin" ] && command -v xattr >/dev/null 2>&1; then
  xattr -d com.apple.quarantine "$INSTALL_DIR/$APP_NAME" 2>/dev/null || true
fi

# Install default model if bundled, or train it.
if [ -f "$INSTALL_DIR/gx_ai-local.model" ]; then
  cp "$INSTALL_DIR/gx_ai-local.model" "$MODEL_DIR/gx_ai-local.model"
  ok "Installed model to $MODEL_DIR/gx_ai-local.model"
else
  info "Training default model"
  "$INSTALL_DIR/$APP_NAME" train --out "$MODEL_DIR/gx_ai-local.model"
  ok "Saved model to $MODEL_DIR/gx_ai-local.model"
fi

SHELL_PROFILE=""
case "${SHELL:-}" in
  */zsh)  SHELL_PROFILE="$HOME/.zshrc" ;;
  */bash) SHELL_PROFILE="$HOME/.bashrc" ;;
  */fish) SHELL_PROFILE="$HOME/.config/fish/config.fish" ;;
  */sh)   SHELL_PROFILE="$HOME/.profile" ;;
esac

if [ -n "$SHELL_PROFILE" ]; then
  mkdir -p "$(dirname "$SHELL_PROFILE")"
  if ! grep -q "$INSTALL_DIR" "$SHELL_PROFILE" 2>/dev/null; then
    case "${SHELL:-}" in
      */fish) printf "\n# gx_ai\nfish_add_path %s\n" "$INSTALL_DIR" >> "$SHELL_PROFILE" ;;
      *) printf "\n# gx_ai\nexport PATH=\"%s:\$PATH\"\n" "$INSTALL_DIR" >> "$SHELL_PROFILE" ;;
    esac
    ok "Added $INSTALL_DIR to $SHELL_PROFILE"
  fi
fi

printf "\n%b\n" "${GREEN}${BOLD}gx_ai is ready.${RESET}"
printf "%b\n" "Run: ${BOLD}gx_ai serve --model $MODEL_DIR/gx_ai-local.model --port 8080${RESET}"
printf "%b\n" "${DIM}Open a new terminal if PATH was just updated.${RESET}"
