#!/usr/bin/env bash
# Wisemonkey installer
# Usage: curl -fsSL https://codeberg.org/langurmonkey/wisemonkey/raw/branch/master/install.sh | bash

set -euo pipefail

# Check for uv
if ! command -v uv &>/dev/null; then
    echo "Error: uv is required but not found. Install it from https://github.com/astral-sh/uv"
    exit 1
fi

# Configuration
REPO="wisemonkey"
OWNER="langurmonkey"
BRANCH="${BRANCH:-master}"
REPO_URL="https://codeberg.org/$OWNER/$REPO.git"

# XDG-compliant paths with macOS support
if [ "$(uname)" = "Darwin" ]; then
    export XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/Library}"
    export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/Library/Preferences}"
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/Library/Caches}"
fi

XDG_DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
INSTALL_DIR="${INSTALL_DIR:-$XDG_DATA/wisemonkey/repository}"

# Detect platform for symlink location
if [ "$(uname)" = "Darwin" ]; then
    BIN_DIR="$HOME/.local/bin"
else
    BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
fi

# Clone or update the repository
if [ -d "$INSTALL_DIR/.git" ]; then
    echo "Updating existing installation..."
    cd "$INSTALL_DIR"
    git fetch origin
    git checkout "$BRANCH"
    git pull origin "$BRANCH"
else
    echo "Cloning wisemonkey repository..."
    mkdir -p "$(dirname "$INSTALL_DIR")"
    git clone --branch "$BRANCH" --single-branch "$REPO_URL" "$INSTALL_DIR"
fi

# Create venv and install with uv
echo "Installing wmk with uv..."
cd "$INSTALL_DIR"
if [ ! -d ".venv" ]; then
    uv venv
fi
uv sync

# Pre-seed the tiktoken encodings into the persistent XDG cache, so no run
# ever has to download them. tiktoken otherwise caches under /tmp, which a
# reboot wipes, and the next start stalls on the network fetching them.
XDG_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}"
TIKTOKEN_DIR="$XDG_CACHE/wisemonkey/tiktoken"
mkdir -p "$TIKTOKEN_DIR"
echo "Pre-seeding tiktoken encodings in $TIKTOKEN_DIR..."
TIKTOKEN_CACHE_DIR="$TIKTOKEN_DIR" uv run python -c \
    "import tiktoken; [tiktoken.get_encoding(n) for n in ('cl100k_base', 'o200k_base')]" \
    || echo "Warning: could not pre-seed tiktoken encodings (they will download on first run)."

# Create default config if not exists
XDG_CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}"
CONFIG_DIR="$XDG_CONFIG/wisemonkey"
if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
    mkdir -p "$CONFIG_DIR"
    echo "Creating default config at $CONFIG_DIR/config.yaml"
    cp "$INSTALL_DIR/config.yaml" "$CONFIG_DIR/config.yaml"
fi

# Create wrapper script in ~/.local/bin
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/wmk" << WRAPPER
#!/bin/bash
INSTALL_DIR="$INSTALL_DIR"
if [ ! -d "\$INSTALL_DIR" ] || [ ! -f "\$INSTALL_DIR/pyproject.toml" ]; then
    echo "Error: Could not find wmk installation"
    exit 1
fi
WISEMONKEY_INSTALLED=yes exec uv --project "\$INSTALL_DIR/pyproject.toml" run wmk "\$@"
WRAPPER
chmod +x "$BIN_DIR/wmk"
echo "Created wrapper: $BIN_DIR/wmk"

# Create the container runner, if there is a container engine to run it with.
# The work lives in the checkout's own ./wmkc -- this wrapper only pins where
# that checkout is, since the image is built from its Dockerfile.
if command -v docker &>/dev/null; then
    cat > "$BIN_DIR/wmkc" << WRAPPER
#!/bin/bash
WISEMONKEY_HOME="$INSTALL_DIR" exec "$INSTALL_DIR/wmkc" "\$@"
WRAPPER
    chmod +x "$BIN_DIR/wmkc"
    echo "Created wrapper: $BIN_DIR/wmkc"
else
    echo "Docker not found: skipping wmkc (run wisemonkey in a container)."
fi

# Ensure ~/.local/bin is in PATH
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    echo ""
    echo "⚠️  $BIN_DIR is not in your PATH. Add it to your shell config:"
    echo "  export PATH=\"$BIN_DIR:\$PATH\""
fi

# Show next steps
echo ""
echo "✅ wmk installed successfully!"
echo ""
echo "Next steps:"
echo "  1. Edit config: wmk --edit-config"
echo "  2. Run: wmk"
echo "  3. Update: wmk --update"
if [ -x "$BIN_DIR/wmkc" ]; then
    echo "  4. Run in a container: wmkc"
    echo ""
    echo "wmkc runs the agent sandboxed, with only the current directory of your"
    echo "machine visible to it. It builds its image on first use (a few minutes);"
    echo "your config, sessions and API keys carry over unchanged."
    echo "Run it from the directory you want the agent to work in."
fi
