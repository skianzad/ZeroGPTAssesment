#!/bin/bash
set -euo pipefail

# Install uv (Astral)
if command -v curl >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
elif command -v wget >/dev/null 2>&1; then
  wget -qO- https://astral.sh/uv/install.sh | sh
else
  echo "curl or wget is required to install uv"
  exit 1
fi

# Ensure uv is discoverable in this shell session
export PATH="$HOME/.local/bin:$PATH"

# Sanity check
if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Try: ls -la $HOME/.local/bin and ensure PATH includes it."
  exit 1
fi

# Run dependency sync (must be in project directory)
uv sync
