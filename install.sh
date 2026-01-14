#!/bin/bash

# use curl -LsSf https://astral.sh/uv/install.sh | sh or wget -qO- https://astral.sh/uv/install.sh | sh to install uv depending on which one is available
if command -v curl &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
elif command -v wget &> /dev/null; then
    wget -qO- https://astral.sh/uv/install.sh | sh
else
    echo "curl or wget is required to install uv"
    exit 1
fi

uv sync