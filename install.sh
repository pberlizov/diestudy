#!/bin/sh
# Installs diestudy on a Mac or Linux computer, for this user only:
#   uv, a small program from Astral that installs Python tools (skipped when uv is already installed);
#   diestudy with PyTorch, and its trained networks (131 MB), each checked against its checksum;
#   a "Die study" icon on the desktop, which opens diestudy in the browser.
# Run it in Terminal with:
#   curl -LsSf https://raw.githubusercontent.com/pberlizov/diestudy/v0.4.1/install.sh | sh
set -eu

VERSION=0.4.1
WHEEL="${DIESTUDY_WHEEL:-https://github.com/pberlizov/diestudy/releases/download/v$VERSION/diestudy-$VERSION-py3-none-any.whl}"
EXTRAS="${DIESTUDY_EXTRAS-[deep]}"

UV="$(command -v uv 2>/dev/null || true)"
if [ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ]; then
    UV="$HOME/.local/bin/uv"
fi
if [ -z "$UV" ]; then
    echo "Installing uv."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    UV="$HOME/.local/bin/uv"
fi

echo "Installing diestudy $VERSION. The first install downloads Python and PyTorch, which takes a few minutes."
"$UV" tool install --force --python 3.12 "diestudy$EXTRAS @ $WHEEL"
BIN="$("$UV" tool dir --bin)"
"$UV" tool update-shell >/dev/null 2>&1 || true

echo "Downloading the trained networks."
"$BIN/diestudy" weights fetch
"$BIN/diestudy" shortcut

echo
echo "diestudy is installed. Double-click Die study on your desktop to start,"
echo "or type diestudy in a new Terminal window."
