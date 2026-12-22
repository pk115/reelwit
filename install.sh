#!/bin/sh
set -eu
base=$(dirname "$0")
exec "${PYTHON:-python3.12}" -X utf8 "$base/install.py" "$@"
