#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY_VENV="$ROOT_DIR/venv/bin/python"

if [ -x "$PY_VENV" ]; then
  PY="$PY_VENV"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  PY="$(command -v python)"
fi

cd "$ROOT_DIR"
mkdir -p generated
"$PY" -m grpc_tools.protoc -I./protos --python_out=./generated --grpc_python_out=./generated protos/services.proto 