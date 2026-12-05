#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin=${RAG_PYTHON:-.venv-rocm/bin/python}
if [[ -z ${RAG_PYTHON:-} && ! -x $python_bin ]]; then
    python_bin=.venv/bin/python
fi
if ! command -v -- "$python_bin" >/dev/null 2>&1; then
    printf 'Python not found: %s. Run uv sync first.\n' "$python_bin" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1
exec "$python_bin" ingest/build_chroma_db2.py "$@"
