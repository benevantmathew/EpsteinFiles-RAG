#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    --run|--dry-run) [[ $# == 1 ]] || { printf 'Expected one option.\n' >&2; exit 2; } ;;
    ''|-h|--help) printf 'Usage: bash setup/download_dataset.sh --run | --dry-run\n'; exit 0 ;;
    *) printf 'Use --help for usage.\n' >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if command -v hf >/dev/null 2>&1; then
    cli=(hf)
elif [[ -x .venv/bin/hf ]]; then
    cli=(.venv/bin/hf)
elif command -v uvx >/dev/null 2>&1; then
    cli=(uvx --from huggingface_hub hf)
else
    printf 'Install hf or uvx before downloading the dataset.\n' >&2
    exit 1
fi

options=()
if [[ "$1" == --dry-run ]]; then
    options+=(--dry-run)
fi

"${cli[@]}" download teyler/epstein-files-20k EPS_FILES_20K_NOV2025.txt \
    --repo-type dataset --local-dir data/epstein-files-20k "${options[@]}"

if [[ "$1" == --run ]]; then
    test -s data/epstein-files-20k/EPS_FILES_20K_NOV2025.txt
fi
