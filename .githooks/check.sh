#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

mode="full"
extra_flags=()
for arg in "$@"; do
  case "$arg" in
    --fast) mode="fast" ;;
    --offline) extra_flags+=(--offline) ;;
    *)
      echo "usage: $0 [--fast] [--offline]" >&2
      exit 2
      ;;
  esac
done

echo "[check] cargo fmt --check"
cargo fmt --check

if [[ "$mode" == "fast" ]]; then
  exit 0
fi

echo "[check] cargo clippy --locked --all-targets -- -D warnings"
cargo clippy --locked "${extra_flags[@]}" --all-targets -- -D warnings

echo "[check] cargo test --locked"
cargo test --locked "${extra_flags[@]}"
