#!/usr/bin/env bash
# Build the matching source and relinking kit from the committed revision.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-target/packages}
mkdir -p "$out"
out=$(cd "$out" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
version=$(git show HEAD:Cargo.toml | python3 -c 'import sys,tomllib; print(tomllib.loads(sys.stdin.read())["package"]["version"])')
name="rawpuppy-$version-source"
git archive --prefix="$name/" HEAD | tar -xf - -C "$stage"
cd "$stage/$name"
mkdir -p .cargo
cargo vendor --locked --versioned-dirs crates > .cargo/config.toml
# Verify that a fresh Cargo home can resolve the full graph from the archive alone.
CARGO_HOME="$stage/empty-cargo-home" cargo metadata --offline --locked --format-version 1 >/dev/null
tar -czf "$stage/$name.tar.gz" -C "$stage" "$name"
mv "$stage/$name.tar.gz" "$out/"
