#!/usr/bin/env bash
# Builds a SimEx image with the given SUMO version and runs, in it, the simple VSL vs NOVSL
# comparison (default) or the test suite including the SUMO and MARL tests (tests).
#
# Usage, from any directory:
#   bash docker/run_sumo_docker.sh 1.20.0          # VSL vs NOVSL runs and figure
#   bash docker/run_sumo_docker.sh 1.21.0 tests    # pytest tests/ with this SUMO
#
# Results: runs/sumo-<version>/ and figures/vsl_vs_novsl_sumo-<version>.png (.pdf)
# The image is linux/amd64, where every eclipse-sumo version has a wheel; Apple Silicon runs it emulated.
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ] || { [ $# -eq 2 ] && [ "$2" != "tests" ]; }; then
  echo "Usage: bash docker/run_sumo_docker.sh <sumo-version> [tests]" >&2
  exit 1
fi
version="$1"
mode="${2:-compare}"

cd "$(dirname "$0")/.."
image="simex-sumo:${version}"

docker build --platform linux/amd64 -f docker/Dockerfile.sumo --build-arg SUMO_VERSION="$version" -t "$image" docker
# Runs as the calling user, so files written into the mounted repository belong to that user
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD":/simex "$image" bash /simex/docker/run_in_container.sh "$mode"
