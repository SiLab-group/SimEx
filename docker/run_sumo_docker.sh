#!/usr/bin/env bash
# Builds SimEx images with a chosen SUMO version and runs, in them:
#   compare  the simple VSL vs NOVSL comparison, default SUMO 1.20.0 (reproduces the WSC 2026 paper)
#   tests    the test suite, default once with SUMO 1.20.0 and once with 1.21.0. The simulator tests
#            compare exact TTS values and run only with the version they were recorded with:
#            simple VSL with 1.20.0, MARL with 1.21.0, the same as in CI.
#
# Usage, from any directory:
#   bash docker/run_sumo_docker.sh                   # compare with 1.20.0, then tests with 1.20.0 and 1.21.0
#   bash docker/run_sumo_docker.sh compare [version] # VSL vs NOVSL runs and figure
#   bash docker/run_sumo_docker.sh tests [version]   # pytest tests/
#
# Results: runs/sumo-<version>/, runs/sumo-<version>-tests/ and figures/vsl_vs_novsl_sumo-<version>.png (.pdf)
# The images are linux/amd64, where every eclipse-sumo version has a wheel; Apple Silicon runs them emulated.
set -euo pipefail

COMPARE_SUMO_VERSION=1.20.0
TESTS_SUMO_VERSIONS=(1.20.0 1.21.0)

usage() {
  echo "Usage: bash docker/run_sumo_docker.sh [compare|tests] [sumo-version]" >&2
  exit 1
}

cd "$(dirname "$0")/.."

# Builds the image for SUMO version $2 and runs mode $1 in it
run_mode() {
  local mode="$1" version="$2" image="simex-sumo:$2"
  echo "##### ${mode} with SUMO ${version} #####"
  docker build --platform linux/amd64 -f docker/Dockerfile.sumo --build-arg SUMO_VERSION="$version" -t "$image" docker
  # Runs as the calling user, so files written into the mounted repository belong to that user
  docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD":/simex "$image" bash /simex/docker/run_in_container.sh "$mode"
}

# Runs the tests with SUMO version $1, or with each of TESTS_SUMO_VERSIONS; reports all failing versions
run_tests() {
  local versions=("$@") failed=() version
  [ ${#versions[@]} -gt 0 ] || versions=("${TESTS_SUMO_VERSIONS[@]}")
  for version in "${versions[@]}"; do
    run_mode tests "$version" || failed+=("$version")
  done
  if [ ${#failed[@]} -gt 0 ]; then
    echo "Tests failed with SUMO ${failed[*]}" >&2
    return 1
  fi
}

case "${1:-all}" in
  all)
    [ $# -le 1 ] || usage
    run_mode compare "$COMPARE_SUMO_VERSION"
    run_tests
    ;;
  compare)
    [ $# -le 2 ] || usage
    run_mode compare "${2:-$COMPARE_SUMO_VERSION}"
    ;;
  tests)
    [ $# -le 2 ] || usage
    run_tests ${2:+"$2"}
    ;;
  *)
    usage
    ;;
esac
