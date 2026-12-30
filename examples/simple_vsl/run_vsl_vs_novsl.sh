#!/usr/bin/env bash
# Runs SimEx for the simple VSL controller and the no-control baseline on the same SUMO model,
# then plots both with the ranges where VSL has lower TTS (figures/vsl_vs_novsl.png and .pdf).
# Uses the SUMO from sumo_config.ini; docker/run_sumo_docker.sh runs the same with a chosen SUMO version.
#
# Usage, from any directory:
#   bash examples/simple_vsl/run_vsl_vs_novsl.sh [--reuse-vsl] [--reuse-novsl] [--tolerance 12]
#
#   --reuse-vsl     use the newest existing simple_vsl run instead of running it again
#   --reuse-novsl   use the newest existing simple_novsl run instead of running it again
#   --tolerance     TTS difference [veh·h] below which VSL and NOVSL count as equal (default 12)
#
# Set PYTHON to choose the interpreter, e.g. PYTHON=.venv/bin/python.
set -euo pipefail

PYTHON="${PYTHON:-python}"
# A relative interpreter path is resolved from the calling directory, before the cd below
case "$PYTHON" in
  */*) PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")" ;;
esac
cd "$(dirname "$0")"
# SimEx calls plt.show() after each plot; a non-interactive backend keeps the runs from blocking
export MPLBACKEND=Agg

reuse_vsl=0
reuse_novsl=0
tolerance=12
while [ $# -gt 0 ]; do
  case "$1" in
    --reuse-vsl) reuse_vsl=1; shift ;;
    --reuse-novsl) reuse_novsl=1; shift ;;
    --tolerance) tolerance="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

# Newest results directory of instance $1 that contains a SimEx output CSV
latest_run() {
  local d
  for d in $(ls -dt results_dir_"$1"-* 2>/dev/null); do
    if compgen -G "$d/simex_output-$1-*.csv" > /dev/null; then
      echo "$d"
      return
    fi
  done
}

if [ "$reuse_vsl" -eq 0 ]; then
  echo "=== SimEx run: simple VSL ==="
  "$PYTHON" run_vsl_simple.py
fi
if [ "$reuse_novsl" -eq 0 ]; then
  echo "=== SimEx run: no control (NOVSL) ==="
  "$PYTHON" run_vsl_simple.py novsl
fi

vsl_dir="$(latest_run simple_vsl)"
novsl_dir="$(latest_run simple_novsl)"
if [ -z "$vsl_dir" ] || [ -z "$novsl_dir" ]; then
  echo "Missing a finished run: simple_vsl='${vsl_dir}' simple_novsl='${novsl_dir}'" >&2
  exit 1
fi
echo "VSL run:   $vsl_dir"
echo "NOVSL run: $novsl_dir"

plot_args=(
  "$(ls "$novsl_dir"/simex_output-simple_novsl-*.csv | sed -n 1p)"
  "$(ls "$vsl_dir"/simex_output-simple_vsl-*.csv | sed -n 1p)"
  --tolerance "$tolerance"
  --out ../../figures/vsl_vs_novsl.png
)
# The logger fitted-intervals pickles add the simulated runs to the plot when present
if compgen -G "$novsl_dir/logger-*-fitted_intervals-*.pkl" > /dev/null; then
  plot_args+=(--novsl-points "$(ls "$novsl_dir"/logger-*-fitted_intervals-*.pkl | sed -n 1p)")
fi
if compgen -G "$vsl_dir/logger-*-fitted_intervals-*.pkl" > /dev/null; then
  plot_args+=(--vsl-points "$(ls "$vsl_dir"/logger-*-fitted_intervals-*.pkl | sed -n 1p)")
fi

echo "=== Plot: VSL vs NOVSL ==="
"$PYTHON" plot_vsl_vs_novsl.py "${plot_args[@]}"
