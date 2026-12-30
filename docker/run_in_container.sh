#!/usr/bin/env bash
# Runs inside the SUMO container.
#   compare (default): simple VSL and NOVSL SimEx runs, then the comparison plot.
#     Runs go to /simex/runs/sumo-<version>/, the figure to /simex/figures/vsl_vs_novsl_sumo-<version>.png.
#   tests: pytest /simex/tests with this SUMO, including the SUMO and MARL simulator tests.
#     Test output goes to /simex/runs/sumo-<version>-tests/.
set -euo pipefail

mode="${1:-compare}"

sumo_bin="$(python -c 'import sumo, os; print(os.path.join(os.path.dirname(sumo.__file__), "bin", "sumo"))')"
"$sumo_bin" --version | sed -n 1p

cat > /tmp/simex_docker_sumo.ini <<EOF
[SUMO]
MODEL_PATH = /simex/model_MD/
SUMO_PATH = ${sumo_bin}

[MARL]
RESULTS_PATH = /simex/marl_training_file/
MODEL_PATH = /simex/marl_model_MD/
EOF
export SIMEX_SUMO_CONFIG=/tmp/simex_docker_sumo.ini

tag="sumo-${SUMO_VERSION}"

if [ "$mode" = "tests" ]; then
  test_dir="/simex/runs/${tag}-tests"
  mkdir -p "$test_dir"
  cd "$test_dir"
  echo "=== pytest (${tag}) ==="
  python -m pytest /simex/tests -q -p no:cacheprovider
  exit
fi

run_dir="/simex/runs/${tag}"
mkdir -p "$run_dir"
cd "$run_dir"

echo "=== SimEx run: simple VSL (${tag}) ==="
python /simex/examples/simple_vsl/run_vsl_simple.py
echo "=== SimEx run: no control (${tag}) ==="
python /simex/examples/simple_vsl/run_vsl_simple.py novsl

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
vsl_dir="$(latest_run simple_vsl)"
novsl_dir="$(latest_run simple_novsl)"
if [ -z "$vsl_dir" ] || [ -z "$novsl_dir" ]; then
  echo "Missing a finished run in ${run_dir}: simple_vsl='${vsl_dir}' simple_novsl='${novsl_dir}'" >&2
  exit 1
fi
echo "VSL run:   ${run_dir}/${vsl_dir}"
echo "NOVSL run: ${run_dir}/${novsl_dir}"

plot_args=(
  "$(ls "$novsl_dir"/simex_output-simple_novsl-*.csv | sed -n 1p)"
  "$(ls "$vsl_dir"/simex_output-simple_vsl-*.csv | sed -n 1p)"
  --tolerance 12
  --out "/simex/figures/vsl_vs_novsl_${tag}.png"
)
# The logger fitted-intervals pickles add the simulated runs to the plot when present
if compgen -G "$novsl_dir/logger-*-fitted_intervals-*.pkl" > /dev/null; then
  plot_args+=(--novsl-points "$(ls "$novsl_dir"/logger-*-fitted_intervals-*.pkl | sed -n 1p)")
fi
if compgen -G "$vsl_dir/logger-*-fitted_intervals-*.pkl" > /dev/null; then
  plot_args+=(--vsl-points "$(ls "$vsl_dir"/logger-*-fitted_intervals-*.pkl | sed -n 1p)")
fi

echo "=== Plot (${tag}) ==="
python /simex/examples/simple_vsl/plot_vsl_vs_novsl.py "${plot_args[@]}"
