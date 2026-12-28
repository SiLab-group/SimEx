#!/usr/bin/env python3
"""
Simple VSL example: single SimEx run with a rule-based VSL controller.

Uses a proportional VSL controller (no MARL) to set speed limits based on
traffic density. The simulator sweeps traffic demand values and returns TTS.
`python run_vsl_simple.py novsl` runs the no-control baseline on the same model.

Configure paths via sumo_config.ini in this folder (see sumo_config_example.ini).
$SIMEX_SUMO_CONFIG, when set, points to the config instead.
"""

import os
import sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "../.."))
sys.path.insert(0, _here)

# The config next to this script applies from any working directory; SimEx reads it at import
_local_config = os.path.join(_here, "sumo_config.ini")
if not os.getenv("SIMEX_SUMO_CONFIG") and os.path.isfile(_local_config):
    os.environ["SIMEX_SUMO_CONFIG"] = _local_config

from simex import Simex
from simex.components.validator import Validator
from simex.components.modifier import Modifier
from simple_simulator import Simulator


if __name__ == '__main__':
    novsl = "novsl" in sys.argv[1:]
    instance_name = "simple_novsl" if novsl else "simple_vsl"
    simulator_function = Simulator.sumo_simulator_novsl if novsl else Simulator.sumo_simulator_vsl
    print(f"Running {instance_name} SimEx.")

    sim = Simex(instance_name=instance_name, smoothen=True)
    result_file = sim.run_simex(
        simulator_function=simulator_function,
        modifier=Modifier.modifierA,
        validator=Validator.local_exploration_validator_A,
        parallel=False
    )

    print(f"Done. Results: {result_file}")
