import os
import numpy as np
import traci

import sim_get_set as sim_old
import vsl_controller as VSL
from simex.config.settings import SumoVsl


def sumo_cmd(seed_ID, model_path):
    sumo_binary = SumoVsl.sumo_path
    # Derive SUMO_HOME from the binary path if not already set (needed by traci)
    if not os.environ.get('SUMO_HOME'):
        os.environ['SUMO_HOME'] = str(os.path.dirname(os.path.dirname(sumo_binary)))
    seeds = [28815]
    rnd = seeds[seed_ID]
    sumo_command = [sumo_binary, "-c", model_path + "highway_model.sumocfg", "--seed", str(rnd), "--start", "1", "--quit-on-end", "1"]
    return sumo_command


def run_sumo(flat_mod_x, vsl_control):
    """One SUMO run at mainstream demand flat_mod_x; returns TTS [veh·h].

    With vsl_control the proportional controller sets the section 3 speed limit while the
    section 4 density is at or above activation_density; otherwise the limit stays at VSLmax.
    """
    modifier_list = [flat_mod_x] * 90
    print(f"Running sumo simulator, demand {flat_mod_x}, VSL control {'on' if vsl_control else 'off'}")
    TTSsim = 0
    step = 0
    sim_duration = 1.5  # [h]
    density_before = 0
    VSLmin = 60  # Min speed limit
    VSL_before = VSLmax = 120  # Max speed limit
    step_length = 0.25
    time_sample_TTSreward = 50  # [s]
    control_time_step = 150  # [s]
    activation_density = 25
    Kv_gain = 4.5
    Cv = 20

    VSLsection3 = VSL.VSLController("VSLsection3")
    model_path_simex = os.getenv('MODEL_PATH', f'{SumoVsl.model_path}/')
    sumoCmd = sumo_cmd(0, model_path_simex)
    traci.start(sumoCmd)

    while step < sim_duration * 3600 * (1 / step_length):
        traci.simulationStep()
        if step % (time_sample_TTSreward * (1 / step_length)) == 0 and step > 0:
            TTSsim += sim_old.GetNumberOfVeh.numVehNet() * (time_sample_TTSreward / 3600)
        if step % (control_time_step * (1 / step_length)) == 0 and step > 0:
            density_current = sim_old.GetCurrentDensity.section4()
            if vsl_control and density_current >= activation_density:
                VSL_before = VSLsection3.P(Kv_gain, density_current, density_before, VSL_before, Cv, VSLmax, VSLmin)
            else:
                VSL_before = VSLmax
            sim_old.SetSpeedLimit.section3(np.round(VSL_before / 3.6, 2))
            density_before = density_current
        if step % (60 * (1 / step_length)) == 0:
            flow = modifier_list[int((step * step_length) / 60)]
            sim_old.FlowDemand.set_mainstream_flow(flow, step, step_length)
            sim_old.FlowDemand.set_flow_on_ramp1(step, step_length)
            sim_old.FlowDemand.set_flow_on_ramp2(step, step_length)
        step += 1
    traci.close()
    return TTSsim


class Simulator:

    def sumo_simulator_vsl(flat_mod_x):
        return run_sumo(flat_mod_x, vsl_control=True)

    def sumo_simulator_novsl(flat_mod_x):
        return run_sumo(flat_mod_x, vsl_control=False)
