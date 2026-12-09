# src/controllers/delay_compensation.py
"""
Actuator-delay compensation by state prediction.

With a transport delay of d control periods, the steering command computed
now acts on the vehicle d steps later. The MPC should therefore start its
prediction from the state the vehicle will have *when the command arrives*,
not from the state measured now. The commands that will act in between are
known (the controller issued them), so the future state can be predicted with
the controller's own model:

    x_{k+i+1} = Ad x_{k+i} + Bd delta_{k-d+i} + w_i,    i = 0 .. d-1

where w_i carries the path curvature: the heading error evolves as
e_psi' = r - r_ref, so w_i = [0, 0, -Ts * r_ref,i, 0]. (The MPC's own
prediction model omits this term because curvature enters it as a yaw-rate
reference instead; over the short delay window the explicit term matters.)

This is the discrete-time equivalent of a Smith predictor: on the nominal
model it removes the delay from the closed-loop characteristic equation.
"""

from __future__ import annotations

import numpy as np

from src.controllers.mpc_controller import lateral_error_model_discrete


def predict_through_delay(x_lat, commands_in_flight, r_ref, vx_model, veh, Ts):
    """
    Parameters
    ----------
    x_lat : (4,) measured error state [e_y, vy, e_psi, r]
    commands_in_flight : sequence of steering commands, oldest first; these are
        the commands the actuator will apply during the next len() steps
    r_ref : (len(commands_in_flight),) reference yaw rate over those steps
    vx_model : speed used for the prediction model
    """
    x = np.asarray(x_lat, float).copy()
    cmds = np.asarray(commands_in_flight, float).ravel()
    if cmds.size == 0:
        return x
    Ad, Bd = lateral_error_model_discrete(vx_model, veh, Ts)
    r_ref = np.asarray(r_ref, float).ravel()
    for i, delta in enumerate(cmds):
        x = Ad @ x + Bd[:, 0] * delta
        x[2] -= Ts * r_ref[i]
    return x
