from src.models.vehicle_param import VehicleParams

def build_vehicle(cfg):
    veh_cfg = cfg["vehicle"]
    return VehicleParams(
        g=veh_cfg["g"],
        m=veh_cfg["m"],
        Iz=veh_cfg["Iz"],
        lf=veh_cfg["lf"],
        lr=veh_cfg["lr"],
        Caf=veh_cfg["Caf"],
        Car=veh_cfg["Car"],
        track_f=veh_cfg["track_f"],
        track_r=veh_cfg["track_r"],
        mju=veh_cfg["mju"],
    )