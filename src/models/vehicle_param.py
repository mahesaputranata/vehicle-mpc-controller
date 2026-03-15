from dataclasses import dataclass

@dataclass
class VehicleParams:
    g: float
    m: float
    Iz: float
    lf: float            
    lr: float            
    Caf: float          
    Car: float           
    track_f: float
    track_r: float
    mju: float          

@dataclass
class MPCParams:
    Ts: float
    hz: int              
    Qpsi: float
    QY: float
    R: float
    ddelta_min: float = -0.15
    ddelta_max: float = 0.15
    delta_min: float = -0.5236
    delta_max: float = 0.5236

@dataclass
class VizParams:
    lane_width: float = 3.5
    half_w: float = 0.80
    wheel_len: float = 0.60
