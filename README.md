# Vehicle MPC Controller

> Model Predictive Control for autonomous vehicle lateral trajectory tracking using a dynamic bicycle model — implemented from scratch in Python.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Tests](https://img.shields.io/badge/Tests-71%20passed-brightgreen)

---

## Overview

This project implements a Model Predictive Controller (MPC) for lateral motion control of a passenger vehicle, designed around a linearised dynamic bicycle model. The controller tracks reference trajectories — including lane changes, sine sweeps, and double lane changes — while respecting physical steering and actuator constraints.

The system architecture cleanly separates three concerns:

- **Prediction model** — linearised dynamic bicycle model (discretised state-space)
- **Optimisation** — Quadratic Programming (QP) solved via OSQP at each timestep
- **Plant simulation** — nonlinear bicycle model used as the ground-truth vehicle

This model-plant mismatch setup mirrors the architecture used in real-world **Hardware-in-the-Loop (HIL)** validation systems, where a simplified prediction model runs in the controller and a higher-fidelity plant model represents the physical vehicle.

---

## System Architecture

### Top-level pipeline

![Architecture](assets/mpc_system_architecture.svg)

### MPC control loop

![Architecture](assets/mpc_control_loop.svg)

---

## Vehicle Model

The controller is parameterised for a **Mini Cooper S (F56)** with real manufacturer-derived values:

| Parameter | Symbol | Value | Description |
|-----------|--------|-------|-------------|
| Mass | m | 1367 kg | Kerb weight |
| Yaw inertia | Iᴢ | 3000 kg·m² | About vertical axis |
| CG to front axle | lf | 1.1 m | Longitudinal distance |
| CG to rear axle | lr | 1.4 m | Longitudinal distance |
| Front cornering stiffness | Cαf | 19000 N/rad | Linearised tyre model |
| Rear cornering stiffness | Cαr | 33000 N/rad | Linearised tyre model |

### Continuous-time lateral dynamics

The linearised lateral dynamics are derived from the dynamic bicycle model:

```
ẏ_dot  = -(Cαf + Cαr)/(m·vx) · vy
         + [-vx - (Cαf·lf - Cαr·lr)/(m·vx)] · ψ_dot
         + (Cαf/m) · δ

ψ_ddot = -(Cαf·lf - Cαr·lr)/(Iz·vx) · vy
         - (Cαf·lf² + Cαr·lr²)/(Iz·vx) · ψ_dot
         + (Cαf·lf/Iz) · δ
```

Discretised via forward Euler:

```
Ad = I + Ts · A       Bd = Ts · B
```

### State vector

```
x = [ e_y,  vy,   e_ψ,   r  ]
      │      │     │      └── yaw rate           (rad/s)
      │      │     └───────── heading error       (rad)
      │      └─────────────── lateral velocity    (m/s)
      └────────────────────── lateral pos. error  (m)
```

---

## MPC Formulation

The controller solves a constrained Quadratic Program at each timestep over a receding horizon of **N = 75 steps** (Ts = 0.02 s → 1.5 s lookahead).

### Cost function

```
        N-1
min  J = Σ  [ xₖᵀ Q xₖ + Δuₖᵀ R Δuₖ ]  +  xₙᵀ S xₙ
ΔU      k=0
```

Where:
- `Q` — state cost, penalising lateral error `e_y` and heading error `e_ψ`
- `R` — input cost, penalising steering rate `Δδ`
- `S` — terminal cost matrix (= Q)

Tuned weights:

```
Q = diag(2000, 20, 5000, 50)      ← [e_y, vy, e_ψ, r]
R = diag(1000)                    ← [Δδ]
```

### Augmented state formulation

To handle incremental control inputs and enforce rate constraints implicitly:

```
x_aug = [ x ]     A_aug = [ Ad   Bd ]     B_aug = [ Bd ]
        [ u ]              [  0    I ]              [  I ]
```

### Constraint set

| Constraint | Bounds | Description |
|------------|--------|-------------|
| Steering angle δ | ±0.524 rad (±30°) | Physical steering lock |
| Steering rate Δδ | ±0.05 rad/step | Actuator slew limit |
| Acceleration a | −8.0 to +2.0 m/s² | Braking and drive limits |

### QP solve

```
min   ½ · ΔUᵀ Hdb ΔU  +  fᵀ ΔU
ΔU

s.t.  G · ΔU  ≤  h
```

The Hessian `Hdb` undergoes PSD projection before each solve to guarantee feasibility:

```python
w, V = np.linalg.eigh(Hdb)
w    = np.maximum(w, 1e-6)      # clamp negative eigenvalues
Hdb  = (V * w) @ V.T            # reconstruct as PSD
```

---

## Speed Planner

Three generations of longitudinal speed planner were developed:

| Version | Strategy | Characteristic |
|---------|----------|----------------|
| Mark 1 | Curvature-based · preview window | Stable, conservative |
| Mark 2 | Preview distance · look-ahead | Smoother transitions |
| Mark 3 | Full kinodynamic constraints | Braking + acceleration aware |

Curvature is estimated from the reference heading gradient, and a safe speed is derived by inverting the lateral acceleration limit:

```
κ      = dψ / ds

v_safe = √( a_lat_max / (|κ| + ε) )

v_cmd  = min( v_nominal,  v_safe )
```

Default: `a_lat_max = 6.0 m/s²`

---

## Trajectories Tested

| Trajectory | Description | Stable range |
|-----------|-------------|--------------|
| Sine lane change | Sinusoidal lateral reference | 5–10 m/s |
| Double lane change | ISO 3888-2 inspired manoeuvre | 5–8 m/s |
| Straight line | Disturbance rejection baseline | All tested speeds |

> **Known limitation:** Above ~10 m/s, linearised model accuracy degrades and tracking performance deteriorates. This is expected — a gain-scheduled or nonlinear MPC formulation would extend the stable operating envelope.

---

## Results

### Junction 90° — 5 m/s 

The most demanding single-manoeuvre test — a 90° right angle 
junction at 5 m/s. The controller achieves RMSE = 0.0243 m 
(2.4 cm) lateral error through the full manoeuvre.

![Demo](assets/results/junction_90/junction_90_5_m_s.gif)

#### Path tracking
![Path Tracking](assets/results/junction_90/path_tracking_90.png)

#### Lateral error — RMSE = 0.0243 m
![Lateral Error](assets/results/junction_90/lateral_error_90.png)

#### Steering angle
![Steering Angle](assets/results/junction_90/steering_angle_90.png)

#### Tracking error map
![Error Map](assets/results/junction_90/tracking_error_map_90.png)

---

### Sine lane change — 5 m/s 

Standard ADAS sinusoidal lane change. The controller tracks 
well for the first 60 m before linearisation error accumulates 
at sustained lateral oscillation — RMSE = 1.17 m overall.

> This is expected behaviour for a fixed-point linearised model.
> A gain-scheduled or nonlinear MPC formulation would extend 
> the stable operating range.

---

## Test Suite

Automated test suite with **71 tests across 4 modules:**

```bash
pip install pytest pytest-cov
pytest                    # run all tests
pytest --cov=src          # with coverage report
```

| Module | Tests | What is validated |
|--------|-------|-------------------|
| `test_bicycle_model.py` | 14 | Matrix shape, finite values, physical consistency |
| `test_mpc_controller.py` | 17 | Hessian PSD, constraint compliance, edge cases |
| `test_speed_planner.py` | 16 | Curvature, speed limits, smoothing behaviour |
| `test_simulator_error.py` | 24 | Geometric error projection, heading wrapping |

---

## Project Structure

```
vehicle-mpc-controller/
├── src/
│   ├── config/
│   │   └── mini_cooper_s_mark2.yaml     # Vehicle + MPC parameters
│   ├── models/
│   │   ├── dynamic_bicycle_model.py     # Linear prediction model
│   │   └── nonlinear_plant.py           # High-fidelity plant
│   ├── controllers/
│   │   ├── mpc_controller.py            # QP-based MPC
│   │   └── speed_planner/
│   │       ├── speed_planner_mark1.py
│   │       ├── speed_planner_mark2.py
│   │       └── speed_planner_mark3.py
│   ├── factories/
│   │   ├── vehicle_factories.py
│   │   └── controller_factories.py
│   ├── simulation/
│   │   └── simulator.py
│   ├── trajectories/
│   │   └── trajectory_selector.py
│   ├── visualization/
│   │   ├── animate.py
│   │   └── analysis_plots.py
│   └── utils/
│       ├── config_loader.py
│       ├── json_logger.py
│       └── reporting.py
├── assets/
│   ├── mpc_system_architecture.png
│   ├── mpc_control_loop.png
│   └── results/
│       └── sine_lane_change/
│           ├── sine_lane_change_5m_s.gif
│           ├── path_tracking_xy.png
│           ├── lateral_error_ey.png
│           ├── steering_angle.png
│           └── error_map.png
|       └── junction_90/  
|           ├── junction_90_5_m_s.gif
|           ├── path_tracking_90.png        
|           ├── lateral_error_90.png
|           ├── steering_angle_90.png
|           └── tracking_error_map_90.png
|
├── runs/
│   └── mini_baseline/
├── tests/
│   ├── conftest.py
│   ├── test_bicycle_model.py
│   ├── test_mpc_controller.py
│   ├── test_speed_planner.py
│   └── test_simulator_error.py
├── pytest.ini
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/mahesaputranata/vehicle-mpc-controller.git
cd vehicle-mpc-controller
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, NumPy, SciPy, qpsolvers\[osqp\], PyYAML, Matplotlib

---

## Usage

```bash
python main.py
```

Configuration is loaded from `src/config/mini_cooper_s_mark2.yaml`. To switch trajectory, speed planner version, or vehicle parameters, edit the YAML directly — no code changes required.

---

## Relevance to Automotive Industry

| This project | Industry equivalent |
|---|---|
| Linear bicycle model + QP MPC | ADAS lateral controller (lane centring, lane change assist) |
| Model-plant mismatch architecture | HIL (Hardware-in-the-Loop) validation setup |
| Speed planner with curvature preview | Predictive cruise control / speed profile planning |
| Constraint handling (δ, Δδ, a) | Actuator safety limits in production ECU software |
| Config-driven parameterisation | Variant management in automotive software (AUTOSAR-adjacent) |
| JSON run logging | Data logging for test validation and regression analysis |
| 71-test automated suite | Software validation — ISO 26262 spirit |

---

## Author

**Mahesa Putranata**
B.Eng. Electrical Engineering — University of Duisburg-Essen × University of Indonesia
Research Assistant, Digital Signal Processing Group, UDE

[LinkedIn](https://linkedin.com/in/mahesaputranata) · [GitHub](https://github.com/mahesaputranata)
