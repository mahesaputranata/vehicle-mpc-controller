# Vehicle MPC Controller

> Model Predictive Control for autonomous vehicle lateral trajectory tracking using a dynamic bicycle model — implemented from scratch in Python.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## Overview

This project implements a **Model Predictive Controller (MPC)** for lateral motion control of a passenger vehicle, designed around a linearised dynamic bicycle model. The controller tracks reference trajectories — including lane changes, sine sweeps, and double lane changes — while respecting physical steering constraints.

The system architecture cleanly separates three concerns:

- **Prediction model** — linearised dynamic bicycle model (discretised state-space)
- **Optimisation** — Quadratic Programming (QP) solved via OSQP at each timestep
- **Plant simulation** — nonlinear bicycle model used as the ground-truth vehicle

This model-plant mismatch setup mirrors the architecture used in real-world **Hardware-in-the-Loop (HIL)** validation systems, where a simplified prediction model runs in the controller and a higher-fidelity plant model represents the physical vehicle.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    main.py (Entry Point)                 │
│   Config → Vehicle → Model → MPC → Trajectory → Sim     │
└──────────────────┬──────────────────────────────────────┘
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
┌─────────────┐       ┌────────────────┐
│ Speed       │       │ Trajectory     │
│ Planner     │       │ Selector       │
│ (Mark 1/2/3)│       │                │
└──────┬──────┘       └───────┬────────┘
       │                      │
       └──────────┬───────────┘
                  ▼
        ┌─────────────────┐
        │   Simulator     │◄──── NonlinearPlant (ground truth)
        │                 │
        │  k=0..N-1:      │
        │  ┌───────────┐  │
        │  │ Error     │  │
        │  │ Compute   │  │
        │  └─────┬─────┘  │
        │        ▼        │
        │  ┌───────────┐  │
        │  │ MPC       │  │     LinearBicycleModel (prediction)
        │  │ Controller│◄─┼────────────────────────────────────
        │  └─────┬─────┘  │
        │        ▼        │
        │  ┌───────────┐  │
        │  │ Plant     │  │
        │  │ Step      │  │
        │  └───────────┘  │
        └─────────────────┘
                  │
                  ▼
    ┌─────────────────────────┐
    │  Analysis + Logging     │
    │  RMSE · max error ·     │
    │  saturation ratio ·     │
    │  JSON run log           │
    └─────────────────────────┘
```

---

## Vehicle Model

The controller is parameterised for a **Mini Cooper S (F56)** with real manufacturer-derived values:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Mass (m) | 1367 kg | Kerb weight |
| Yaw inertia (Iz) | 3000 kg·m² | About vertical axis |
| Front axle (lf) | 1.1 m | CG to front axle |
| Rear axle (lr) | 1.4 m | CG to rear axle |
| Front cornering stiffness (Caf) | 19000 N/rad | Linearised tyre model |
| Rear cornering stiffness (Car) | 33000 N/rad | Linearised tyre model |

### State Vector

The lateral error model operates on a 4-state vector:

```
x = [e_y,  vy,  e_ψ,  r]
     │      │    │     └── yaw rate (rad/s)
     │      │    └──────── heading error (rad)
     │      └───────────── lateral velocity (m/s)
     └──────────────────── lateral position error (m)
```

---

## MPC Formulation

The controller solves a constrained Quadratic Program (QP) at each timestep over a receding horizon **N = 75 steps** (Ts = 0.02s → 1.5s lookahead).

### Cost Function

```
min  Σ [xₖᵀ Q xₖ + Δuₖᵀ R Δuₖ] + xₙᵀ S xₙ
ΔU
```

Where Q penalises lateral error and heading error, R penalises steering rate, and S is the terminal cost.

### Constraints

| Constraint | Value | Description |
|------------|-------|-------------|
| δ | ±30° (±0.524 rad) | Steering angle limit |
| Δδ/step | ±0.05 rad | Steering rate limit |
| a | −8.0 to +2.0 m/s² | Longitudinal acceleration |

### Augmented State Formulation

The controller uses an **augmented state** `[x; u_prev]` to track incremental control inputs (Δδ), which naturally enforces steering rate constraints and improves numerical conditioning.

### QP Solver

OSQP is used as the primary solver with automatic fallback to any available `qpsolvers` backend. The Hessian matrix undergoes **PSD projection** via eigenvalue decomposition before each solve to guarantee feasibility.

---

## Speed Planner

Three generations of speed planner were developed:

| Version | Approach | Notes |
|---------|----------|-------|
| Mark 1 | Curvature-based with preview window | Stable, conservative |
| Mark 2 | Preview distance-based lookahead | Smoother transitions |
| Mark 3 | Full kinodynamic constraints | Braking + acceleration aware |

The planner computes a safe longitudinal velocity profile from the reference path curvature, limiting lateral acceleration to a configurable maximum (default: 6.0 m/s²).

---

## Trajectories Tested

| Trajectory | Description | Stable Range |
|-----------|-------------|--------------|
| Sine lane change | Sinusoidal lateral reference | 5–10 m/s |
| Double lane change | ISO 3888-2 inspired | 5–8 m/s |
| Straight line | Disturbance rejection | All tested speeds |

> **Known limitation:** At initial longitudinal velocities above ~10 m/s, the linearised bicycle model accuracy degrades and tracking performance deteriorates. This is expected behaviour for a linearised model — a gain-scheduled or nonlinear MPC formulation would extend the stable operating range.

---

## Results

*(Plots to be added — trajectory tracking, lateral error, steering input, speed profile)*

---

## Project Structure

```
vehicle-mpc-controller/
├── src/
│   ├── config/
│   │   └── mini_cooper_s_mark2.yaml   # Vehicle + MPC parameters
│   ├── models/
│   │   ├── dynamic_bicycle_model.py   # Linear prediction model
│   │   └── nonlinear_plant.py         # High-fidelity plant
│   ├── controllers/
│   │   ├── mpc_controller.py          # QP-based MPC
│   │   └── speed_planner/
│   │       ├── speed_planner_mark1.py
│   │       ├── speed_planner_mark2.py
│   │       └── speed_planner_mark3.py
│   ├── factories/
│   │   ├── vehicle_factories.py
│   │   └── controller_factories.py
│   ├── simulation/
│   │   └── simulator.py               # Main simulation loop
│   ├── trajectories/
│   │   └── trajectory_selector.py
│   ├── visualization/
│   │   ├── animate.py
│   │   └── analysis_plots.py
│   └── utils/
│       ├── config_loader.py
│       ├── json_logger.py
│       └── reporting.py
├── runs/
│   └── mini_baseline/                 # Simulation outputs + logs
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

**Requirements:** Python 3.10+, NumPy, qpsolvers[osqp], PyYAML, Matplotlib

---

## Usage

```bash
python main.py
```

Configuration is loaded from `src/config/mini_cooper_s_mark2.yaml`. To change trajectory, speed planner version, or vehicle parameters, edit the YAML file directly.

---

## Relevance to Automotive Industry

This project directly exercises concepts used in production automotive software:

| This project | Industry equivalent |
|---|---|
| Linear bicycle model + QP MPC | ADAS lateral controller (e.g. lane centring, lane change assist) |
| Model-plant mismatch architecture | HIL (Hardware-in-the-Loop) validation setup |
| Speed planner with curvature preview | Predictive cruise control / speed profile planning |
| Constraint handling (δ, Δδ, a) | Actuator safety limits in production ECU software |
| Config-driven parameterisation | Variant management in automotive software (AUTOSAR-adjacent) |
| JSON run logging | Data logging for test validation and regression analysis |

---

## Author

**Mahesa Putra Nata**  
B.Eng. Electrical Engineering — University of Duisburg-Essen × University of Indonesia  
Research Assistant, Digital Signal Processing Group, UDE  
[LinkedIn](https://linkedin.com/in/mahesaputranata) · [GitHub](https://github.com/mahesaputranata)
