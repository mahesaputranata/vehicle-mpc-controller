# Model Predictive Control for Vehicle Lateral Trajectory Tracking

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Tests](https://img.shields.io/badge/Tests-71%20passed-brightgreen)

---
# Overview

A 4-state error-frame linear MPC controlling a 6-state nonlinear vehicle plant, with comparative regime analysis across four trajectory types and two speed-planning architectures.
> Implemented and evaluated using a Mini Cooper S (F56)-inspired parameter set. Identifies four distinct physical bottlenecks (below-limit, tire-friction-limited, step-change geometry, steering-authority-limited) and demonstrates that the choice of velocity-planning strategy depends on which bottleneck is active.

<table>
  <tr>
    <th>Mark 1 — Local-Braking Planner</th>
    <th>Mark 2 — Preview-Based Planner</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/long_wavy_inter_model_1/animation__long-wavy__model-1__12mps.gif" width="100%">
    </td>
    <td>
      <img src="assets/results/long_wavy_inter_model_2/animation__long-wavy__model-2__12mps.gif" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center"><b>RMSE e_y = 2.525 m</b><br>Steering saturation: 22.5%</td>
    <td align="center"><b>RMSE e_y = 0.594 m</b><br>Steering saturation: 0.0%</td>
  </tr>
</table>

---

## Key Findings

Two velocity-planning variants were compared on the same MPC controller and the same nonlinear plant:

- **Mark 1:** instantaneous curvature-based planner (no preview lookahead, light smoothing α=0.3)
- **Mark 2**: preview-based planner (smooths velocity over a 70 m lookahead window)

The comparison reveals that **neither planner is universally superior**. The right choice depends on trajectory characteristics:

| Regime | Trajectory | Bottleneck | Better planner | RMSE improvement |
|---|---|---|---|---|
| Below-limit | Sinusoidal (any vx) | None | Tie (identical results) | — |
| Tire-friction-limited | Long wavy highway, vx=12 | Front tire saturation | Mark 2 | **4.3× better** (0.59 m vs 2.52 m) |
| Step-change geometry | 90° junction (any vx) | Discrete corner timing | Mark 1 | **4.6× better** (0.94 m vs 4.30 m at vx=12) |
| Steering-authority-limited | Aggressive wavy, vx=4 | δ_max actuator range | Tie (~22% saturation both) | — |

This regime analysis motivates a **hybrid or trajectory-aware planner**, since no single architecture handles all geometries.

---

## System Architecture
The system uses two distinct vehicle models for two distinct purposes:

<p align="center">
  <img src="assets/closed_loop_architecture.svg" width="350">
</p>

<p align="center">
  <sub><b>Closed-loop architecture:</b> 6-state nonlinear plant projected into a 4-state lateral-error MPC.</sub>
</p>

- **Plant model** (`nonlinear_plant.py`) — 6-state nonlinear bicycle model in body + global frame. State: `[ẋ, ẏ, ψ, ψ̇, X, Y]`. Used as ground-truth simulation. Trigonometric coupling on δ and ψ, body-frame Coriolis terms    (ψ̇·ẏ, ψ̇·ẋ), and global-frame position kinematics are fully nonlinear.    Tire forces use linear cornering stiffness with slip-angle saturation at    ±0.35 rad as a coarse stand-in for the friction-limit cutoff (a full    Pacejka model is left as future work). Integrated with 30 forward-Euler    sub-steps per control period for accuracy beyond the 20 ms control rate.


- **Prediction model** (`mpc_controller.py:lateral_error_model_discrete`) —    4-state linear bicycle model in error frame. State: `[e_y, vy, e_ψ, r]`,    single input δ. Forward Euler discretization at Ts = 20 ms, prediction    horizon of 75 steps (1.5 s). Operating in error coordinates means the    controller solves the same regulation problem (drive errors to zero)    regardless of where the vehicle is on the path — the path geometry is    absorbed into the projection step rather than into the model itself.

The two models are connected by a projection step at every timestep:

```
plant 6-state ──▶ project to error coords ──▶ 4-state MPC ──▶ δ command
     ▲                                                          │
     └──────────── plant integrates δ ◀─────────────────────────┘
```

At each timestep, the plant's 6-state is projected into 4-state error coordinates via the path-relative transformation:
```
e_y   = -sin(ψ_ref) · (X - X_ref) + cos(ψ_ref) · (Y - Y_ref)
e_ψ   = atan2(sin(ψ - ψ_ref), cos(ψ - ψ_ref))
```
The MPC solves for steering increments Δδ, the plant integrates full nonlinear dynamics under that command, and the loop continues. The longitudinal channel is controlled by a separate proportional speed controller.

---

## Mathematical Formulation

The MPC solves a quadratic program at each timestep:

```
min  (1/2) ΔU^T H ΔU + f^T ΔU
ΔU
s.t. δ_min ≤ δ_k ≤ δ_max     (steering angle, propagated across horizon)
     Δδ_min ≤ Δδ_k ≤ Δδ_max  (steering rate, per step)
```

The state is augmented with the previous control to handle Δu formulation:
```
x_aug = [e_y, vy, e_ψ, r, δ_prev]^T
```

The cost penalizes tracking error (Q on stage cost, S on terminal) and control effort (R):
```
Q = diag(2000, 20, 5000, 50)   # heavy weights on e_y and e_ψ
R = 1000                        # smoothing on Δδ
```

The reference design treats curvature as a feedforward via the yaw-rate channel:
```
r_seq[k] = [0, 0, 0, ψ̇_ref(k)]
```
This regulates `e_y, vy, e_ψ` to zero while tracking the reference yaw rate. Steady-state sideslip is permitted because the weight on vy is 100× lower than on e_y.

---

## Constraints

| Constraint | Value | Where enforced |
|---|---|---|
| Steering angle | δ ∈ [−π/6, +π/6] | QP (propagated) + post-clamp |
| Steering rate | Δδ ∈ [−0.05, +0.05] rad/step | QP (per-step box) + post-clamp |
| Longitudinal accel | a ∈ [−8, +2] m/s² | Static post-clamp on speed controller |
| Lateral accel | a_lat ≤ 4.0 m/s² | Indirect, via velocity reference shaping in speed planner |
| Tire slip angle (plant) | α ∈ [−0.35, +0.35] rad | Approximate friction-limit cutoff |
| Longitudinal velocity | ẋ ∈ [1, 40] m/s | Plant numerical bounds (division-by-zero safety, integration sanity) |

**Constraints derived but not implemented in the current system** (left as future work):
- Dynamic longitudinal acceleration constraint based on current Fyf, sin(δ), ψ̇·ẏ, μg
- Lateral velocity bounds (dynamic ±0.17·ẋ and static ±3 m/s)
- Longitudinal acceleration rate Δa

---

## Evaluation

All scenarios run for 20 seconds at Ts = 20 ms (1001 timesteps), with the plant integrated via 30 sub-steps per control period for accurate dynamics. Diagnostic counters track:

- **Steering saturation ratio** — fraction of timesteps where |δ| ≥ 0.99 · δ_max
- **Tire slip-clip count** — number of plant sub-steps where slip angle reached ±0.35 rad (front and rear separately)
- **Acceleration safety-clip count** — number of plant sub-steps where ẍ, ÿ, or ψ̈ exceeded numerical safety bounds
- **QP Hessian minimum eigenvalue** — first-call check that the PSD projection is operating only on floating-point noise

### Master results table

All 14 scenarios. Velocity ranges show how each planner shapes the reference.

| Trajectory | vx (m/s) | Planner | RMSE_e_y (m) | δ saturation | Slip clips (front) | x_dot_ref range |
|---|---|---|---|---|---|---|
| Sinusoidal | 8 | Mark 1 | 0.522 | 0.0% | 0 | [8.00, 8.00] |
| Sinusoidal | 8 | Mark 2 | 0.522 | 0.0% | 0 | [8.00, 8.00] |
| Sinusoidal | 12 | Mark 1 | 0.205 | 0.0% | 0 | [12.00, 12.00] |
| Sinusoidal | 12 | Mark 2 | 0.205 | 0.0% | 0 | [12.00, 12.00] |
| Long wavy | 8 | Mark 1 | 0.250 | 0.0% | 0 | [8.00, 8.00] |
| Long wavy | 8 | Mark 2 | 0.250 | 0.0% | 0 | [8.00, 8.00] |
| Long wavy | 12 | Mark 1 | **2.525** | **22.5%** | **6115** | [8.66, 12.00] |
| Long wavy | 12 | Mark 2 | **0.594** | 0.0% | 0 | [8.68, 11.45] |
| 90° junction | 8 | Mark 1 | **0.329** | 1.9% | 0 | [5.66, 8.00] |
| 90° junction | 8 | Mark 2 | **1.597** | 8.4% | 157 | [5.66, 8.00] |
| 90° junction | 12 | Mark 1 | **0.943** | 5.1% | 0 | [5.66, 12.00] |
| 90° junction | 12 | Mark 2 | **4.297** | 14.9% | 272 | [5.66, 12.00] |
| Aggressive wavy | 4 | Mark 1 | 1.280 | 23.5% | 0 | [3.56, 4.00] |
| Aggressive wavy | 4 | Mark 2 | 1.163 | 21.6% | 0 | [3.94, 4.00] |

Acceleration safety-clip count was 0 across all 14 scenarios, indicating the dynamics integration never produced unphysical accelerations even at saturation. The Hessian's minimum eigenvalue stayed at +1000 across all operating points, confirming numerical robustness of the QP construction.

---

## Regime Analysis

### Regime 1: Below-limit (sinusoidal at all tested speeds)
This scenario represents the below-limit regime.  

<table>
  <tr>
    <th width="700">Mark 1 — Local-Braking Planner</th>
  </tr>
  <tr>
    <td align="center" width="700">
      <img src="assets/results/sine_wave_model_1/animation__sine-wave__model-1__default__8mps.gif" width="700">
    </td>
  </tr>
</table>

#### Path Tracking

<table>
  <tr>
    <th width="700">Mark 1</th>
  </tr>
  <tr>
    <td align="center" width="700">
      <img src="assets/results/sine_wave_model_1/path-tracking__sine-wave__model-1__default__8mps.png" width="700">
    </td>
  </tr>
</table>

#### Tracking Error Map

<table>
  <tr>
    <th width="700">Mark 1</th>
  </tr>
  <tr>
    <td align="center" width="700">
      <img src="assets/results/sine_wave_model_1/error-map__sine-wave__model-1__default__8mps.png" width="700">
    </td>
  </tr>
</table>

<p align="center">
  <sub><i>Only Mark 1 is shown — at this curvature and speed, both planners produce bit-for-bit identical references and trajectories.</i></sub>
</p>

Peak lateral acceleration demand is ~3.3 m/s² at both vx=8 and vx=12 — below the planner's a_lat_max of 4.0 m/s². Both planners produce identical constant-velocity references (8.00 m/s or 12.00 m/s). Closed-loop trajectories are **bit-for-bit identical** between Mark 1 and Mark 2. This serves as a control case demonstrating that planner divergence in other scenarios arises specifically from binding velocity constraints.

### Regime 2: Tire-friction-limited (long wavy highway, vx=12)

Same MPC controller and nonlinear plant, different speed planner.

<table>
  <tr>
    <th>Mark 1 — Local-Braking Planner</th>
    <th>Mark 2 — Preview-Based Planner</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/long_wavy_inter_model_1/animation__long-wavy__model-1__12mps.gif" width="100%">
    </td>
    <td>
      <img src="assets/results/long_wavy_inter_model_2/animation__long-wavy__model-2__12mps.gif" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center"><b>RMSE e_y = 2.525 m</b><br>Steering saturation: 22.5%</td>
    <td align="center"><b>RMSE e_y = 0.594 m</b><br>Steering saturation: 0.0%</td>
  </tr>
</table>

#### Path Tracking

<table>
  <tr>
    <th>Mark 1</th>
    <th>Mark 2</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/long_wavy_inter_model_1/path-tracking__long-wavy__model-1__12mps.png" width="100%">
    </td>
    <td>
      <img src="assets/results/long_wavy_inter_model_2/path-tracking__long-wavy__model-2__12mps.png" width="100%">
    </td>
  </tr>
</table>

#### Tracking Error Map

<table>
  <tr>
    <th>Mark 1</th>
    <th>Mark 2</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/long_wavy_inter_model_1/error-map__long-wavy__model-1__12mps.png" width="100%">
    </td>
    <td>
      <img src="assets/results/long_wavy_inter_model_2/error-map__long-wavy__model-2__12mps.png" width="100%">
    </td>
  </tr>
</table>


At vx=12 with the wavy curvature, required lateral acceleration exceeds the friction limit. Mark 1 holds the commanded 12 m/s through curvature, causing the controller to demand more steering than δ_max can deliver and more lateral force than the front tires can produce:
- Steering saturation: 22.5%
- Front tire slip-clip activation: 6115 sub-steps (≈20% of the simulation)
- RMSE_e_y: 2.525 m, max excursion: 7.05 m

Mark 2's preview window detects the upcoming curvature and reduces velocity preemptively to a mean of 8.97 m/s. The vehicle stays in the linear tire regime:
- Steering saturation: 0%
- Tire clip activation: 0
- RMSE_e_y: 0.594 m

The 22.5% steering saturation and 20% tire saturation in Mark 1 are not coincidence — they are the same failure event seen from two angles. When the controller saturates trying to track the path, the tires saturate at almost the same rate. **Mark 2 prevents both by upstream velocity shaping.** This is the textbook argument for forward-looking velocity planning, demonstrated quantitatively.

### Regime 3: Step-change geometry (90° junction at all speeds)
This scenario represents the step-change geometry regime, where the reference curvature changes sharply at the corner.
<table>
  <tr>
    <th>Mark 1 — Local-Braking Planner</th>
    <th>Mark 2 — Preview-Based Planner</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/90_junction_model_1/animation__90-junction__model-1__default__8mps.gif" width="100%">
    </td>
    <td>
      <img src="assets/results/90_junction_model_2/animation__90-junction__model-2__default__8mps.gif" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center"><b>Mark 1</b><br>Local braking near the corner</td>
    <td align="center"><b>Mark 2</b><br>Preview-smoothed velocity profile</td>
  </tr>
</table>

#### Path Tracking

<table>
  <tr>
    <th>Mark 1</th>
    <th>Mark 2</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/90_junction_model_1/path-tracking__90-junction__model-1__default__8mps.png" width="100%">
    </td>
    <td>
      <img src="assets/results/90_junction_model_2/path-tracking__90-junction__model-2__default__8mps.png" width="100%">
    </td>
  </tr>
</table>

#### Tracking Error Map

<table>
  <tr>
    <th>Mark 1</th>
    <th>Mark 2</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/90_junction_model_1/error-map__90-junction__model-1__default__8mps.png" width="100%">
    </td>
    <td>
      <img src="assets/results/90_junction_model_2/error-map__90-junction__model-2__default__8mps.png" width="100%">
    </td>
  </tr>
</table>

The 90° junction is a discrete corner — curvature transitions sharply rather than continuously. Here, Mark 2's preview-smoothing actively hurts:
- The 70 m preview window starts the velocity reduction long before the corner
- The position reference advances faster than the smoothed velocity profile expects
- Position deviation reaches 12 m at corner entry (Mark 2, vx=12), versus 1.2 m for Mark 1
- The controller fights to recover, saturating steering 14.9% and triggering 272 tire-slip events during the recovery

Mark 1's local braking aligns with the corner geometry, hitting the corner at the right velocity and recovering quickly:
- RMSE_e_y at vx=12: 0.943 m (Mark 1) vs 4.297 m (Mark 2) — **4.6× advantage for Mark 1**

The lesson: **smoothing assumes continuous structure. On step-change geometry, smoothing is a mistake.**

### Regime 4: Steering-authority-limited (aggressive wavy highway, vx=4)
This scenario represents the steering-authority-limited regime.

<table>
  <tr>
    <th width="700">Mark 2 — Preview-Based Planner</th>
  </tr>
  <tr>
    <td align="center" width="700">
      <img src="assets/results/long_wavy_aggressive_model_2/animation__long-wavy__model-2__aggressive__4mps.gif" width="700">
    </td>
  </tr>
</table>

#### Path Tracking

<table>
  <tr>
    <th width="700">Mark 2</th>
  </tr>
  <tr>
    <td align="center" width="700">
      <img src="assets/results/long_wavy_aggressive_model_2/path-tracking__long-wavy__model-2__aggressive__4mps.png" width="700">
    </td>
  </tr>
</table>

#### Tracking Error Map

<table>
  <tr>
    <th width="700">Mark 2</th>
  </tr>
  <tr>
    <td align="center" width="700">
      <img src="assets/results/long_wavy_aggressive_model_2/error-map__long-wavy__model-2__aggressive__4mps.png" width="700">
    </td>
  </tr>
</table>

<p align="center">
  <sub><i>Only Mark 2 is shown — at this curvature and speed both planners hit similar steering saturation (~22%) and produce comparable RMSE (1.28 vs 1.16). The bottleneck is steering authority, not velocity reference.</i></sub>
</p>


At very sharp curvature (peak ψ̇_ref = 1.27 rad/s), even reducing speed to 4 m/s leaves required steering angles at δ_max. The bottleneck is no longer tire forces or planner architecture — it is the steering rack itself. Both planners hit similar saturation rates (23.5% Mark 1, 21.6% Mark 2). RMSE differs by less than 0.12 m. Tire slip clips are 0 in both cases — at low vx, the tires never reach the friction limit because vy stays modest.

This is the **actuator-limited regime**: when the limiting resource is steering authority, the planner cannot help, because no further velocity reduction would expand the steering range. Both planners produce comparable results because the bottleneck is in the actuator, not the velocity reference.

---

## Numerical Properties

The QP construction is numerically robust across the entire tested operating envelope:

- Hessian minimum eigenvalue stays at **+1000.18** across all 14 scenarios
- A PSD projection clips eigenvalues to ≥ 1e-6 as a safety net; in practice it never activates because the Hessian is structurally positive definite
- Hessian condition number ≈ 7000, comfortably within OSQP's stable range
- Plant acceleration safety clips never activate (0 occurrences across 420,000 sub-steps total)

---

## Implementation Stack

- **Language**: Python 3
- **QP solver**: OSQP (via `qpsolvers`)
- **Numerical**: NumPy, SciPy
- **Logging**: stdlib `logging` with structured DEBUG/INFO levels
- **Testing**: pytest with 71 unit and integration tests
- **Visualization**: matplotlib

---

## Project Structure

```
vehicle-mpc-controller/
├── src/
│   ├── config/
|   |   ├── mini_cooper_s_mark2.yaml     # Vehicle + MPC parameters
│   │   └── trajectories.yaml
│   ├── controllers/
|   |   ├── speed_planner/
|   |   |   ├── speed_planner_mark1.py
|   |   |   └── speed_planner_mark2.py
│   │   └── mpc_controller.py            # QP-based MPC  
│   ├── factories/
│   │   ├── controller_factories.py
│   │   └── vehicle_factories.py
│   ├── models/
│   │   ├── nonlinear_plant.py
│   │   └── vehicle_param.py
│   ├── simulation/
│   │   └── simulator.py
│   ├── trajectories/
│   │   ├── trajectory_generator.py
│   │   └── trajectory_selector.py
│   ├── utils/
│   |   ├── config_loader.py
│   |   ├── json_logger.py
│   |   ├── reporting.py
│   |   └── serialization.py
│   └──  visualization/
│   │   ├── animate.py
│   │   └── analysis_plots.py
├── assets/
│   ├── closed_loop_architecture.svg
│   └── results/
│       ├── sine_wave_model_1/
│       │   ├── animation__sine-wave__model-1__default__8mps.gif
│       │   ├── path-tracking__sine-wave__model-1__default__8mps.png
│       │   └── error-map__sine-wave__model-1__default__8mps.png
│       │
│       ├── long_wavy_inter_model_1/
│       │   ├── animation__long-wavy__model-1__12mps.gif
│       │   ├── path-tracking__long-wavy__model-1__12mps.png
│       │   └── error-map__long-wavy__model-1__12mps.png
│       │
│       ├── long_wavy_inter_model_2/
│       │   ├── animation__long-wavy__model-2__12mps.gif
│       │   ├── path-tracking__long-wavy__model-2__12mps.png
│       │   └── error-map__long-wavy__model-2__12mps.png
│       │
│       ├── 90_junction_model_1/
│       │   ├── animation__90-junction__model-1__default__8mps.gif
│       │   ├── path-tracking__90-junction__model-1__default__8mps.png
│       │   └── error-map__90-junction__model-1__default__8mps.png
│       │
│       ├── 90_junction_model_2/
│       │   ├── animation__90-junction__model-2__default__8mps.gif
│       │   ├── path-tracking__90-junction__model-2__default__8mps.png
│       │   └── error-map__90-junction__model-2__default__8mps.png
│       │
│       └── long_wavy_aggressive_model_2/
│           ├── animation__long-wavy__model-2__aggressive__4mps.gif
│           ├── path-tracking__long-wavy__model-2__aggressive__4mps.png
│           └── error-map__long-wavy__model-2__aggressive__4mps.png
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

## Known Limitations and Future Work

This is a research-grade implementation; production deployment would require addressing:

1. **Linear tire model.** Uses constant cornering stiffness with hard slip-angle clip at ±0.35 rad. A Pacejka magic-formula model would capture the smooth saturation curve and friction-circle coupling between Fx and Fy.
2. **Forward Euler discretization** in the prediction model requires a 6 m/s minimum vx for numerical stability. Switching to ZOH or trapezoidal would allow operation down to 1 m/s, removing the model-plant mismatch observed in the aggressive-wavy regime.
3. **Static longitudinal acceleration constraint.** A dynamic constraint based on current state (Fyf, sin δ, ψ̇·ẏ, μg) was derived in the project documentation but not implemented in the controller.
4. **Hybrid speed planner.** The regime analysis suggests neither pure local-braking nor pure preview-shaping is universally optimal. A hybrid that uses preview-smoothing on continuous curvature and step-aligned braking near discrete corners would generalize across regimes.
5. **No friction-circle awareness.** Lateral and longitudinal forces are decoupled in both plant and controller. Real vehicles share a finite tire force budget between the two.
6. **No state estimation layer.** The controller assumes perfect state knowledge. A Kalman filter / particle filter layer would be needed for real sensor data.

---

## Reproducing the Results

```bash
pip install -r requirements.txt
python main.py --config src/config/mini_cooper_s_mark2.yaml \
               --trajectory long_wavy_highway \
               --vx 12 \
               --planner model_2
```

Each run produces a structured log under `runs/<scenario>/` with the diagnostic counters and analysis table shown above.
---

## Relevance to Automotive Industry 

| Project Implementation | Industry Equivalent | Functional Context |
| :--- | :--- | :--- |
| **Linear Bicycle Model + QP MPC** | ADAS Lateral Controller | Lane Centering (LKA) & Lane Change Assist (LCA) |
| **Model-Plant Mismatch** | SIL/HIL-inspired validation | Robustness testing against simplified model mismatch |
| **Curvature Preview Planner** | Predictive Cruise Control | Speed profiling based on horizon map data (PCC) |
| **Constraint Handling (δ, Δδ, a)** | Actuator Safety Layer | Enforcing actuator and safety-related limits in vehicle-control software |
| **Config-Driven Parameterization** | Variant Management | AUTOSAR-adjacent calibration and software versioning |
| **JSON Telemetry Logging** | Data Analytics Pipeline | In-vehicle data logging for KPI & regression analysis |
| **71-Test Automated Suite** | V&V Workflow | Regression testing and controller validation |
---

## Author

**Mahesa Putranata**<br>
Master’s Student in Automation & Safety — University of Duisburg-Essen<br>
Bachelor of Engineering in Electrical Engineering — University of Duisburg-Essen × University of Indonesia<br>
Research Assistant, Digital Signal Processing Group, UDE


[LinkedIn](https://linkedin.com/in/mahesa-putranata) · [GitHub](https://github.com/mahesaputranata)
