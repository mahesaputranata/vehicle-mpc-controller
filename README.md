# Model Predictive Control for Vehicle Lateral Trajectory Tracking

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
[![CI](https://github.com/mahesaputranata/vehicle-mpc-controller/actions/workflows/ci.yml/badge.svg)](https://github.com/mahesaputranata/vehicle-mpc-controller/actions/workflows/ci.yml)

---
# Overview

A 4-state error-frame linear MPC controlling a 6-state nonlinear vehicle plant, with a **Lyapunov stability analysis**, a **1,200-run Monte Carlo robustness study** (model error, sensor noise, actuator delay), **software-in-the-loop validation in CARLA 0.9.15** on 8 scenarios **against two baselines** (a tuned Stanley controller and CARLA's own PID), **system identification of the CARLA vehicle**, and a comparison of two speed-planning architectures across four trajectory types. The controller uses steady-state cornering feedforward and an offset-free disturbance observer, so it tracks curves with no steady lateral offset on a plant it was not designed for.
> Implemented and evaluated using a Mini Cooper S (F56)-inspired parameter set.

<table>
  <tr>
    <th>Mark 1 — Local-Braking Planner</th>
    <th>Mark 2 — Preview-Based Planner</th>
  </tr>
  <tr>
    <td>
      <img src="assets/results/long_wavy_inter_model_1/animation__long_wavy_highway__model_1__intermediate__12mps.gif" width="100%">
    </td>
    <td>
      <img src="assets/results/long_wavy_inter_model_2/animation__long_wavy_highway__model_2__intermediate__12mps.gif" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center"><b>RMSE path distance = 0.010 m</b><br>Steering saturation: 0.0%</td>
    <td align="center"><b>RMSE path distance = 0.005 m</b><br>Steering saturation: 0.0%</td>
  </tr>
</table>

---

## Key Findings

1. **CARLA exposed a design flaw that had been hiding in the own-model results.** Running the controller in CARLA (an independent plant) showed a steady lateral offset in every curve, proportional to the steering angle, *on both plants*. The cause was the controller's references: zero heading error and zero sideslip cannot both hold in a steady curve. A steady-state cornering feedforward fixed it on the design model but made CARLA worse, because CARLA's car needs different steering for the same curve. An **offset-free MPC disturbance observer** fixed both: CARLA RMSE 0.062 → **0.019 m**, own model 0.177 → **0.013 m**, steady offset on a 55 m circle 0.17 m → 0.0002 m ([details](#cornering-offset-fix)).
2. **Provably stable nominal loop.** With a DARE (infinite-horizon LQR) terminal cost, the unconstrained MPC is identical to the LQR (gain difference < 10⁻¹⁰). Closed-loop spectral radius is 0.927–0.964 for 6–40 m/s, and a quadratic Lyapunov matrix P ≻ 0 exists at every speed. This still holds with ±30% cornering-stiffness error. The cornering fix leaves this unchanged, because it only adds terms that vanish on a straight road.
3. **The MPC value function is a Lyapunov function on the nonlinear plant.** J\*(x) decreases strictly at every step (100% of steps) for moderate initial errors, even while the front tyres saturate. It stops being monotone only under heavy steering saturation at high speed. **None of the 297 region-of-attraction runs diverged.** The disturbance observer needed an anti-windup gate to keep this property.
4. **Solver accuracy matters for stability.** OSQP's default tolerance (10⁻³) makes J\* non-monotone even on the nominal linear model. A tolerance of 10⁻⁵ restores strict decrease (see [Stability](#stability-analysis)).
5. **The reference must be indexed by position, not by time.** An earlier version indexed the reference by time step. When the speed planner slowed the car, the reference point ran ahead, and at corners that longitudinal lag showed up as "lateral error". This produced large *artificial* differences between the speed planners (up to 4.6×). With a closest-point / arc-length reference and the cornering fix, both planners track the sine, long-wavy and junction paths within **0.002–0.021 m RMSE**.
6. **Real-time capable.** Caching the condensed QP per speed brings a closed-loop step (QP + plant) to **≈ 7 ms** against a 20 ms control period (12.5 ms in CARLA, including the simulator tick). Previously the QP alone took ≈ 26 ms.
7. **Steering delay is the dominant robustness risk.** The nominal loop tolerates only **40–60 ms** of steering transport delay. With 60–100 ms delay plus model error and sensor noise, **22–51% of Monte Carlo runs leave the lane**. A delay-compensating predictor brings this to **0% on all three scenarios** (300 runs). CARLA has no steering lag of its own; with an artificial 80 ms delay added in the bridge, the compensator also works on CARLA, but only once the predictor uses an identified model of the CARLA car ([details](#result-3-80-ms-steering-delay-exposed-a-limit-cycle)).
8. **Against baselines, the MPC wins where the plant is not the design model.** On the own model a tuned Stanley controller is as accurate as the MPC. On CARLA the MPC is **3–6× more accurate than Stanley** and ~30× more accurate than CARLA's built-in PID, which cuts corners by ~0.9 m ([details](#baseline-comparison-in-carla)).
9. **A delay compensator is only as good as its model.** With 80 ms delay and compensation, both the MPC and Stanley went into a steering limit cycle on CARLA, which RMSE alone did not reveal. The cause was the predictor's model: CARLA's car turns 1.8–3.9× more per degree of steering than the config model. An **output-error system identification** from CARLA driving data (yaw-rate R² 0.98) removed every limit cycle; highway RMSE with 80 ms delay dropped from 0.26 m to **0.006 m**, and nominal highway RMSE to **0.005 m**.
10. **The junction's worst cases are a physical limit.** The largest compensated deviations (0.4–0.5 m) are all heavy cars with weak front tyres. Their understeer pushes the steady-state steering demand to 90–100% of the rack limit in the 8 m-radius corner. The observer now keeps them in the lane, but the margin belongs in the speed planner (a larger lateral-acceleration margin, or an online estimate of the understeer gradient).

---

## System Architecture
The system uses two distinct vehicle models for two distinct purposes:

<p align="center">
  <img src="assets/closed_loop_architecture.svg" width="350">
</p>

<p align="center">
  <sub><b>Closed-loop architecture:</b> 6-state nonlinear plant projected into a 4-state lateral-error MPC.</sub>
</p>

- **Plant model** (`nonlinear_plant.py`) — 6-state nonlinear bicycle model in body + global frame. State: `[ẋ, ẏ, ψ, ψ̇, X, Y]`. Used as ground-truth simulation. It includes trigonometric coupling on δ and ψ, the body-frame Coriolis terms (ψ̇·ẏ, ψ̇·ẋ), and fully nonlinear global-frame position kinematics. Tyre forces use linear cornering stiffness with slip-angle saturation at ±0.35 rad, a coarse stand-in for the friction limit (a full Pacejka model is future work). The plant is integrated with 30 forward-Euler sub-steps per 20 ms control period.

- **Prediction model** (`mpc_controller.py:lateral_error_model_discrete`) — 4-state linear bicycle model in error frame. State: `[e_y, vy, e_ψ, r]`, single input δ. Forward-Euler discretisation at Ts = 20 ms, horizon of 75 steps (1.5 s). The model is gain-scheduled on the measured speed (rounded to 0.1 m/s so the condensed QP can be cached).

The two models are connected by a projection step at every timestep:

```
plant 6-state ──▶ project onto path (closest point) ──▶ 4-state MPC ──▶ δ command
     ▲                                                                   │
     └──────────────────── plant integrates δ ◀──────────────────────────┘
```

### Path reference (`src/simulation/path_reference.py`)

At each step the vehicle position is projected onto the closest point of the reference polyline. The search uses a local window, which gives monotone progress and prevents jumps between branches of the path. The projection yields the arc length `s`, the path heading `ψ_ref(s)` and the signed lateral error:
```
e_y   = -sin(ψ_ref(s)) · (X - X_p) + cos(ψ_ref(s)) · (Y - Y_p)
e_ψ   = atan2(sin(ψ - ψ_ref(s)), cos(ψ - ψ_ref(s)))
```
The horizon's yaw-rate reference is previewed along arc length at the vehicle's own speed, `r_ref,i = vx · κ(s + vx·Ts·i)`. The speed reference is looked up as `v_ref(s)`. This decouples lateral tracking from how fast the car progresses along the path, which is the property a time-indexed reference lacks. The legacy time-indexed mode is kept (`--reference-mode time`) so the comparison can be reproduced.

The longitudinal channel is controlled by a separate proportional speed controller.

---

## Mathematical Formulation

The MPC solves a quadratic program at each timestep:

```
min  (1/2) ΔU^T H ΔU + f^T ΔU
ΔU
s.t. δ_min ≤ δ_k ≤ δ_max     (steering angle, propagated across horizon)
     Δδ_min ≤ Δδ_k ≤ Δδ_max  (steering rate, per step)
```

The state is augmented with the previous control to handle the Δu formulation:
```
x_aug = [e_y, vy, e_ψ, r, δ_prev]^T
```

Cost: stage weight Q on the four outputs, R on Δδ, and terminal weight P on the augmented state:
```
Q = diag(2000, 20, 5000, 50)
R = 1000
P = DARE(A_aug, B_aug, C'QC, R)       # terminal_cost: "dare" (default)
```
With P equal to the infinite-horizon cost-to-go, the finite-horizon problem without active constraints reproduces the LQR exactly. This is the standard ingredient that makes the MPC value function a Lyapunov function. The original design (terminal weight S = Q on the outputs) is still available as `terminal_cost: "output"`.

### Curvature and steady-state cornering (`cornering_feedforward: true`)

The heading-error row of the prediction model includes the path's own rotation, `e_ψ(k+1) = e_ψ(k) + Ts·(r(k) − r_ref,k)`. In the condensed QP this enters as a known disturbance sequence `w_k = −Ts·r_ref,k` through a matrix `Ddb`, next to the free response:

```
f = Cdbᵀ Qdb (Adc·x + Ddb·w + Dconst·d̂ − X_ref)
```

The reference `X_ref` is the model's steady cornering state, not zero. For each previewed `r_ref` the `v_y` and `r` rows of the bicycle model are solved at equilibrium:

```
[a11 b1; a31 b3] · [v_y,ss; δ_ss] = −[a13; a33] · r_ref        e_ψ,ss = −v_y,ss / v_x
X_ref,k = [0, v_y,ss, e_ψ,ss, r_ref, δ_ss]                      (δ_ss also enters the DARE terminal cost)
```

A car in a steady curve has a sideslip angle, so the heading error that keeps `e_y = 0` is `−v_y/v_x`, not zero. On a straight road `r_ref = 0`, all of these terms vanish and the QP is identical to the original formulation (a unit test checks this).

### Offset-free MPC (`disturbance_observer_gain: 0.05`)

The steady state above is the *model's* equilibrium. A real vehicle with different tyres needs a different steering angle for the same curve. Following the standard offset-free MPC construction (Pannocchia & Rawlings 2003; Maeder, Borrelli & Morari 2009), a constant disturbance `d = [d_vy, d_r]` is added to the two dynamic rows and estimated from the one-step prediction error:

```
x̂(k) = Ad·x(k−1) + Bd·δ(k−1) + curvature + [0, d̂_vy, 0, d̂_r]
d̂   ← d̂ + L · (x_meas − x̂)[v_y, r]           L = 0.05,  |d̂| ≤ 8·Ts
```

`d̂` enters both the prediction (`Dconst`) and the steady-state target (`[Δv_y,ss, Δδ_ss] = −M⁻¹ d̂ / Ts`). With two disturbances on the two dynamic rows the model can match the steady cornering of any plant, so the steady-state offset goes to zero without an exact tyre model.

**Anti-windup gating.** During large transients the steering saturates and the tyres leave their linear range; the observer would read that as a disturbance and wind up. It is only updated while |δ| < 90% of δ_max, |e_y| < 0.3 m and |e_ψ − e_ψ,ss| < 0.05 rad. Without this gate, 3 of the 5 large-error stability runs stopped converging. With it, the stability results are the same as for the original controller.

Setting `cornering_feedforward: false` and `disturbance_observer_gain: 0` in the config restores the original controller.

---

## Stability Analysis

All results below are for the current controller (cornering feedforward and gated disturbance observer enabled); the original controller gave the same certificate and J\* decrease rates, and 2–4 fewer settled runs at 15 and 25 m/s.

`python stability_analysis.py --save-assets` produces three levels of evidence, from rigorous-but-local to empirical-but-nonlinear ([src/analysis/stability.py](src/analysis/stability.py)).

### 1. Linear certificate (proof, nominal model)

Without active constraints the MPC is a linear feedback `Δδ = −K x_aug`. For each speed the analysis computes `A_cl = A_aug − B_aug K` and solves the discrete Lyapunov equation `A_clᵀ P A_cl − P = −W` with `W = C'QC + KᵀRK ≻ 0`. P ≻ 0 proves exponential stability of the nominal loop. The same K is then tested against a plant with ±30% cornering stiffness.

| vx [m/s] | ρ(A_cl) nominal | P ≻ 0 | ‖K − K_LQR‖/‖K_LQR‖ | ρ, stiffness −30% | ρ, stiffness +30% |
|---|---|---|---|---|---|
| 6 | 0.927 | ✓ | 4·10⁻¹³ | 0.950 | 0.905 |
| 12 | 0.957 | ✓ | 7·10⁻¹³ | 0.971 | 0.944 |
| 20 | 0.963 | ✓ | 6·10⁻¹² | 0.975 | 0.952 |
| 30 | 0.964 | ✓ | 4·10⁻¹² | 0.977 | 0.951 |
| 40 | 0.964 | ✓ | 2·10⁻¹² | 0.977 | 0.948 |

<p align="center"><img src="assets/results/stability/poles_and_radius.png" width="800"></p>

### 2. Lyapunov decrease on the nonlinear plant (simulation evidence)

On a straight road the vehicle starts with an initial lateral and heading error. Two candidates are logged at every step: the quadratic `V = xᵀPx`, and the **MPC value function J\*(x)**, i.e. the optimal objective of the QP, which is the standard Lyapunov candidate for *constrained* MPC.

| vx | e_y0 | e_ψ0 | J\* decreasing | xᵀPx decreasing | steering sat. | front slip clips |
|---|---|---|---|---|---|---|
| 8 | +1.0 m | +0.10 rad | **100%** | 92% | 7.6% | 628 |
| 12 | +2.0 m | +0.20 rad | **100%** | 88% | 16.6% | 1770 |
| 12 | −3.0 m | −0.30 rad | **100%** | 81% | 25.9% | 2610 |
| 25 | +1.5 m | +0.10 rad | 98% | 87% | 10.0% | 1294 |
| 25 | +3.0 m | −0.40 rad | 81% | 79% | 32.6% | 3437 |

(Decrease is checked while the candidate is above 10⁻⁴ of its initial value. Below that, changes are within QP solver tolerance.)

<p align="center"><img src="assets/results/stability/lyapunov_decay.png" width="800"></p>

How to read it:
- **xᵀPx is not monotone at the start of every run.** That is expected: it is only a Lyapunov function where the constraints are inactive. During the first few hundred milliseconds the steering-rate limit is active, the MPC is no longer equal to the LQR, and V rises briefly.
- **J\* handles constraints and stays strictly decreasing** at moderate initial errors, *including runs where the front tyres hit the slip limit for over a thousand sub-steps*. It loses monotonicity only at 25 m/s with large heading errors and about 30% steering saturation, where model–plant mismatch dominates.
- **Solver tolerance finding:** with OSQP's default `eps = 1e-3`, J\* was non-monotone on ≈ 7% of steps *even when the plant was the linear prediction model itself*. The cause was suboptimal QP solutions, not dynamics. With `eps = 1e-5` (≈ 6 ms per solve) the decrease is strict. The setting is in `mpc.solver_options`, and a test guards it.

### 3. Empirical region of attraction

An 11 × 9 grid of initial errors (e_y0 ∈ [−5, 5] m, e_ψ0 ∈ [−0.6, 0.6] rad) is simulated for 6 s at each of three speeds.

| vx | settled, J\* strictly decreasing | settled, J\* not monotone | not settled within 6 s | **diverged** | worst V_end / V₀ |
|---|---|---|---|---|---|
| 8 m/s | 91 | 8 | 0 | **0** | 1·10⁻¹⁰ |
| 15 m/s | 29 | 62 | 8 | **0** | 6·10⁻⁶ |
| 25 m/s | 21 | 38 | 40 | **0** | 7·10⁻² |

<p align="center"><img src="assets/results/stability/region_of_attraction.png" width="900"></p>

"Not settled" means outside |e_y| < 0.05 m, |e_ψ| < 0.01 rad over the last second. Every one of those runs is still decaying, with V reduced by at least 14×. The shrinking green region with speed shows the practical limit: at 25 m/s, heading errors above ≈ 0.3 rad drive the steering into saturation for most of the manoeuvre.

> Levels 2 and 3 are simulation evidence, not a proof of stability for the nonlinear system. They show where the level-1 certificate survives tyre saturation and actuator limits.

---

## Robustness (Monte Carlo)

`python robustness_study.py --save-assets` ([src/analysis/robustness.py](src/analysis/robustness.py)). The **controller always keeps the nominal model**; only the simulated vehicle and its sensors and actuators change.

| Uncertainty (per run, uniform) | Range |
|---|---|
| Mass (yaw inertia scaled with it) | ±20% |
| Front / rear cornering stiffness (independent) | ±30% |
| Steering transport delay | 60, 80 or 100 ms |
| Measurement noise (white, Gaussian, σ) | position 5 cm, heading 0.3°, vx 0.1 m/s, vy 0.05 m/s, yaw rate 0.005 rad/s |

Four conditions are run on **the same 100 random samples** for each of 3 scenarios (1,200 closed-loop runs, ~23 min on 16 cores). Because the conditions share samples, differences between them are paired comparisons, not sampling noise. A run counts as a **lane departure** if the peak distance to the path exceeds **0.95 m**, the room a 1.6 m-wide car has when centred in a 3.5 m lane.

### Linear delay margin

<p align="center"><img src="assets/results/robustness/delay_margin.png" width="850"></p>

| Speed | Largest stable delay, uncompensated | Stable range with compensator assuming 80 ms |
|---|---|---|
| 8 m/s | 60 ms | 0–140 ms |
| 12 m/s | 60 ms | 0–140 ms |
| 20 m/s | 40 ms | 0–120 ms |
| 30 m/s | 40 ms | 0–120 ms |

Real electric power steering commonly sits in this delay range, so without compensation the controller is outside its stability margin. **Delay compensation** ([src/controllers/delay_compensation.py](src/controllers/delay_compensation.py)) predicts the measured state forward through the steering commands that are already in flight, so the MPC solves from where the car will be when its new command takes effect. This is the discrete-time equivalent of a Smith predictor. When the assumed delay equals the true delay, the closed-loop spectral radius equals the no-delay value exactly (a unit test checks this). With an 80 ms assumption, the loop stays stable for any true delay in the 60–100 ms band.

### Monte Carlo results

| Scenario | Condition | RMSE p50 / p95 [m] | Peak deviation p50 / p95 / worst [m] | Lane departures (95% CI) |
|---|---|---|---|---|
| Long wavy 12 m/s | nominal | 0.005 / 0.005 | 0.02 / 0.02 / 0.02 | 0 / 100 (0–3.7%) |
| | params + noise | 0.014 / 0.017 | 0.04 / 0.05 / 0.06 | 0 / 100 (0–3.7%) |
| | + 60–100 ms delay | 0.311 / 0.598 | 0.75 / 1.38 / 1.72 | **30 / 100** (22–40%) |
| | + delay, compensated | 0.017 / 0.035 | 0.05 / 0.13 / 0.18 | **0 / 100** (0–3.7%) |
| 90° junction 12 m/s | nominal | 0.021 / 0.021 | 0.05 / 0.05 / 0.05 | 0 / 100 (0–3.7%) |
| | params + noise | 0.028 / 0.127 | 0.07 / 0.33 / 0.52 | 0 / 100 (0–3.7%) |
| | + 60–100 ms delay | 0.231 / 0.718 | 0.58 / 1.52 / 1.74 | **22 / 100** (15–31%) |
| | + delay, compensated | 0.031 / 0.142 | 0.08 / 0.37 / 0.50 | **0 / 100** (0–3.7%) |
| Sine lane change 12 m/s | nominal | 0.002 / 0.002 | 0.01 / 0.01 / 0.01 | 0 / 100 (0–3.7%) |
| | params + noise | 0.014 / 0.019 | 0.04 / 0.05 / 0.06 | 0 / 100 (0–3.7%) |
| | + 60–100 ms delay | 0.438 / 0.766 | 0.96 / 1.79 / 2.19 | **51 / 100** (41–61%) |
| | + delay, compensated | 0.020 / 0.054 | 0.05 / 0.14 / 0.23 | **0 / 100** (0–3.7%) |

<p align="center"><img src="assets/results/robustness/max_deviation.png" width="950"></p>

**Reading the results**
- **Model error and noise alone are benign.** P95 RMSE stays within 0.02–0.13 m. The disturbance observer absorbs ±30% cornering-stiffness and ±20% mass error without retuning.
- **Delay is what breaks the controller**, and it does so suddenly. Even 60 ms, just inside the linear margin, produces large oscillations (left panel below). Peak error grows with delay regardless of the tyre parameters. The cornering feedforward lowers the departure rate (sine 64 → 51%, long wavy 53 → 30%, junction 51 → 22%) but does not fix delay: the linear delay margin is unchanged.
- **Compensation restores nominal-like behaviour.** P95 peak deviation is 0.13–0.37 m and there are no lane departures in any of the 300 compensated runs.
- **The junction is still the hardest case, and the reason is steering authority.** The worst compensated runs (peak 0.4–0.5 m, 22–28% steering saturation) are all cars with −19 to −27% front stiffness and up to +16% mass (correlation of peak deviation with front stiffness: r = −0.44). The steady-state steering needed for the 8 m corner at the planned 4 m/s² is `δ = L/R + K_us·a_y`. That is 0.40 rad (77% of δ_max) for the nominal car, 0.47 rad (90%) for the worst sample and 0.52 rad (100%) at the corner of the uncertainty box. No lateral controller can create steering angle the rack does not have. Before the offset fix these cars left the lane (2 / 100); now they stay inside it, but the speed planner should still take the corner more slowly when the car understeers.

> Results from the original controller (before the cornering fix, [see below](#cornering-offset-fix)): long wavy / junction / sine had nominal RMSE 0.085 / 0.062 / 0.103 m, 53 / 51 / 64% departures with uncompensated delay, and 0 / 2 / 0% with compensation.

<p align="center"><img src="assets/results/robustness/sensitivity.png" width="850"></p>

> Caveats: noise is white and unbiased (no GNSS bias, no IMU drift), the delay is a pure transport delay (no steering-actuator bandwidth), and 100 samples per cell give the confidence intervals shown, so "0 / 100" means a departure rate below ~3.7% at 95% confidence, not zero.

---

## CARLA Software-in-the-Loop Validation

`python carla_run.py --record` runs the same controller against **CARLA 0.9.15** (Unreal Engine 4 physics, PhysX vehicle model) as an independent plant, and then runs the project's own nonlinear plant on the same route from the same initial state ([src/carla_bridge/](src/carla_bridge/)).

<p align="center"><img src="assets/results/carla/carla_chase.gif" width="600"></p>

**What CARLA adds.** The nonlinear plant in this repository is the model the controller was designed with (model-in-the-loop). CARLA's Mini Cooper S has its own mass, axle positions, tyre model and steering geometry, none of which the controller knows. Parameters read from the CARLA server: mass 1130 kg (config: 1367 kg), l_f ≈ 0.75 m / l_r ≈ 1.76 m (config: 1.1 / 1.4 m), PhysX tyres instead of a linear cornering stiffness. It is a real model-mismatch test, not a re-run of the design model.

**Bridge** (`carla_bridge/frames.py` is pure NumPy and covered by 25 unit tests; `carla_plant.py` talks to the server):
- **Synchronous mode** with `fixed_delta_seconds = Ts = 20 ms`. One controller step is one CARLA tick, so the timing is deterministic.
- **Frame conversion.** CARLA is left-handed (y to the right, yaw clockwise). The bridge mirrors y: `X = x`, `Y = −y`, `ψ = −yaw`, `r = −ω_z`, and rotates the world velocity into the body frame. A frame check correlates the measured yaw rate with the differentiated heading (correlation 0.997).
- **Steering.** `steer = −δ / (max_steer · steering_curve(v))`, using CARLA's own 70° maximum wheel angle and its speed-dependent steering curve. The applied wheel angle read back from CARLA matches the command.
- **Longitudinal.** The MPC's acceleration command becomes throttle / brake via a feed-forward map plus an integrator on the measured acceleration error.
- **Route.** A 560 m lane on Town04 traced from CARLA's waypoint map. The spawn point is chosen automatically as the curviest route with no radius below 25 m.

### Result, 560 m on Town04 at 15 m/s

| Controller | Plant | RMSE path dist [m] | Peak [m] | Collisions |
|---|---|---|---|---|
| Original | own model | 0.177 | 0.238 | — |
| Original | CARLA | 0.062 | 0.084 | 0 |
| + cornering feedforward | own model | 0.013 | 0.065 | — |
| + cornering feedforward | CARLA | 0.096 | 0.164 | 0 |
| **+ offset-free observer (current)** | own model | **0.013** | 0.066 | — |
| **+ offset-free observer (current)** | CARLA | **0.019** | 0.097 | 0 |

12.5 ms per step including the CARLA tick, against a 20 ms period.

<table>
  <tr><th>Original controller</th><th>Current controller</th></tr>
  <tr>
    <td><img src="assets/results/carla/carla_vs_model_original.png" width="100%"></td>
    <td><img src="assets/results/carla/carla_vs_model.png" width="100%"></td>
  </tr>
</table>

### Cornering offset fix

The first CARLA run showed a **steady lateral offset in every curve, on both plants, proportional to the steering angle** (≈ 0.028 m per degree). That pointed at the controller, not at either plant.

**Cause.** The original prediction model used `ė_ψ = r` and the references `e_y = v_y = e_ψ = 0, r = r_ref`. In a steady curve these cannot all hold at once: following the curve with `r = r_ref` made the model predict a growing heading error, and a cornering car needs a sideslip angle, so `v_y ≠ 0` and `e_ψ = −v_y/v_x ≠ 0`. The QP traded the inconsistent targets against each other through the weights (Q_eψ = 5000 > Q_ey = 2000) and settled at a lateral offset. On a 55 m circle at 15 m/s this was 0.17 m.

**Fix, in two steps** (details in [Mathematical Formulation](#mathematical-formulation)):
1. **Cornering feedforward.** Curvature is included in the heading-error prediction, and the references are the model's steady cornering state (sideslip, heading error and steering angle). Offset on the circle: 0.17 m → **0.0002 m**. On the model this solved the problem, but CARLA got *worse* (RMSE 0.062 → 0.096 m): the feedforward aimed at the model's equilibrium (7.5° of steering for one test curve) while CARLA's car needs 2.7°.
2. **Offset-free MPC.** A disturbance observer learns the difference between the model's and the plant's steady state online. CARLA RMSE: **0.019 m**. On deliberately mismatched plants (stiffer tyres; softer tyres with 20% more mass) the circle offset with feedforward alone is 3–8 cm, and with the observer below 0.5 cm.

The result had to keep the earlier safety evidence. The Lyapunov certificate is unchanged because the QP is unchanged on straight roads. The first observer version broke 3 of 5 large-error recoveries, which led to the anti-windup gate. All Monte Carlo and stability runs were repeated with the final controller, and the tables in this README come from those runs.

**What CARLA does not cover.** The applied wheel angle in CARLA equals the command with no lag, so delay has to be added in the bridge. The [baseline comparison](#baseline-comparison-in-carla) does this (80 ms) and shows that the compensator needs an accurate model of the CARLA car. The remaining 2–10 cm peaks in CARLA are at points where the Town04 lane geometry changes curvature abruptly (straight to arc with no transition curve).

---

## Baseline Comparison in CARLA

A low tracking error means little without a reference point. `python carla_compare.py` runs **8 CARLA scenarios × 3 controllers**, each on CARLA and on the own model, with an 80 ms steering-delay condition on three of them ([carla_compare.py](carla_compare.py), [src/config/carla_scenarios.yaml](src/config/carla_scenarios.yaml)).

### Scenarios

Routes come from CARLA's `GlobalRoutePlanner` or a traced lane, at 0.5 m resolution, and are checked for gaps and unintended lane changes ([src/carla_bridge/scenarios.py](src/carla_bridge/scenarios.py)).

| Scenario | Town | Route | Target speed | What it tests |
|---|---|---|---|---|
| highway_curves | Town04 | 560 m, R ≥ 25 m | 15 m/s | the original SIL route |
| highway_fast | Town04 | same | 25 m/s | higher speed (the planner slows for curves) |
| highway_ramp | Town04 | 648 m interchange ramp | 20 m/s | 11 m elevation change |
| double_lane_change | Town04 | straight, 3.5 m out / hold / back, 25 m each | 15 m/s | transient manoeuvre |
| low_friction | Town04 | as highway_curves | 15 m/s | CARLA tyre friction × 0.4 |
| urban_turns | Town10HD | 277 m, 5 turns, R ≥ 8.5 m | 10 m/s | tight junction turns |
| urban_hills | Town03 | 280 m, 4 turns | 10 m/s | 8.5 m elevation change |
| roundabout | Town03 | 263 m, R ≥ 10 m, 282° of turning | 10 m/s | continuous curvature change |

### Baselines

Both are in [src/controllers/baselines.py](src/controllers/baselines.py) and use the same speed planner, longitudinal controller and steering limits as the MPC.

- **Stanley, made strong** (Hoffmann et al. 2007, with the usual extensions): cross-track term `atan(k_e·e_y / (v + v_soft))`, heading term, yaw-rate damping, the same model-based steady-state cornering feedforward as the MPC, and an integral term with anti-windup. Gains were tuned by grid search on the own model ([tune_stanley.py](tune_stanley.py), 288 combinations × 6 scenarios). Tuned noise-free, the best gain always sat at the edge of the grid: without noise, a higher gain is always better. Tuned **with the Monte Carlo sensor noise**, the optimum is interior (k_e = 8, k_ψ = 3, k_r = 0.1, k_i = 0.2). This is the fair baseline: a Stanley controller as good as I could make it, not a straw man.
- **CARLA's own controller**: a faithful port of CARLA 0.9.15's `VehiclePIDController` / `LocalPlanner` lateral PID with its default gains (K_P 1.95, K_I 0.05, K_D 0.2) on the angle to a lookahead point 3 m + 0.5·v ahead. This is what CARLA's autopilot agents use.

**Repeatability.** CARLA in synchronous mode is deterministic up to the physics engine: three identical MPC runs agree to within 1 mm RMSE. Each cell below is therefore a single run. Statistical spread belongs in the Monte Carlo study, not in repeats of the same deterministic run.

### Result 1: on the design model, Stanley ≈ MPC

On the own model (the plant both controllers' feedforward was designed with), the tuned Stanley controller matches or slightly beats the MPC in the nominal case (highway_curves 0.009 vs 0.014 m RMSE). On a plant you know exactly, a well-tuned geometric controller with model feedforward is enough. That is an honest result and the reason for the next two.

### Result 2: on CARLA with the config model, the MPC is 3–6× better than Stanley

RMSE / peak distance to the path in metres (single runs; `dep.` = peak > 0.95 m, the lane-departure threshold used throughout):

| Scenario | MPC | Stanley | CARLA PID |
|---|---|---|---|
| highway_curves | **0.020** / 0.10 | 0.128 / 0.36 | 0.705 / 0.97, dep., 1 collision |
| highway_fast | **0.023** / 0.11 | 0.139 / 0.38 | 0.731 / 0.97, dep. |
| highway_ramp | **0.020** / 0.11 | 0.135 / 0.38 | 0.600 / 0.91 |
| double_lane_change | **0.027** / 0.11 | 0.086 / 0.32 | 0.173 / 0.52 |
| low_friction | **0.018** / 0.08 | 0.123 / 0.35 | 0.620 / 0.94 |
| urban_turns | **0.019** / 0.06 | 0.060 / 0.14 | 0.877 / 1.85, dep., limit cycle |
| urban_hills | **0.029** / 0.09 | 0.079 / 0.19 | 0.810 / 1.82, dep., limit cycle |
| roundabout | **0.026** / 0.08 | 0.088 / 0.21 | 0.696 / 1.63, dep. |

<p align="center"><img src="assets/results/comparison/urban_turns_config_model.png" width="650"></p>

- **Why Stanley loses on CARLA.** Its feedforward comes from the config model, which is wrong for CARLA's car (see system identification below), and its integral is slow. Its CARLA error (0.128 m) matches an own-model test with a 2.8× steering-gain error (0.126 m). The MPC's disturbance observer absorbs the same mismatch.
- **Why CARLA's PID cuts every corner by ~0.9 m** (up to 1.8 m in town). It steers at a point 11.5 m ahead with no feedforward, which is the classical pure-pursuit-style corner cutting. CARLA's car needs less steering than the own model, so it cuts even more there. This is expected behaviour for that controller, not a bug in the port: CARLA's agents use it to drive between waypoints, not to track a lane centre within centimetres.

### Result 3: 80 ms steering delay exposed a limit cycle

Same three scenarios with a 4-step (80 ms) transport delay on the steering command, with and without the delay-compensating predictor. The table now has a **limit-cycle** flag: the 95th-percentile steering rate is ≥ 90% of the rate limit, i.e. the steering is banging between its rate limits. RMSE alone hid this for Stanley.

| Scenario (config model, CARLA) | MPC | Stanley | CARLA PID | MPC + comp. | Stanley + comp. |
|---|---|---|---|---|---|
| highway_curves | 0.389, **LC** | 0.661, **LC**, dep. | 0.704, dep. | 0.262, **LC** | 0.128, **LC** |
| urban_turns | 0.158, **LC** | 0.058 | 0.873, dep., LC | 0.077, **LC** | 0.059 |
| urban_hills | 0.180, **LC** | 0.081 | 0.808, dep. | 0.105, **LC** | 0.083 |

<p align="center"><img src="assets/results/comparison/delay_limit_cycle_highway.png" width="650"><br><em>highway_curves, 80 ms delay with compensation, config model: both controllers oscillate between the steering limits.</em></p>

Two findings, investigated separately:

1. **Without compensation, the MPC is more delay-sensitive than Stanley.** In a delay sweep on the own model (long wavy path, 12 m/s), the MPC with observer breaks at 60 ms, without observer at 80 ms, Stanley at 100 ms. The MPC's tuning is aggressive (high Q, low R); the observer costs about 20 ms of margin. Detuning trades accuracy for margin. The linear delay margin [ms] for the steering weight R scaled by:

   | R scale | 8 m/s | 12 m/s | 20 m/s | 30 m/s |
   |---|---|---|---|---|
   | × 1 (current) | 60 | 60 | 40 | 40 |
   | × 3 | 80 | 60 | 60 | 40 |
   | × 10 | 100 | 80 | 60 | 60 |
   | × 30 | 100 | 100 | 80 | 60 |

   The weights are left unchanged here: with a compensator, the current tuning tracks better, and the margin question becomes one of how well the delay is known.

2. **With compensation, the limit cycle on CARLA came from the predictor's model, not the controller.** The compensator predicts the car's motion over the delay with the controller's model. On the own model, compensation removes the problem (0.028 m). On CARLA it did not. Hypotheses that were tested and rejected: feeding the disturbance estimate into the predictor (worse, 0.281 m), and the observer itself (0.248 m without it, still a limit cycle). What remained was the model: CARLA's Mini turns **1.8× (10 m/s) to 3.9× (20 m/s) more yaw per degree of steering** than the config model predicts. In steady state the observer hides this. In a 80 ms prediction it does not.

### System identification of the CARLA car

[sysid_carla.py](sysid_carla.py) drives the MPC on four scenarios (5–20 m/s, curves, a lane change and tight urban turns), logs state and applied steering, and fits the bicycle model ([src/analysis/sysid.py](src/analysis/sysid.py)):

- **m, l_f, l_r** are read from CARLA's physics; **C_αf, C_αr, I_z** are fitted.
- **Output-error fit.** Each 0.5 s window of the log is simulated from its measured initial state with the measured steering; the error in v_y and r at the window end is minimised (Nelder-Mead in log space, several I_z starts). An equation-error fit, which differentiates the noisy yaw rate, failed (R² = 0.01). The output-error formulation also matches what the predictor needs: motion over tens to hundreds of milliseconds.
- **Validated on synthetic data:** recovers known parameters within 2% on clean data and keeps R²(r) > 0.9 with noise ([tests/test_sysid.py](tests/test_sysid.py)).

| Parameter | Config model | Identified (CARLA) |
|---|---|---|
| m [kg] | 1367 | 1130 (CARLA) |
| l_f / l_r [m] | 1.10 / 1.40 | 0.75 / 1.76 (CARLA) |
| C_αf [N/rad] | 19 000 | 87 500 |
| C_αr [N/rad] | 33 000 | 41 900 |
| I_z [kg m²] | 3000 | 1260 |
| Understeer gradient [rad·s²/m] | 0.022 (strong understeer) | 0.001 (near neutral) |

Fit quality over 713 windows: R² of the 0.5 s prediction **0.98 for yaw rate**, 0.80 for lateral velocity. The result is written to [src/config/carla_mini_identified.yaml](src/config/carla_mini_identified.yaml), and `carla_compare.py --vehicle-file` gives it to all controllers (MPC model, Stanley feedforward, compensator). The speed profile stays the same.

### Result 4: with the identified model, the limit cycles are gone and the MPC is the most accurate in every nominal and compensated case

| Scenario (identified model, CARLA) | MPC | Stanley | CARLA PID |
|---|---|---|---|
| highway_curves | **0.005** / 0.02 | 0.009 / 0.03 | 0.670, dep. |
| highway_fast | **0.005** / 0.03 | 0.010 / 0.03 | 0.731, dep. |
| highway_ramp | **0.003** / 0.01 | 0.004 / 0.02 | 0.600 |
| double_lane_change | **0.003** / 0.01 | 0.007 / 0.03 | 0.173 |
| low_friction | **0.006** / 0.02 | 0.008 / 0.03 | 0.620 |
| urban_turns | **0.022** / 0.06 | 0.068 / 0.15 | 0.877, dep., LC |
| urban_hills | **0.016** / 0.05 | 0.051 / 0.12 | 0.810, dep., LC |
| roundabout | **0.014** / 0.06 | 0.047 / 0.13 | 0.696, dep. |

| 80 ms delay (identified model, CARLA) | MPC | Stanley | MPC + comp. | Stanley + comp. |
|---|---|---|---|---|
| highway_curves | 0.311, LC | 0.655, LC, dep. | **0.006** | 0.010 |
| urban_turns | 0.072, LC | 0.070 | **0.057** | 0.076 |
| urban_hills | 0.084, LC | 0.053 | **0.042** | 0.058 |

<table>
  <tr><th>Config model</th><th>Identified model</th></tr>
  <tr>
    <td><img src="assets/results/comparison/urban_turns_config_model.png" width="100%"></td>
    <td><img src="assets/results/comparison/urban_turns_identified_model.png" width="100%"></td>
  </tr>
</table>

- **No limit cycle with compensation** in any scenario, for both controllers. The highway error with 80 ms delay drops from 0.262 m to **0.006 m**.
- Highway RMSE drops 4× for the MPC (0.020 → 0.005 m). On the highway Stanley comes close (0.009 m) once its feedforward is right; in town the MPC stays ~3× better, because its preview sees the turn coming.
- **Uncompensated 80 ms delay still limit-cycles the MPC.** A better model does not change the delay margin of the aggressive tuning; the compensator (or a detuned R) is required.
- CARLA's PID does not use the vehicle model and is unchanged.

### Why MPC, then?

On a perfectly known plant a tuned Stanley controller is as good (Result 1). The MPC earns its place on the cases that matter for a product: a plant that differs from the design model (Result 2: the offset-free observer keeps it at 2–3 cm while Stanley drifts to 9–14 cm), preview of upcoming curvature (urban routes, Result 4), and explicit actuator constraints with a stability certificate. The delay study also shows the cost of its aggressive tuning, and that a delay compensator is only as good as the model inside it, which is why system identification is part of the pipeline.

**Runtime:** ≈ 9 ms per step for the MPC on CARLA in no-rendering mode (QP + tick), ≈ 1 ms for the baselines; the full comparison takes ~11 min (config model) and ~8 min (identified model) on an RTX 3070 with CARLA rendering off.

---

## Continuous Integration

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push and pull request:

1. **Tests**: the full pytest suite with coverage on Python 3.10, 3.11 and 3.12.
2. **Closed-loop smoke run + KPI gate**: simulates the 90° junction at 12 m/s and fails the build if RMSE > 0.05 m, peak deviation > 0.12 m, or any QP solve fails ([ci/check_kpis.py](ci/check_kpis.py)). The current controller reaches 0.021 m / 0.054 m. Unit tests can pass while closed-loop tracking quietly gets worse; this catches that.
3. **Quick Monte Carlo** (5 samples) to confirm the robustness pipeline still runs end to end. Plots and JSON reports are uploaded as build artifacts.

---

## Constraints

| Constraint | Value | Where enforced |
|---|---|---|
| Steering angle | δ ∈ [−π/6, +π/6] | QP (propagated) + post-clamp |
| Steering rate | Δδ ∈ [−0.05, +0.05] rad/step | QP (per-step box) + post-clamp |
| Longitudinal accel | a ∈ [−8, +2] m/s² | Static post-clamp on speed controller |
| Lateral accel | a_lat ≤ 4.0 m/s² | Indirect, via velocity reference shaping in speed planner |
| Tyre slip angle (plant) | α ∈ [−0.35, +0.35] rad | Approximate friction-limit cutoff |
| Longitudinal velocity | ẋ ∈ [1, 40] m/s | Plant numerical bounds |

---

## Evaluation

All scenarios run for 20 s at Ts = 20 ms on the nonlinear plant. KPIs are computed **only while the vehicle is on the path**. The junction path is ~62 m long, so averaging over the full 20 s would dilute the error with time spent driving past its end. `RMSE path distance` is the distance to the closest path point and does not depend on how the reference is indexed.

Reproduce with `python benchmark_scenarios.py --compare-time-mode`.

### Results table (path-indexed reference, current controller)

| Trajectory | vx (m/s) | Planner | RMSE path dist (m) | max path dist (m) | δ saturation | Slip clips (front) | x_dot_ref range | Original controller RMSE (m) | Legacy time-indexed RMSE e_y (m) |
|---|---|---|---|---|---|---|---|---|---|
| Sinusoidal | 8 | Mark 1 | 0.003 | 0.006 | 0.0% | 0 | [8.00, 8.00] | 0.078 | 0.577 |
| Sinusoidal | 8 | Mark 2 | 0.003 | 0.006 | 0.0% | 0 | [8.00, 8.00] | 0.078 | 0.577 |
| Sinusoidal | 12 | Mark 1 | 0.002 | 0.006 | 0.0% | 0 | [12.00, 12.00] | 0.103 | 0.269 |
| Sinusoidal | 12 | Mark 2 | 0.002 | 0.006 | 0.0% | 0 | [12.00, 12.00] | 0.103 | 0.269 |
| Long wavy | 8 | Mark 1 | 0.003 | 0.007 | 0.0% | 0 | [8.00, 8.00] | 0.065 | 0.302 |
| Long wavy | 8 | Mark 2 | 0.003 | 0.007 | 0.0% | 0 | [8.00, 8.00] | 0.065 | 0.302 |
| Long wavy | 12 | Mark 1 | 0.010 | 0.026 | 0.0% | 0 | [8.66, 12.00] | 0.117 | 1.552 |
| Long wavy | 12 | Mark 2 | **0.005** | 0.024 | 0.0% | 0 | [8.68, 11.45] | 0.085 | 0.405 |
| 90° junction | 8 | Mark 1 | 0.017 | 0.055 | 0.9% | 121 | [5.66, 8.00] | 0.056 | 0.780 |
| 90° junction | 8 | Mark 2 | 0.014 | 0.035 | 1.8% | 95 | [5.66, 8.00] | 0.057 | 2.519 |
| 90° junction | 12 | Mark 1 | 0.021 | 0.054 | 1.2% | 118 | [5.66, 12.00] | 0.062 | 2.016 |
| 90° junction | 12 | Mark 2 | **0.012** | 0.035 | 2.8% | 67 | [5.66, 12.00] | 0.080 | 6.189 |
| Aggressive wavy | 4 | Mark 1 | 0.849 | 2.334 | 72.4% | 149 | [2.52, 4.00] | 1.512 | 7.492 |
| Aggressive wavy | 4 | Mark 2 | 0.767 | 1.990 | 70.3% | 0 | [2.78, 4.00] | 1.466 | 10.389 |

"Original controller" is the same scenario before the [cornering offset fix](#cornering-offset-fix): 3–50× larger errors on the feasible paths, almost all of it steady-state cornering offset. The last column re-runs the current controller with the legacy time-indexed reference. On the feasible paths its errors are 45–500× larger, and it is what produced the planner gaps reported in earlier versions of this README.

QP solver failures: 0 on every feasible scenario; 4 on the infeasible aggressive path with Mark 1 (the controller falls back to the shifted previous solution, see [Real-time and Numerics](#real-time-and-numerics)).

---

## Regime Analysis

### Regime 1: Below-limit (sinusoidal, long wavy at 8 m/s)

<table>
  <tr><th width="700">Mark 1 — sinusoidal, 8 m/s</th></tr>
  <tr><td align="center" width="700"><img src="assets/results/sine_wave_model_1/animation__sine_lane_change__model_1__default__8mps.gif" width="700"></td></tr>
  <tr><td align="center" width="700"><img src="assets/results/sine_wave_model_1/path-tracking__sine_lane_change__model_1__default__8mps.png" width="420"> <img src="assets/results/sine_wave_model_1/error-map__sine_lane_change__model_1__default__8mps.png" width="420"></td></tr>
</table>

Peak lateral acceleration demand stays below the planner's a_lat_max = 4.0 m/s², so both planners output a constant speed and the closed-loop runs are **bit-for-bit identical**. This control case shows that planner differences elsewhere come only from binding velocity constraints. Tracking error is 2–3 mm RMSE (0.07–0.10 m before the cornering fix, when the steady offset in each bend dominated).

### Regime 2: Curvature-limited (long wavy highway, 12 m/s)

<table>
  <tr><th>Mark 1</th><th>Mark 2</th></tr>
  <tr>
    <td><img src="assets/results/long_wavy_inter_model_1/path-tracking__long_wavy_highway__model_1__intermediate__12mps.png" width="100%"></td>
    <td><img src="assets/results/long_wavy_inter_model_2/path-tracking__long_wavy_highway__model_2__intermediate__12mps.png" width="100%"></td>
  </tr>
  <tr>
    <td><img src="assets/results/long_wavy_inter_model_1/error-map__long_wavy_highway__model_1__intermediate__12mps.png" width="100%"></td>
    <td><img src="assets/results/long_wavy_inter_model_2/error-map__long_wavy_highway__model_2__intermediate__12mps.png" width="100%"></td>
  </tr>
</table>

Mark 2's 70 m preview lowers the speed before curves (reference range 8.7–11.5 m/s), and RMSE drops from 0.010 m to **0.005 m**. Neither planner saturates the steering or the tyres. In absolute terms both planners track within 3 cm peak; the preview planner's advantage is real but only millimetres. The 4.3× gap with 22% saturation reported in an earlier version was caused by the time-indexed reference: the reference point ran ahead of the decelerating car, so the controller was steering toward a point that was not where the car should be.

### Regime 3: Step-change geometry (90° junction)

<table>
  <tr><th>Mark 1 — 8 m/s</th><th>Mark 2 — 8 m/s</th></tr>
  <tr>
    <td><img src="assets/results/90_junction_model_1/animation__junction_90__model_1__default__8mps.gif" width="100%"></td>
    <td><img src="assets/results/90_junction_model_2/animation__junction_90__model_2__default__8mps.gif" width="100%"></td>
  </tr>
  <tr>
    <td><img src="assets/results/90_junction_model_1/error-map__junction_90__model_1__default__8mps.png" width="100%"></td>
    <td><img src="assets/results/90_junction_model_2/error-map__junction_90__model_2__default__8mps.png" width="100%"></td>
  </tr>
</table>

Both planners take the 8 m radius corner within 0.012–0.021 m RMSE and a peak deviation of 0.035–0.055 m. The curvature step (straight line directly into an 8 m arc) briefly saturates the steering (1–3% of on-path time) and clips the front tyre slip 67–121 times. This step is now where almost all of the remaining error comes from: the feedforward follows the previewed curvature, but the car cannot rotate instantly. At 12 m/s Mark 2 is better (0.012 m vs 0.021 m), because it enters the corner more slowly. Before the cornering fix Mark 1 looked better (0.062 vs 0.080 m); that ranking came from the steady offset, not the planners.

### Regime 4: Kinematically infeasible path (aggressive wavy, 4 m/s)

<table>
  <tr><th width="700">Mark 2 — 4 m/s</th></tr>
  <tr><td align="center" width="700"><img src="assets/results/long_wavy_aggressive_model_2/animation__long_wavy_highway__model_2__aggressive__4mps.gif" width="700"></td></tr>
  <tr><td align="center" width="700"><img src="assets/results/long_wavy_aggressive_model_2/path-tracking__long_wavy_highway__model_2__aggressive__4mps.png" width="420"> <img src="assets/results/long_wavy_aggressive_model_2/error-map__long_wavy_highway__model_2__aggressive__4mps.png" width="420"></td></tr>
</table>

The vehicle's minimum turning radius is `L / tan(δ_max) = 2.5 / tan(30°) = 4.33 m`. This path has a minimum radius of 1.58 m, and **30.5% of it is tighter than the car can physically turn at any speed**. Steering saturates ~71% of the time and RMSE is ~0.8 m for both planners (1.5 m before the cornering fix). No speed planner or controller tuning can fix this; the path itself must respect the vehicle's curvature limit. A planner-level fix would be to clip path curvature to `tan(δ_max)/L` before tracking.

---

## Real-time and Numerics

- **QP caching:** the condensed matrices (H, F, constraint maps) depend only on the speed. They are cached per 0.1 m/s, so the online work is one matrix–vector product plus the OSQP solve. Closed-loop step (controller + 30-sub-step plant): **≈ 7 ms** mean on the benchmark scenarios, against a 20 ms period. The feedforward and observer add two matrix–vector products and a 2×2 solve per step. In CARLA the step including the simulator tick is 12.5 ms.
- **Solver accuracy:** `eps_abs = eps_rel = 1e-5` (see Stability, level 2).
- **Failure handling:** if the QP solver fails, the controller applies the shifted previous optimal sequence (standard receding-horizon fallback) and counts the event (`qp_fail_count`) instead of aborting the run.
- The Hessian is positive definite by construction (R ≻ 0). The PSD projection remains only as a guard and is skipped when not needed.

---

## Implementation Stack

- **Language**: Python 3.10+
- **QP solver**: OSQP (via `qpsolvers`)
- **Numerical**: NumPy, SciPy (DARE, discrete Lyapunov equation)
- **Logging**: stdlib `logging`, JSON run logs
- **Testing**: pytest, 175 unit and integration tests (incl. LQR equivalence, Lyapunov certificate, value-function decrease, delay compensation, reference indexing, cornering offset, CARLA frame conventions, baselines, scenario geometry and system identification), GitHub Actions CI with a closed-loop KPI gate
- **Simulation (SIL)**: CARLA 0.9.15, synchronous and no-rendering mode, Python client API, `GlobalRoutePlanner` (networkx)
- **Visualization**: matplotlib

---

## Project Structure

```
vehicle-mpc-controller/
├── main.py                       # single scenario run (CLI)
├── benchmark_scenarios.py        # full scenario matrix -> results table
├── stability_analysis.py         # Lyapunov / region-of-attraction report
├── robustness_study.py           # Monte Carlo: model error, noise, delay
├── carla_run.py                  # CARLA 0.9.15 SIL run vs own model (needs a CARLA server)
├── carla_compare.py              # 8 CARLA scenarios x {MPC, Stanley, CARLA PID}, nominal + 80 ms delay
├── sysid_carla.py                # identify the CARLA car's bicycle model from driving logs
├── tune_stanley.py               # Stanley gain grid search with Monte Carlo sensor noise
├── requirements.txt              # runtime dependencies
├── requirements-dev.txt          # + pytest, pytest-cov
├── ci/check_kpis.py              # closed-loop KPI regression gate
├── .github/workflows/ci.yml
├── src/
│   ├── analysis/
│   │   ├── robustness.py         # delay margin, Monte Carlo sampling and statistics
│   │   ├── stability.py          # linear certificate, J* decrease, region of attraction
│   │   └── sysid.py              # output-error fit of C_af, C_ar, I_z
│   ├── carla_bridge/
│   │   ├── frames.py             # CARLA <-> project frames, steering / pedal mapping (no carla import)
│   │   ├── carla_plant.py        # synchronous CARLA session, vehicle, chase camera, plant interface
│   │   └── scenarios.py          # scenario routes (GlobalRoutePlanner / lane trace), lane-change offsets
│   ├── config/
│   │   ├── mini_cooper_s.yaml    # vehicle + MPC + baseline parameters
│   │   ├── carla_scenarios.yaml  # CARLA comparison scenarios
│   │   ├── carla_mini_identified.yaml  # identified CARLA vehicle (written by sysid_carla.py)
│   │   └── trajectories.yaml
│   ├── controllers/
│   │   ├── speed_planner/
│   │   │   ├── speed_planner_mark1.py
│   │   │   └── speed_planner_mark2.py
│   │   ├── baselines.py          # Stanley (+ feedforward, integral) and CARLA VehiclePIDController port
│   │   ├── delay_compensation.py # predictor through in-flight steering commands
│   │   └── mpc_controller.py     # condensed QP MPC, DARE terminal cost, cornering feedforward, disturbance observer
│   ├── factories/
│   ├── models/
│   │   ├── nonlinear_plant.py
│   │   └── vehicle_param.py
│   ├── simulation/
│   │   ├── path_reference.py     # closest-point / arc-length reference
│   │   └── simulator.py
│   ├── trajectories/
│   ├── utils/
│   └── visualization/
├── assets/results/               # figures used in this README
└── tests/
    ├── test_baselines.py
    ├── test_bicycle_model.py
    ├── test_carla_frames.py
    ├── test_cornering_feedforward.py
    ├── test_mpc_controller.py
    ├── test_path_reference.py
    ├── test_simulator_error.py
    ├── test_robustness.py
    ├── test_speed_planner.py
    ├── test_stability.py
    └── test_sysid.py
```

---

## Known Limitations and Future Work

1. **Linear tyre model.** Constant cornering stiffness with a hard slip-angle clip at ±0.35 rad. A Pacejka magic-formula model would capture the smooth saturation curve and friction-circle coupling between Fx and Fy.
2. **Forward-Euler prediction model** with a 6 m/s minimum model speed. Switching to ZOH would remove the model–plant mismatch at low speed.
3. **Abrupt curvature changes.** The remaining peaks (model and CARLA) occur where path curvature jumps (straight to arc). The disturbance observer is deliberately slow (≈ 0.4 s) and assumes a constant disturbance; a speed-scheduled observer or clothoid-smoothed references would reduce these peaks.
4. **No tyre or curvature awareness in the MPC.** Slip-angle constraints in the QP, and clipping path curvature to the vehicle's turning limit, would address Regimes 3 and 4.
5. **Static longitudinal acceleration constraint**, decoupled lateral/longitudinal control, no friction circle.
6. **No state estimator.** Measurement noise is fed to the controller directly. A Kalman filter with the bicycle model would reduce steering jitter, and realistic sensor errors (GNSS bias, IMU drift, latency) are not modelled.
7. **Stability evidence for the nonlinear loop is empirical** (levels 2–3). A formal terminal set and invariance proof for the constrained, nonlinear system is not part of this project.
8. **Understeer-unaware speed planning.** The planner assumes the nominal vehicle. An online estimate of the understeer gradient, or a steering-authority check (`L/R + K_us·a_y < δ_max`), would remove the junction's residual failures.
9. **Pure transport delay only.** A steering actuator with finite bandwidth (rate and lag dynamics) is not modelled, and the compensator assumes a fixed delay. CARLA applies the steering command without lag; the CARLA delay tests add a pure transport delay in the bridge, not actuator dynamics.
10. **Uncompensated delay still breaks the MPC.** With 80 ms delay and no compensator, the MPC limit-cycles even with the identified model; the tuning is aggressive (linear delay margin 40–60 ms). A more conservative R, or a tuning scheduled on the known delay, is the alternative to relying on the compensator.
11. **One linear model for 5–20 m/s.** The identified model predicts yaw rate well (R² 0.98) but lateral velocity less so (R² 0.80); the PhysX tyres are nonlinear and speed-dependent. A speed-scheduled or online-adapted model would help most at the speed extremes. Stanley's gains were not retuned for the identified model.
12. **Scenario gaps.** The low_friction scenario (CARLA tyre friction × 0.4) did not change any result, because the routes stay well below the friction limit; a real limit-handling test needs higher speed or tighter curves. Town07 (rural hills) is not in the base CARLA package, so slopes are only covered by the Town04 ramp and Town03.
13. **CARLA as the only external plant.** CARLA's PhysX vehicle model is a game-engine model, not a validated vehicle-dynamics tool (such as IPG CarMaker) or vehicle test data. It shows the controller works on a plant it was not designed with, not that the tuning transfers to a real car.

---

## Reproducing the Results

```bash
pip install -r requirements-dev.txt
python -m pytest                                   # 175 tests
python main.py --trajectory long_wavy_highway --preset intermediate --vx 12 --planner model_2
python benchmark_scenarios.py --compare-time-mode  # results table
python stability_analysis.py --save-assets         # Lyapunov report (~20 min; --quick for ~1 min)
python robustness_study.py --save-assets           # Monte Carlo (~25 min on 16 cores; --quick for ~1 min)
```

CARLA run (needs CARLA 0.9.15 running and the matching `carla` client in a Python 3.7–3.10 environment, e.g. `pip install carla==0.9.15`):
```bash
# start CarlaUE4.exe -RenderOffScreen first
# (not -quality-level=Low: it crashes with a shader error when a script switches towns)
python carla_run.py --record                       # auto route on Town04 at 15 m/s -> runs/carla/
python carla_run.py --spawn 273 --vx 15 --delay-comp 0
```

Baseline comparison and system identification (`pip install networkx` for CARLA's route planner):
```bash
python tune_stanley.py                             # Stanley gain search on the own model (no CARLA needed)
python carla_compare.py                            # all scenarios, config model -> runs/carla_compare/
python sysid_carla.py                              # fit the CARLA car -> src/config/carla_mini_identified.yaml
python carla_compare.py --vehicle-file src/config/carla_mini_identified.yaml --out runs/carla_compare_identified
python carla_compare.py --scenarios urban_turns --controllers mpc stanley   # a subset
```

`main.py` options: `--trajectory {sine_lane_change, constant_zero, long_wavy_highway, junction_90}`, `--preset`, `--vx`, `--planner {model_1, model_2}`, `--reference-mode {path, time}`, `--terminal-cost {dare, output}`, `--save-figures DIR` (save plots and GIF instead of showing them), `--no-animation`. Each run writes a JSON log to `runs/mini_baseline/run_log.json`.

---

## Relevance to Automotive Industry

| Project Implementation | Industry Equivalent | Functional Context |
| :--- | :--- | :--- |
| **Linear Bicycle Model + QP MPC** | ADAS Lateral Controller | Lane Centering (LKA) & Lane Change Assist (LCA) |
| **Lyapunov certificate + region of attraction** | Controller verification evidence | Stability argument for a safety case (ISO 26262 / SOTIF context) |
| **Offset-free MPC with disturbance observer** | Integral action / adaptive feedforward in LKA | Zero steady-state lane offset despite tyre and load variation |
| **CARLA SIL with frame-checked bridge** | SIL validation on an independent plant | Testing a controller against a simulator it was not designed with |
| **Stanley and CARLA PID baselines on 8 scenarios** | Controller benchmarking | Justifying a controller choice against simpler alternatives |
| **Output-error system identification from CARLA logs** | Vehicle parameter identification | Fitting the controller model to the actual vehicle before calibration |
| **Monte Carlo over mass, tyres, noise, delay** | Statistical robustness validation | Statistical release evidence (failure rate with confidence interval) |
| **Delay-compensating predictor** | EPS latency handling | Keeping lateral control stable with real steering-actuator delay |
| **CI with closed-loop KPI gate** | Continuous SIL regression testing | Blocking changes that degrade tracking performance |
| **Arc-length path reference** | Frenet-frame path following | Decoupling lateral control from longitudinal progress |
| **Curvature Preview Planner** | Predictive Cruise Control | Speed profiling based on horizon map data (PCC) |
| **Constraint Handling (δ, Δδ, a)** | Actuator Safety Layer | Enforcing actuator and safety-related limits in vehicle-control software |
| **Config-Driven Parameterization** | Variant Management | AUTOSAR-adjacent calibration and software versioning |
| **JSON Telemetry Logging** | Data Analytics Pipeline | In-vehicle data logging for KPI & regression analysis |
| **175-Test Automated Suite** | V&V Workflow | Regression testing and controller validation |

---

## Author

**Mahesa Putranata**<br>
Master’s Student in Automation & Safety — University of Duisburg-Essen<br>
Bachelor of Engineering in Electrical Engineering — University of Duisburg-Essen × University of Indonesia<br>
Research Assistant, Digital Signal Processing Group, UDE


[LinkedIn](https://linkedin.com/in/mahesa-putranata) · [GitHub](https://github.com/mahesaputranata)
