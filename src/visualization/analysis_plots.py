import numpy as np
import matplotlib.pyplot as plt

def plot_mpc_analysis(t, X, U, X_ref, Y_ref, psi_ref, meta, x_dot_ref=None):
    metrics = meta["metrics"]
    analysis = meta["analysis"]

    # 1. Path Tracking
    plt.figure()
    plt.plot(X_ref, Y_ref, label="Reference")
    plt.plot(X[:, 4], X[:, 5], label="Actual")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Path Tracking: Reference vs Actual")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.show()

    # 2. Lateral Error
    plt.figure()
    plt.plot(t, metrics["e_y"])
    plt.grid(True)
    plt.title(f"Lateral Error e_y  |  RMSE = {analysis['RMSE_e_y']:.4f} m")
    plt.xlabel("Time [s]")
    plt.ylabel("e_y [m]")
    plt.show()

    # 3. Heading Error
    plt.figure()
    plt.plot(t, metrics["e_psi"])
    plt.grid(True)
    plt.title(f"Heading Error e_psi  |  RMSE = {analysis['RMSE_e_psi']:.4f} rad")
    plt.xlabel("Time [s]")
    plt.ylabel("e_psi [rad]")
    plt.show()

    # 4. Steering Angle
    plt.figure()
    plt.plot(t, metrics["delta"])
    plt.grid(True)
    plt.title(f"Steering Angle δ  |  max = {analysis['max_delta']:.4f} rad")
    plt.xlabel("Time [s]")
    plt.ylabel("δ [rad]")
    plt.show()

    # 5. Steering Rate
    delta_rate = np.diff(metrics["delta"]) / meta["Ts"]
    t_rate = t[1:]
    plt.figure()
    plt.plot(t_rate, delta_rate)
    plt.grid(True)
    plt.title(f"Steering Rate dδ/dt  |  max = {analysis['max_delta_rate']:.4f} rad/s")
    plt.xlabel("Time [s]")
    plt.ylabel("dδ/dt [rad/s]")
    plt.show()

    # 6. Yaw Rate
    plt.figure()
    plt.plot(t, metrics["yaw_rate"])
    plt.grid(True)
    plt.title(f"Yaw Rate ψ_dot  |  max = {analysis['max_yaw_rate']:.4f} rad/s")
    plt.xlabel("Time [s]")
    plt.ylabel("Yaw rate [rad/s]")
    plt.show()

    # 7. Lateral Velocity
    plt.figure()
    plt.plot(t, metrics["vy"])
    plt.grid(True)
    plt.title("Lateral Velocity v_y")
    plt.xlabel("Time [s]")
    plt.ylabel("v_y [m/s]")
    plt.show()

    # 8. Acceleration Command
    plt.figure()
    plt.plot(t, metrics["acc"])
    plt.grid(True)
    plt.title(f"Acceleration Command a  |  mean abs = {analysis['mean_acc']:.4f}")
    plt.xlabel("Time [s]")
    plt.ylabel("a [m/s²]")
    plt.show()

    # 9. Speed Tracking
    if x_dot_ref is not None:
        plt.figure()
        plt.plot(t, x_dot_ref, label="v_x ref")
        plt.plot(t, X[:, 0], label="v_x actual")
        plt.grid(True)
        plt.legend()
        plt.title("Longitudinal Speed Tracking")
        plt.xlabel("Time [s]")
        plt.ylabel("v_x [m/s]")
        plt.show()

    # 10. Curvature Map
    dX = np.gradient(X_ref)
    dY = np.gradient(Y_ref)
    ddX = np.gradient(dX)
    ddY = np.gradient(dY)
    curvature = (dX * ddY - dY * ddX) / np.maximum((dX**2 + dY**2)**1.5, 1e-9)
    curvature = np.nan_to_num(curvature)

    plt.figure()
    plt.scatter(X_ref, Y_ref, c=curvature, cmap="coolwarm", s=8)
    plt.colorbar(label="Curvature [1/m]")
    plt.axis("equal")
    plt.grid(True)
    plt.title("Trajectory Curvature Map")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.show()

    # 11. Error Map
    plt.figure()
    plt.scatter(X[:, 4], X[:, 5], c=np.abs(metrics["e_y"]), cmap="plasma", s=8)
    plt.colorbar(label="|e_y| [m]")
    plt.axis("equal")
    plt.grid(True)
    plt.title("Tracking Error Map")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.show()

    # 12. Curvature vs Error
    plt.figure()
    plt.scatter(curvature, metrics["e_y"], s=8, alpha=0.5)
    plt.grid(True)
    plt.title("Lateral Error vs Path Curvature")
    plt.xlabel("Curvature [1/m]")
    plt.ylabel("e_y [m]")
    plt.show()

    # 13. Steering Phase Portrait
    plt.figure()
    plt.scatter(metrics["e_y"], metrics["delta"], s=8, alpha=0.5)
    plt.grid(True)
    plt.title("Steering Phase Portrait")
    plt.xlabel("e_y [m]")
    plt.ylabel("δ [rad]")
    plt.show()