import numpy as np
import matplotlib.pyplot as plt


def plot_mpc_analysis(t, X, U, X_ref, Y_ref, psi_ref, meta, x_dot_ref=None):
    metrics = meta["metrics"]

    # 1. Path Tracking: Reference vs Actual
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

    # 2. Tracking Error Map
    plt.figure()
    plt.scatter(X[:, 4], X[:, 5], c=np.abs(metrics["e_y"]), cmap="plasma", s=8)
    plt.colorbar(label="|e_y| [m]")
    plt.axis("equal")
    plt.grid(True)
    plt.title("Tracking Error Map")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.show()