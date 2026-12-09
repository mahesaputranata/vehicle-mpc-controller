import numpy as np
import matplotlib.pyplot as plt


from pathlib import Path


def _finish(fig_name, save_dir, tag):
    if save_dir is None:
        plt.show()
        return
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / f"{fig_name}__{tag}.png", dpi=120, bbox_inches="tight")
    plt.close()


def plot_mpc_analysis(t, X, U, X_ref, Y_ref, psi_ref, meta, x_dot_ref=None, save_dir=None, tag="run"):
    """Path-tracking and error-map figures. Shown interactively unless save_dir is given."""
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
    _finish("path-tracking", save_dir, tag)

    # 2. Tracking Error Map
    plt.figure()
    plt.scatter(X[:, 4], X[:, 5], c=np.abs(metrics.get("path_dist", metrics["e_y"])), cmap="plasma", s=8)
    plt.colorbar(label="|distance to path| [m]")
    plt.axis("equal")
    plt.grid(True)
    plt.title("Tracking Error Map")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    _finish("error-map", save_dir, tag)
