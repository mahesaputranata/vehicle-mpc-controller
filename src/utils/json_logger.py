import json
from pathlib import Path
import numpy as np

def convert_numpy(obj):
    import numpy as np

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [convert_numpy(v) for v in obj]

    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)

    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)

    return obj

def save_run_json(path, t, X, U, refs=None, meta=None, cfg=None, extra=None, max_points=5000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    t = np.asarray(t).ravel()
    X = np.asarray(X)
    U = np.asarray(U)

    N = len(t)
    step = max(1, N // max_points)
    idx = np.arange(0, N, step)

    payload = {
        "meta": meta or {},
        "config": cfg or {},
        "summary": {},
        "data": {
            "t": t[idx].tolist(),
            "X": X[idx, :].tolist(),
            "U": U[idx, :].tolist() if U.ndim == 2 else U[idx].tolist(),
        },
        "refs": refs or {},
        "extra": extra or {},
    }


    if X.shape[1] == 6:
        x_dot = X[:,0]; y_dot = X[:,1]; psi = X[:,2]; psi_dot = X[:,3]
        payload["summary"].update({
            "max_abs_y_dot": float(np.max(np.abs(y_dot))),
            "max_abs_psi_dot": float(np.max(np.abs(psi_dot))),
            "max_abs_delta": float(np.max(np.abs(U[:,0]))) if U.ndim == 2 else None,
            "max_abs_a": float(np.max(np.abs(U[:,1]))) if (U.ndim == 2 and U.shape[1] > 1) else None,
            "max_abs_a_lat": float(np.max(np.abs(x_dot * psi_dot))),
        })

    with open(path, "w") as f:
        payload = convert_numpy(payload)
        json.dump(payload, f, indent=2)