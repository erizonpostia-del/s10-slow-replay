"""Fit two gains at each profile, for commanded speed and measured yaw error."""

import json
from pathlib import Path

import numpy as np

from trot import DOMAIN, params


def fit(name, damping=0.026):
    j = json.loads(Path(name + "-jacobian.json").read_text())
    mats = np.array(j["gradients"])[:, :, :3].transpose(0, 2, 1)
    mat = mats.mean(axis=0)
    # fit the same response across the local set of load/contact conditions
    V = np.diag([1.0, 1.0, 0.55])
    A = np.vstack([V @ mat, V @ mats[0], *(V @ a * 0.49 for a in mats)])
    B = np.vstack([V, V, *[V * 0.49 for a in mats]])
    regularization = np.eye(len(DOMAIN))
    regularization[26:32, 26:32] *= 1.8
    regularization[:5, :5] *= 2.0
    gain = np.linalg.solve(A.T @ A + damping * damping * regularization, A.T @ B)
    gain = gain @ np.linalg.inv((mat + mats[0]) @ gain * 0.5)
    print(
        name,
        "z per 0.01",
        np.linalg.norm(0.01 * gain, axis=0).round(3).tolist(),
        "nominal",
        np.round(mats[0] @ gain, 3).tolist(),
    )
    print("component ranges", np.ptp(np.array([a @ gain for a in mats]), axis=0).round(2).tolist())
    p = params(j["z"])
    # Profile, not an ONNX file. It can be loaded without network access.
    rec = dict(
        period=j["period"],
        axis=int(np.argmax(j["command"])),
        speed=0.05,
        position=p.tolist(),
        gain=(DOMAIN[:, 1, None] * gain).tolist(),
    )
    Path(name + ".profile.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    import sys

    for tag in sys.argv[1:]:
        fit(tag)
