"""Local identification from held reference changes in simulation."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from conventions import H
from sim import copy_trial, metrics, perturb
from train import initial
from trot import TestWave, params

CROSS = [
    (0.0, 1.0, 0.0, 0, 0.0, 1.0),
    (0.0, 1.26, 0.0, 1, 0.0, 1.0),
    (0.0, 0.8, 0.0, 2, 0.0, 1.0),
    (0.0, 1.0, -0.01, 0, 0.0, 1.0),
    (0.8, 1.0, 0.006, 0, 0.0, 1.0),
    (0.0, 1.0, 0.0, 3, 0.0, 0.94),
    (0.0, 1.0, 0.0, 3, 0.0, 1.06),
]


class Record(TestWave):
    def __init__(self, *args):
        super().__init__(*args)
        self.imu = []

    def __call__(self, o):
        g = -o[3:6]
        av = 4 * o[:3]
        self.imu.append((float(av[-1]), float(np.dot(g, av))))
        return super().__call__(o)


def measure(item):
    z, period, goal, stress = item
    b = initial(*stress[:3])
    ctrl = Record(b.raw, params(z), period)
    t = perturb(copy_trial(b, ctrl), *stress[3:])
    T = H * period
    out = t.run(goal, 14 * T, 5 * T)
    a = metrics(out)
    imu = np.mean(ctrl.imu[5 * period :], axis=0)
    return np.r_[a, imu]


def run(pool, path):
    data = json.loads(Path(path + ".json").read_text())
    z = np.array(data["top"][0]["z"])
    q = np.eye(3)[data["axis"]] * 0.05
    p = data["period"]
    perturbations = np.vstack((np.zeros((1, len(z))), np.eye(len(z)), -np.eye(len(z))))
    dx = 0.045
    jobs = [(z + d * dx, p, q, case) for case in CROSS for d in perturbations]
    a = np.array(list(pool.map(measure, jobs))).reshape(len(CROSS), len(perturbations), -1)
    mat = (a[:, 1 : len(z) + 1] - a[:, len(z) + 1 :]) / (2 * dx)
    m = mat.mean(axis=0)
    std = mat.std(axis=0)
    print(path, "mean/observed yaw rates", a[:, 0][:, [2, 10, 11]].round(4).tolist(), flush=True)
    for axis in range(3):
        scores = (m[:, axis] ** 2) / (std[:, axis] + 0.002)
        i = np.argsort(scores)[::-1][:4]
        print(
            axis, i.tolist(), m[i, :3].round(4).tolist(), std[i, axis].round(4).tolist(), flush=True
        )
    file = {
        "profile": path,
        "period": p,
        "z": z.tolist(),
        "command": q.tolist(),
        "stress": CROSS,
        "baseline": a[:, 0].tolist(),
        "difference": dx,
        "gradients": mat.tolist(),
    }
    Path(path + "-jacobian.json").write_text(json.dumps(file) + "\n")


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in sys.argv[1:]:
            run(pool, name)
