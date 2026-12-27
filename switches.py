"""Abrupt commands and stopping motion, reusing identical pre-switch states."""

import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from controller import Pilot, profiles
from sim import Trial, copy_trial, make_infer, metrics, model, session


@lru_cache(maxsize=1)
def ready():
    return Trial(model(), make_infer(session())).settle()


@lru_cache(maxsize=8)
def entered(pair, axis, duration):
    b = ready()
    t = copy_trial(b, Pilot(b.infer, profiles(*pair), b.ticks))
    cmd = tuple(np.eye(3)[axis] * 0.05)
    for _ in range(duration):
        t.tick(cmd)
    return t


def trial(spec):
    pair, old, n, extra, new = spec
    origin = entered(pair, old, n)
    t = copy_trial(origin, copy.deepcopy(origin.infer))
    prev_cmd = np.eye(3)[old] * 0.05
    for _ in range(extra):
        t.tick(prev_cmd)
    before = t.raw.copy()
    start = t.infer.phase
    goal = np.zeros(3) if new == -1 else np.eye(3)[new % 3] * (0.55 if new == 3 else 0.05)
    log = t.run(goal, 2.8 if new == -1 else 4.2, 1.4)
    pose = log["x"] - log["x"][0]
    step_change = np.abs(np.diff(np.vstack([before, log["actions"]]), axis=0))
    a = metrics(log)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite metric")
    return dict(
        old=old,
        new=new,
        ticks=n + extra,
        phase=start,
        mean=a[:3].tolist(),
        vx_std=float(a[3]),
        vy_std=float(a[4]),
        yaw_std=float(a[5]),
        translation_m=float(np.linalg.norm(pose[:, :2], axis=1).max()),
        rotation_rad=float(np.abs(pose[:, 3]).max()),
        lift_m=float(np.abs(pose[:, 2]).max()),
        peak_tilt_deg=float(np.degrees(np.arccos(np.clip(log["up"][:, 2].min(), -1.0, 1.0)))),
        peak_torque_Nm=float(abs(log["torque"]).max()),
        min_z=float(log["x"][:, 2].min()),
        max_action_change=float(step_change.max()),
        final_mode=t.infer.axis,
    )


def run(pair, processes=3):
    tasks = [
        (pair, a, n, j, b)
        for a in range(3)
        for b in (-1, 0, 1, 2, 3)
        if b != a
        for n, offsets in ((0, (1, 2, 6, 11, 16, 20, 24)), (210, range(14)))
        for j in offsets
    ]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        results = list(pool.map(trial, tasks, chunksize=4))
    early = [v for v in results if v["ticks"] < 25]
    for group in (early, [v for v in results if v["ticks"] >= 25]):
        print("tests", len(group))
        for b in (-1, 0, 1, 2, 3):
            rows = [v for v in group if v["new"] == b]
            ma = [
                round(max(v[k] for v in rows), 5)
                for k in (
                    "translation_m",
                    "rotation_rad",
                    "peak_tilt_deg",
                    "peak_torque_Nm",
                    "max_action_change",
                )
            ]
            speeds = np.array([x["mean"] for x in rows])
            print(
                b,
                ma,
                speeds.min(axis=0).round(4).tolist(),
                speeds.max(axis=0).round(4).tolist(),
                sorted(set(x["final_mode"] for x in rows)),
            )
    Path(pair[0] + "-switches.json").write_text(
        json.dumps(results, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run(tuple(sys.argv[1:3]) or ("load1", "dusk2"))
