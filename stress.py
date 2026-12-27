"""Stress the three pure commands and all three stops on a flat plane.

Rows 0-16 reuse the development conditions. Rows 17-48 use seeded
combinations of those factors. This is a sensitivity screen, not a field
success probability. No measured error distribution is assumed.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import precision, tilt_degrees
from controller import Pilot, profiles
from sim import copy_trial, metrics, perturb
from train import CASES, initial


def conditions():
    rng = np.random.default_rng(271226)
    # Added mass, contact friction, y offset of base inertial frame, lag,
    # proportional gain multiplier, noise amplitude.
    random_cases = [
        (
            round(rng.uniform(0.0, 1.0), 4),
            round(rng.uniform(0.72, 1.30), 4),
            round(rng.uniform(-0.01, 0.01), 5),
            int(rng.integers(0, 11)),
            round(rng.uniform(0.91, 1.09), 4),
            round(rng.uniform(0.1, 1.0), 4),
        )
        for _ in range(32)
    ]
    return list(CASES) + random_cases


def run_one(job):
    pair, idx, case = job
    b = initial(*case[:3])
    result = []
    for axis in range(3):
        p = Pilot(b.infer, profiles(*pair), b.ticks)
        t = perturb(copy_trial(b, p), case[3], case[5], case[4])
        cmd = np.eye(3)[axis] * 0.05
        log = t.run(cmd, 9.52, 1.68)
        stop = t.run((0.0, 0.0, 0.0), 2.8, 1.4)
        stats = metrics(log)
        pos = stop["x"] - stop["x"][0]
        result.append(
            dict(
                steady_twist=stats[:3].tolist(),
                tilt_deg=tilt_degrees(log),
                peak_Nm=float(abs(log["torque"]).max()),
                rms_max_Nm=float(stats[7]),
                load_Nm2=float(stats[6]),
                xy_after_stop_m=float(np.linalg.norm(pos[:, :2], axis=1).max()),
                yaw_after_stop_rad=float(abs(pos[:, 3]).max()),
                last_mode=p.axis,
            )
        )
    return dict(index=idx, case=case, filtered=result)


def report(rows):
    out = {}
    for title, block in [("development", rows[:17]), ("mixed", rows[17:])]:
        results = []
        for axis in range(3):
            all_entries = [r["filtered"][axis] for r in block]
            speed = np.array([e["steady_twist"] for e in all_entries])
            good = speed[:, axis] > 0
            results.append(
                dict(
                    n=len(block),
                    positive=int(good.sum()),
                    min=speed.min(axis=0).tolist(),
                    max=speed.max(axis=0).tolist(),
                    max_abs_error=float(abs(speed[:, axis] - 0.05).max()),
                    peak_tilt_deg=max(e["tilt_deg"] for e in all_entries),
                    max_stop_m=max(e["xy_after_stop_m"] for e in all_entries),
                    max_stop_rad=max(e["yaw_after_stop_rad"] for e in all_entries),
                )
            )
            print(
                title,
                axis,
                good.sum(),
                len(good),
                speed[:, axis].min().round(5),
                speed[:, axis].max().round(5),
                round(results[-1]["peak_tilt_deg"], 3),
            )
        out[title] = results
    return out


if __name__ == "__main__":
    pair = tuple(sys.argv[1:3]) or ("load1", "dusk2")
    jobs = [(pair, i, case) for i, case in enumerate(conditions())]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run_one, jobs, chunksize=1))
    rec = precision(dict(profiles=pair, summary=report(rows), rows=rows))
    Path("stress.json").write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
