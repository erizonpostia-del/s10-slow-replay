"""Extra deterministic screen using different simulation and sensor seeds.

The parameter box is a design choice, not an estimate of real S10 variability.
Report failures as well as successes. Shuffle-free seeds keep rows traceable.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import precision, tilt_degrees
from controller import Pilot, profiles
from sim import copy_trial, metrics, perturb
from train import initial

SEED = 714291
N = 100


def evaluate(job):
    idx, pair, base_seed = job
    rng = np.random.default_rng(base_seed + idx)
    mass, mu, com_y = rng.uniform(0, 1), rng.uniform(0.72, 1.30), rng.uniform(-0.01, 0.01)
    lag, gain = int(rng.integers(0, 11)), rng.uniform(0.91, 1.09)
    imu_bias = rng.normal(size=6) * [0.0005, 0.0005, 0.0008, 0.001, 0.001, 0.001]
    imu_sigma = rng.uniform(0.1, 1.0)
    base = initial(mass, mu, com_y)
    entries = []
    for axis in range(3):
        p = Pilot(base.infer, profiles(*pair), base.ticks)
        trial = perturb(copy_trial(base, p), lag, 0, gain)
        generator = np.random.default_rng(10 * base_seed + 3 * idx + axis)

        def measurement_noise():
            sigma = np.array([0.0025] * 3 + [0.002] * 3) * imu_sigma
            return imu_bias + generator.normal(size=6) * sigma

        trial.noise = measurement_noise
        log = trial.run(np.eye(3)[axis] * 0.05, 9.52, 1.68)
        m = metrics(log)
        # Velocities in the body heading frame. Always report the complete trial.
        d = log["vel"].mean(axis=0)
        if not np.isfinite(np.r_[m, d]).all():
            raise ArithmeticError(f"non-finite row {idx}, axis {axis}")
        entries.append(
            dict(
                steady=m[:3].tolist(),
                full=d.tolist(),
                first_second=log["vel"][:50].mean(axis=0).tolist(),
                last_mode=p.axis,
                max_tilt_deg=tilt_degrees(log),
                max_abs_Nm=float(np.abs(log["torque"]).max()),
            )
        )
    return dict(
        index=idx,
        mass=mass,
        mu=mu,
        com_y=com_y,
        lag=lag,
        gain=gain,
        bias=imu_bias.tolist(),
        noise_scale=imu_sigma,
        tests=entries,
    )


def summarize(rows):
    out = []
    for axis in range(3):
        block = [row["tests"][axis] for row in rows]
        values = np.array([t["steady"] for t in block])
        primary = values[:, axis]
        full = np.array([t["full"][axis] for t in block])
        first = np.array([t["first_second"][axis] for t in block])
        positive = (primary > 0) & (full > 0)
        result = dict(
            both_positive=int(positive.sum()),
            first_second_positive=int((first > 0).sum()),
            inside_10mm_or_mrad=int((abs(primary - 0.05) <= 0.010).sum()),
            failed_indices=np.flatnonzero(~positive).tolist(),
            min=values.min(axis=0).tolist(),
            max=values.max(axis=0).tolist(),
            median=np.median(values, axis=0).tolist(),
            worst_index=int(primary.argmin()),
            peak_tilt_deg=max(t["max_tilt_deg"] for t in block),
            peak_abs_Nm=max(t["max_abs_Nm"] for t in block),
        )
        out.append(result)
        print(
            axis,
            result["both_positive"],
            "/",
            len(rows),
            "in band",
            result["inside_10mm_or_mrad"],
            "range",
            np.round([primary.min(), primary.max()], 5).tolist(),
            "worst row",
            result["worst_index"],
            "failed",
            result["failed_indices"],
        )
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", nargs=2, default=("load1", "dusk2"))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    pair = tuple(args.profiles)
    base_seed = 9812943 if args.fresh else SEED
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = list(pool.map(evaluate, ((i, pair, base_seed) for i in range(N))))
    doc = precision(dict(seed=base_seed, n=N, profiles=pair, summary=summarize(data), rows=data))
    Path("fresh.json" if args.fresh else "extra.json").write_text(
        json.dumps(doc, allow_nan=False, indent=1) + "\n", encoding="utf-8"
    )
