"""Calibrate a stride displacement estimator from simulated encoder and IMU data."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from controller import Pilot, profiles
from sim import H, Trial, make_infer, mj, model, session


@lru_cache(maxsize=1)
def original():
    return make_infer(session())


def record(job):
    seed, pair = job
    rng = np.random.default_rng(seed)
    # Simulate intervention on payload, lateral COM, friction, servo timing and gains.
    m = model()
    m.body_mass[1] += rng.uniform(0.0, 1.2)
    m.body_ipos[1, 1] += rng.uniform(-0.011, 0.011)
    m.geom_friction[:, 0] = rng.uniform(0.70, 1.34)
    mj.mj_setConst(m, mj.MjData(m))
    trial = Trial(m, original()).settle()
    pilot = Pilot(trial.infer, profiles(*pair), trial.ticks, use_observer=False)
    pilot.probe = np.zeros(2)
    trial.latency_ms = int(rng.integers(0, 13))
    trial.k_scale = rng.uniform(0.90, 1.1)
    trial.d_scale = np.sqrt(trial.k_scale)
    constant_bias = rng.normal(size=6) * [0.0005, 0.0005, 0.0008, 0.001, 0.001, 0.001]

    def imu():
        return constant_bias + rng.normal(size=6) * [0.0025, 0.0025, 0.0025, 0.002, 0.002, 0.002]

    trial.noise = imu
    snapshots = []
    forward = rng.uniform(-0.024, 0.024)
    lateral = rng.uniform(-0.021, 0.021)
    req = float(rng.choice([0.025, 0.04, 0.05, 0.05, 0.05, 0.06, 0.075]))

    def infer(o):
        if pilot.count >= 70 and pilot.axis == 1:
            m = min(1.0, (pilot.count - 70) / 21.0)
            pilot.probe[:] = m * forward, m * lateral
        snapshots.append(np.r_[o[:6], o[9:21], o[25:41]])
        return pilot(o)

    trial.infer = infer
    # First entry tick is debounced. Each later block is one complete 14-tick cycle.
    trial.tick((0.0, req, 0.0))
    snapshots.clear()
    n = 18
    d = trial.run((0.0, req, 0.0), n * 14 * H, 0.0)
    if pilot.axis != 1 or pilot.count != n * 14 or d["up"][:, 2].min() < 0.98:
        return None
    allobs = np.array(snapshots).reshape(n, 14, 34)
    # The pre-action observation at t uses velocity up to that time.
    # Supervise the previous 14 displacements ending with the last observation.
    target = d["vel"][13:-1].reshape(n - 1, 14, 3).mean(axis=1)
    return allobs[4:], target[3:, :2]


def gather(pair, count):
    with ProcessPoolExecutor(max_workers=5) as pool:
        blocks = list(pool.map(record, ((682400 + i, pair) for i in range(count)), chunksize=2))
    used = [b for b in blocks if b is not None]
    print("usable", len(used), len(blocks), flush=True)
    x, y = map(np.asarray, zip(*used))
    np.savez_compressed("stride_samples.npz", obs=x, v=y)


if __name__ == "__main__":
    gather(
        tuple(sys.argv[1:3]) or ("load1", "dusk2"), int(sys.argv[3]) if len(sys.argv) > 3 else 820
    )
