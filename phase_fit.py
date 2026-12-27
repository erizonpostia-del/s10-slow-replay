"""Laboratory only. Regularized phase correction to reduce velocity ripple."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim import SCALE, H, P, copy_trial, metrics, perturb, smooth
from train import CASES, initial
from trot import TestWave

N = 14
HARMONICS = 4
ncoef = 16 * (2 * HARMONICS + 1)
angles = np.arange(N) * np.pi * 2 / N
basis = np.column_stack(
    [np.ones(N)]
    + [fn(h * angles) * h ** (-0.72) for h in range(1, HARMONICS + 1) for fn in (np.sin, np.cos)]
)
scales = np.tile([0.009, 0.013, 0.026, 0.30], 4)


def residual(z):
    return ((basis @ z.reshape(-1, 16)) * scales / SCALE)[:, P].astype(np.float32)


class Calmer(TestWave):
    def __init__(self, start, p, z):
        super().__init__(start, p, N)
        self.offset = residual(z)

    def __call__(self, o):
        i = self.i
        return super().__call__(o) + smooth(i * H / self.ramp) * self.offset[i % N]


@lru_cache(maxsize=4)
def pos(name):
    return np.asarray(json.loads(Path(name + ".profile.json").read_text())["position"])


def assess(job):
    name, axis, z, idx = job
    goal = np.eye(3)[axis] * 0.05
    case = CASES[idx]
    b = initial(*case[:3])
    policy = Calmer(b.raw, pos(name), z)
    t = perturb(copy_trial(b, policy), case[3], case[5], case[4])
    log = t.run(goal, 9 * N * H, 4 * N * H)
    a = metrics(log)
    k = log["skip"]
    v = log["vel"][k:].reshape(-1, N, 3)
    h = log["x"][k + 1 :, 2].reshape(-1, N)
    u = log["up"][k:, :2].reshape(-1, N, 2)
    clear = log["clearance"][k:].reshape(-1, N, 4)
    peaks = clear.max(axis=1).mean(axis=0)
    torque = log["torque"][k:]
    j = np.sqrt(np.mean(torque**2, axis=(0, 1)))
    peak = np.max(abs(torque), axis=(0, 1))
    # One residual vector for the mean, the cycle shape, the deviation between
    # cycles, and limit penalties. Normalization avoids dependence on N.
    factor = N**-0.5
    vel = v.mean(axis=0)
    vertical = h.mean(axis=0)
    up = u.mean(axis=0)
    gap = np.maximum(0.0, 0.0025 - peaks)
    q = np.concatenate(
        [
            (a[:3] - goal) / [0.004, 0.004, 0.009],
            (v.mean(axis=1).std(axis=0) / [0.011, 0.011, 0.023]),
            ((vel - a[:3]) / [0.012, 0.013, 0.071] * factor).ravel(),
            (vertical - vertical.mean()) / 0.00093 * factor,
            (up * factor / 0.009).ravel(),
            ((np.roll(up, 1, axis=0) - up) * factor / (0.26 * H)).ravel(),
            np.maximum(0.0, j - np.tile([3.7, 2.7, 3.0, 0.34], 4))
            / np.tile([0.92, 0.62, 0.83, 0.33], 4),
            np.maximum(0.0, peak - np.tile([10.0, 9.0, 9.0, 1.8], 4)) / 3.0,
            np.sqrt(np.mean(torque**2, axis=(0, 1))) / 10.0,
            gap / 0.0015,
            (peaks - peaks.mean()) / 0.005,
            np.maximum(0.0, np.array([a[8] - 1.5])) / 0.6,
        ]
    )
    return q, np.r_[a, h.std() * 1000, peak.max(), peaks.min()]


def solve(pool, name, axis, out, steps, seed):
    rng = np.random.default_rng(seed)
    z = np.zeros(ncoef)
    if Path(out + ".json").exists():
        raise FileExistsError("Use a clean directory for phase fitting")
    root = time.time()
    hard = (0, 1, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16)

    def call(params, subset):
        vals = list(
            pool.map(assess, ((name, axis, y, key) for y in params for key in subset), chunksize=2)
        )
        q, obs = map(np.asarray, zip(*vals))
        q = q.reshape(len(params), len(subset), -1)
        q[:, 0] *= np.sqrt(len(subset) * 0.63)
        obs = obs.reshape(len(params), len(subset), -1)
        return q.reshape(len(params), -1) / np.sqrt(len(subset)), obs

    def quality(q, p):
        return np.sum(q * q, axis=1) + 0.35 * np.sum(p * p, axis=1)

    def examine(z):
        q, m = call([z], hard)
        return quality(q, np.array([z]))[0], m[0]

    best, m = examine(z)
    keep = z.copy()
    print(name, "baseline", round(best, 3), m[0].round(4).tolist(), flush=True)
    for step in range(steps):
        key = int(rng.integers(1, len(CASES)))
        keys = [0, key]
        d = np.linalg.qr(rng.normal(size=(ncoef, 48)))[0].T
        radius = max(0.078, 0.32 * 0.96**step)
        q, obs = call([z, *(z + radius * d), *(z - radius * d)], keys)
        J = (q[1:49] - q[49:]) / (2 * radius)
        B = J @ J.T
        g = J @ q[0] + 0.35 * d @ z
        moves = []
        for eps in (0.6, 5.0, 40.0):
            inc = -np.linalg.solve(B + np.eye(len(d)) * eps, g) @ d
            inc /= max(1.0, np.linalg.norm(inc) / min(2.4, radius * 12))
            moves.extend([inc * s for s in (0.16, 0.42, 0.8, 1.2)])
        x = np.clip(z + np.array([np.zeros_like(z), *moves]), -2.0, 2.0)
        keys = [0, key, 1 + step % 16, 1 + (step + 7) % 16]
        q, obs = call(x, keys)
        scores = quality(q, x)
        ok = int(np.argmin(scores))
        z = x[ok].copy()
        if step % 2 == 0 or step == steps - 1:
            score, m = examine(z)
            if score < best:
                best = score
                keep = z.copy()
                blob = dict(
                    best=keep.tolist(),
                    shape=residual(keep).tolist(),
                    name=name,
                    axis=axis,
                    score=float(score),
                    step=step + 1,
                    seed=seed,
                    cases=hard,
                    metrics=m.tolist(),
                )
                Path(out + ".json").write_text(json.dumps(blob, indent=1) + "\n")
            elif score > best * 1.05:
                z = keep.copy()
            print(
                step + 1,
                round(best, 3),
                round(score, 3),
                ok,
                m[0].round(4).tolist(),
                round(time.time() - root, 1),
                flush=True,
            )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        for item in sys.argv[1:]:
            name, axis, out, steps, seed = item.split("-")
            solve(pool, name, int(axis), out, int(steps), int(seed))
