"""Fit offline, first to contact conditions, then also to latency and gains.

Candidate evaluations are offline MuJoCo simulations, with no ROS imports.
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from conventions import H
from sim import Trial, copy_trial, make_infer, metrics, mj, model, session
from trot import DOMAIN, TestWave, params

# mass increment (kg), friction, lateral COM offset (m), lag (ms), gain, IMU noise scale
BASIC = (
    (),
    (0.0, 0.72),
    (0.0, 1.3),
    (0.85, 1.0),
    (0.0, 1.0, -0.010),
    (0.0, 1.0, 0.01),
    (1.0, 0.84, -0.005),
    (0.75, 1.16, 0.005),
)
CASES = (
    (0.0, 1.0, 0.0, 0, 1.0, 0.0),
    (0.0, 0.72, 0.0, 1, 1.0, 0.0),
    (0.0, 1.3, 0.0, 0, 1.0, 0.0),
    (1.0, 1.0, 0.0, 3, 1.0, 0.0),
    (0.0, 1.0, -0.010, 0, 1.0, 0.0),
    (0.0, 1.0, 0.010, 0, 1.0, 0.0),
    (1.0, 0.85, -0.005, 3, 0.96, 1.0),
    (0.75, 1.16, 0.005, 4, 1.04, 0.0),
    (0.0, 1.0, 0.0, 0, 0.91, 0.0),
    (0.0, 1.0, 0.0, 0, 1.09, 0.0),
    (0.0, 1.0, 0.0, 6, 1.0, 0.0),
    (0.0, 1.0, 0.0, 2, 1.0, 1.0),
    (0.0, 1.0, 0.0, 10, 1.0, 0.0),
    (0.0, 1.0, 0.0, 3, 0.94, 0.0),
    (0.0, 1.0, 0.0, 3, 1.06, 0.0),
    (0.0, 1.0, -0.01, 2, 0.97, 0.0),
    (0.0, 1.0, 0.01, 2, 1.03, 0.0),
)


@lru_cache(maxsize=1)
def original():
    return make_infer(session())


@lru_cache(maxsize=14)
def initial(mass=0.0, mu=1.0, offset=0.0):
    m = model()
    if mass or offset or mu != 1.0:
        m.body_mass[1] += mass
        m.body_ipos[1, 1] += offset
        m.geom_friction[:, 0] = mu
        mj.mj_setConst(m, mj.MjData(m))
    return Trial(m, original()).settle()


def episode(spec):
    z, goal, period, cycles, case, stage = spec
    ramp = math.ceil(0.94 / (H * period))
    b = initial(*case[:3])
    params_now = params(z)
    r = copy_trial(b, TestWave(b.raw, params_now, period))
    if stage == 0:
        case = (*case, *(0.0,) * (3 - len(case)), 0, 1.0, 0.0)
    r.latency_ms = case[3]
    r.k_scale = case[4]
    r.d_scale = math.sqrt(case[4])
    if case[5]:
        rng = np.random.default_rng(8773)
        sig = np.array([0.0025] * 3 + [0.002] * 3) * case[5]

        def noise():
            return rng.normal(size=6) * sig

        r.noise = noise
    data = r.run(goal, period * H * (cycles + ramp), period * H * ramp)
    skip = data["skip"]
    a = metrics(data)
    tilt = math.acos(np.clip(np.min(data["up"][:, 2]), -1, 1))
    if tilt > 0.55 or data["x"][:, 2].min() < 0.23 or not np.all(np.isfinite(a)):
        return 220.0 + max(0.0, tilt), np.r_[a, 0.0, 0.0, 0.0]
    cases = data["vel"][skip:].reshape(cycles, period, 3)
    clips = data["clearance"][skip:].reshape(cycles, period, 4)
    peak = clips.max(axis=1)
    gap = peak.min(axis=0)
    duty = (clips > 0.001).mean(axis=(0, 1))
    stride = cases.mean(axis=1)
    inv = np.array([0.010, 0.011, 0.021])
    speed = np.linalg.norm((a[:3] - goal) / inv)
    tail = np.linalg.norm((stride[-max(2, cycles // 2) :].mean(axis=0) - goal) / inv)
    dist = np.linalg.norm((stride - goal) / inv, axis=1).mean()
    wrong = 0.0 if np.dot(a[:3], goal) > 0 else (3.0 if stage == 0 else 10.0)
    tracking = 3.5 * speed + 1.8 * tail + 1.4 * dist + wrong
    if stage == 0:
        jitter = np.linalg.norm(a[3:6] / [0.042, 0.035, 0.155])
        vertical = np.std(data["x"][skip:, 2])
        yaw = np.std(cases[:, :, 2])
        comfort = (
            0.91 * jitter
            + vertical * 190.0
            + a[8] * 0.45
            + max(0.0, a[8] - 3.25) * 3.0
            + max(0.0, yaw - 0.29) * 6.0
        )
        load = (
            a[6] / 165
            + max(a[6] - 160, 0.0) / 37
            + max(a[7] - 5.3, 0.0) * 0.95
            + max(a[7] - 6.3, 0.0) * 2.0
        )
        low = np.maximum(0.004 - gap, 0.0) / 0.004
        symmetry = peak.mean(axis=0).std()
        air = 1.4 * low.mean() + 2.25 * low.max() + 4.0 * np.maximum(0.12 - duty, 0.0).sum()
        feet = (
            air
            + symmetry * 82.0
            + max(0.0, peak.max() - 0.030) * 104.0
            + max(0.0, duty.max() - 0.55) * 8.0
        )
        score = tracking + comfort + load + feet + 0.055 * np.linalg.norm(z)
    elif stage == 1:
        jitter = np.linalg.norm(a[3:6] / [0.042, 0.035, 0.155])
        vertical = np.std(data["x"][skip:, 2])
        yaw = np.std(cases[:, :, 2])
        comfort = (
            1.19 * jitter
            + vertical * 250.0
            + a[8] * 0.55
            + max(0.0, a[8] - 2.0) * 3.0
            + max(0.0, yaw - 0.15) * 6.0
            + max(0.0, a[4] - 0.032) * 44.0
        )
        tr = data["torque"][skip:]
        joints = np.sqrt(np.mean(tr**2, axis=(0, 1)))
        load = (
            a[6] / 175
            + max(a[6] - 150, 0.0) / 35
            + max(a[7] - 5.4, 0.0) * 0.95
            + max(a[7] - 6.3, 0.0) * 2.0
        )
        load += 0.6 * np.linalg.norm(np.maximum(joints - np.tile([4.5, 3.0, 3.5, 0.45], 4), 0.0))
        load += 0.15 * max(0.0, np.max(abs(tr)) - 13.0)
        low = np.maximum(0.0035 - gap, 0.0) / 0.0035
        symmetry = peak.mean(axis=0).std()
        air = 1.4 * low.mean() + 2.25 * low.max() + 4.0 * np.maximum(0.12 - duty, 0.0).sum()
        feet = (
            air
            + symmetry * 82.0
            + max(0.0, peak.max() - 0.030) * 104.0
            + max(0.0, duty.max() - 0.55) * 8.0
        )
        score = tracking + comfort + load + feet + 0.03 * np.linalg.norm(z)
    else:
        jitter = np.linalg.norm(a[3:6] / [0.026, 0.025, 0.112])
        vertical = np.std(data["x"][skip:, 2])
        yaw = np.std(cases[:, :, 2])
        rates = np.diff(data["up"][skip:, :2], axis=0) / H
        swing = np.sqrt(np.mean(rates * rates))
        comfort = (
            1.58 * jitter
            + vertical * 505.0
            + a[8] * 1.25
            + max(0.0, a[8] - 0.68) * 1.5
            + max(0.0, yaw - 0.13) * 7.0
            + max(0.0, a[4] - 0.029) * 44.0
            + 2.0 * swing
        )
        tr = data["torque"][skip:]
        joints = np.sqrt(np.mean(tr**2, axis=(0, 1)))
        load = (
            a[6] / 175
            + max(a[6] - 150, 0.0) / 35
            + max(a[7] - 5.4, 0.0) * 0.95
            + max(a[7] - 6.3, 0.0) * 2.0
        )
        load += 0.6 * np.linalg.norm(np.maximum(joints - np.tile([4.5, 3.0, 3.5, 0.45], 4), 0.0))
        load += 0.24 * max(0.0, np.max(abs(tr)) - 11.0) + max(0.0, np.max(abs(tr)) - 18.0)
        load += 0.24 * np.linalg.norm(np.maximum(joints - np.tile([4.0, 2.0, 3.0, 0.40], 4), 0.0))
        load += 0.45 * max(0.0, a[7] - 4.7)
        low = np.maximum(0.0025 - gap, 0.0) / 0.0025
        symmetry = peak.mean(axis=0).std()
        air = 1.4 * low.mean() + 2.25 * low.max() + 4.0 * np.maximum(0.12 - duty, 0.0).sum()
        feet = (
            air
            + symmetry * 134.0
            + max(0.0, peak.max() - 0.015) * 154.0
            + max(0.0, duty.max() - 0.55) * 8.0
        )
        score = tracking + comfort + load + feet + 0.03 * np.linalg.norm(z)
    return score, np.r_[a, 1000.0 * min(gap), 1000.0 * peak.max(), np.min(duty)]


def start(axis, mode):
    z = np.zeros(len(DOMAIN))
    if mode == "neutral":
        b = {
            0: 0.184,
            1: 0.655,
            2: 0.139,
            3: -0.035,
            4: -0.040,
            5: -0.012,
            6: 0.005,
            7: 0.0,
            8: 0.0,
            13: 0.0,
            14: 0.0,
            15: 1.0,
            18: 0.0,
            19: 0.68,
            30: 0.63,
        }
        if axis == 2:
            b.update({5: 0.0, 6: 0.0, 7: -0.006, 8: 0.012, 18: 0.14})
        for i, q in b.items():
            z[i] = (q - DOMAIN[i, 0]) / DOMAIN[i, 1]
    elif mode != "zero":
        z = np.array(json.loads(Path(mode + ".json").read_text())["top"][0]["z"])
    return z


def rank(vals, cases, n, stage):
    mat = np.array([v[0] for v in vals]).reshape(len(cases), n)
    if stage == 0:
        return 0.38 * mat[0] + 0.41 * mat.mean(axis=0) + 0.21 * mat.max(axis=0)
    if stage == 1:
        return 0.29 * mat[0] + 0.47 * mat.mean(axis=0) + 0.24 * mat.max(axis=0)
    return 0.36 * mat[0] + 0.42 * mat.mean(axis=0) + 0.22 * mat.max(axis=0)


def fit(pool, name, axis, period, seed, mode, generations, sigma, stage):
    path = Path(name + ".json")
    rng = np.random.default_rng(seed)
    center = start(axis, mode)
    mu = len(DOMAIN)
    pop, elites = (33, 11) if stage == 0 else (35, 12)
    goal = np.eye(3)[axis] * 0.05
    C = np.eye(mu) if stage == 0 else np.eye(mu) * 0.56
    pathdir = np.zeros(mu)
    w = np.log(elites + 0.5) - np.log(np.arange(1, elites + 1))
    w /= w.sum()
    archive = []
    begin = time.perf_counter()
    n = 0
    for step in range(generations):
        samples = rng.normal(size=(pop, mu)) @ np.linalg.cholesky(C).T
        x = np.clip(center + sigma * samples, -3.32, 3.32)
        x[-1] = center
        if archive:
            x[-2] = archive[0]["z"]
        if stage == 0:
            pair = [1 + step % 7, 1 + (step + 3) % 7]
            full = (step + 1) % 18 == 0 or step in (0, generations - 1)
            tests = BASIC if full else ((), BASIC[pair[0]], BASIC[pair[1]])
        else:
            pair = [1 + step % 16, 1 + (step + 5) % 16, 1 + (step + 10) % 16]
            full = (step + 1) % 30 == 0 or step in (0, generations - 1)
            tests = CASES if full else tuple(CASES[i] for i in [0] + pair)
        cycles = round((3.2 if full else 2.18) / (H * period))
        jobs = [(z, goal, period, cycles, case, stage) for case in tests for z in x]
        vals = list(pool.map(episode, jobs))
        n += len(jobs)
        scores = rank(vals, tests, pop, stage)
        order = np.argsort(scores)
        elite = x[order[:elites]]
        new = w @ elite
        dif = (elite - center) / sigma
        pathdir = 0.76 * pathdir + math.sqrt(1.0 - 0.76**2) * (new - center) / (
            sigma * np.linalg.norm(w)
        )
        C = (
            0.939 * C
            + 0.042 * (dif.T * w) @ dif
            + 0.019 * np.outer(pathdir, pathdir)
            + np.eye(mu) * 0.0006
        )
        center = new
        if stage == 0:
            sigma = max(0.029, sigma * 0.978)
        elif stage == 1:
            sigma = max(0.012, sigma * 0.987)
        else:
            sigma = max(0.010, sigma * 0.986)
        if full:
            keep = []
            for i in order[:8]:
                if not np.isfinite(scores[i]):
                    continue
                keep.append(
                    dict(
                        z=x[i].tolist(),
                        params=params(x[i]).tolist(),
                        loss=float(scores[i]),
                        metrics=vals[i][1].tolist(),
                        check=[
                            dict(case=case, metrics=vals[j * pop + i][1].tolist())
                            for j, case in enumerate(tests)
                        ],
                        generation=step + 1,
                    )
                )
            archive = sorted(keep + archive, key=lambda e: e["loss"])[: (6 if stage == 0 else 3)]
        if full or (step + 1) % (9 if stage == 0 else 15) == 0:
            elapsed = time.perf_counter() - begin
            best = archive[0]
            payload = dict(
                axis=axis,
                period=period,
                generations=step + 1,
                seed=seed,
                evaluations=n,
                top=archive,
            )
            path.with_suffix(".tmp").write_text(json.dumps(payload, indent=1) + "\n")
            path.with_suffix(".tmp").replace(path)
            print(
                name,
                step + 1,
                round(scores[order[0]], 2),
                round(best["loss"], 2),
                np.round(best["metrics"], 4).tolist(),
                round(elapsed, 1),
                flush=True,
            )
    return archive


# (output name, target axis, period, seed, initializer, rounds, scale, stage)
RUNS = [
    ("broad1", 1, 14, 9201, "neutral", 180, 0.62, 0),
    ("broad2", 2, 14, 9202, "neutral", 162, 0.58, 0),
    ("fine1", 1, 14, 9401, "broad1", 210, 0.145, 1),
    ("fine2", 2, 14, 9402, "broad2", 210, 0.14, 1),
    ("ease1", 1, 14, 9901, "fine1", 214, 0.19, 2),
    ("ease2", 2, 14, 9902, "fine2", 214, 0.18, 2),
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=[r[0] for r in RUNS])
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for row in RUNS:
            if row[0] in options.names:
                fit(pool, *row)
