"""Fit a small joint-space prior across several contact and load settings.

Candidate evaluations are offline MuJoCo simulations, with no ROS imports.
"""

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim import H, copy_trial, metrics
from train import initial
from trot import DOMAIN, TestWave, params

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
    (1.0, 0.95, 0.006, 9, 0.96, 0.6),
    (0.65, 1.24, 0.009, 5, 0.93, 0.5),
    (0.75, 1.11, 0.007, 9, 1.04, 0.8),
    (1.0, 0.79, 0.008, 2, 0.96, 0.7),
    (0.55, 1.05, -0.007, 7, 0.94, 1.0),
    (0.25, 0.84, -0.009, 3, 1.07, 0.7),
    (0.50, 0.93, 0.003, 10, 0.96, 0.2),
    (0.125, 1.24, -0.001, 2, 1.11, 0.4),
    (0.85, 1.05, -0.008, 6, 1.06, 0.3),
    (0.15, 0.99, 0.004, 4, 0.94, 0.1),
    (0.90, 1.18, 0.009, 10, 0.92, 0.4),
    (0.45, 0.75, 0.0, 5, 1.07, 0.2),
)


def episode(spec):
    z, goal, period, cycles, case = spec
    ramp = math.ceil(0.94 / (H * period))
    b = initial(*case[:3])
    params_now = params(z)
    r = copy_trial(b, TestWave(b.raw, params_now, period))
    r.latency_ms = case[3]
    r.k_scale = case[4]
    r.d_scale = math.sqrt(case[4])
    if case[5]:
        rng = np.random.default_rng(8773)
        sig = np.array([0.0025] * 3 + [0.002] * 3) * case[5]
        r.noise = lambda: rng.normal(size=6) * sig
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
    wrong = 0.0 if np.dot(a[:3], goal) > 0 else 10.0
    tracking = 3.6 * speed + 1.5 * tail + 1.35 * dist + wrong
    tracking += (
        675.0 * max(0.0, 0.041 - a[1])
        + 240.0 * max(0.0, abs(a[0]) - 0.009)
        + 85.0 * max(0.0, abs(a[2]) - 0.022)
    )
    tracking += 185.0 * max(0.0, 0.027 - stride[-3:, 1].min())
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


def rank(vals, cases, n):
    mat = np.array([v[0] for v in vals]).reshape(len(cases), n)
    return 0.33 * mat[0] + 0.42 * mat.mean(axis=0) + 0.25 * mat.max(axis=0)


def fit(pool, name, axis, period, seed, mode, generations, sigma):
    path = Path(name + ".json")
    rng = np.random.default_rng(seed)
    center = start(axis, mode)
    mu = len(DOMAIN)
    pop = 35
    elites = 12
    goal = np.eye(3)[axis] * 0.05
    C = np.eye(mu) * 0.56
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
        pair = [1 + step % 16, 1 + (step + 9) % 16, 17 + (step * 5) % 12, 17 + (step * 5 + 7) % 12]
        full = (step + 1) % 30 == 0 or step in (0, generations - 1)
        tests = CASES if full else tuple(CASES[i] for i in [0] + pair)
        cycles = round((3.2 if full else 2.18) / (H * period))
        jobs = [(z, goal, period, cycles, case) for case in tests for z in x]
        vals = list(pool.map(episode, jobs))
        n += len(jobs)
        scores = rank(vals, tests, pop)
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
        sigma = max(0.014, sigma * 0.988)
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
            archive = sorted(keep + archive, key=lambda e: e["loss"])[:3]
        if full or (step + 1) % 15 == 0:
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


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        for config in sys.argv[1:]:
            name, axis, period, seed, mode, generations, sigma = config.split("-")
            fit(pool, name, int(axis), int(period), int(seed), mode, int(generations), float(sigma))
