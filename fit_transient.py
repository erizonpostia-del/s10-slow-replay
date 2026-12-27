"""Optimize transient feedforward terms using offline entry replays."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from controller import Pilot, profiles
from sim import H, copy_trial, perturb
from train import CASES, initial


def trial(job):
    pair, axis, v, caseID, coeff = job
    case = CASES[caseID]
    base = initial(*case[:3])
    par = profiles(*pair, use_entry=False)
    par[axis] = (*par[axis][:3], coeff)
    p = Pilot(base.infer, par, base.ticks, use_observer=False)
    t = perturb(copy_trial(base, p), case[3], case[5], case[4])
    g = np.eye(3)[axis] * v
    d = t.run(g, 2.52, 0.0)
    travel = np.cumsum(d["vel"] * H, axis=0)
    ideal = np.maximum(0.0, 0.02 * np.arange(1, len(travel) + 1) - 0.20)[:, None] * g
    err = travel - ideal
    scale = [0.008, 0.010, 0.041]
    peak = np.abs(err).max(axis=0)
    norm = np.linalg.norm(err / scale, axis=1)
    tail = np.mean(err[-42:], axis=0)
    x = np.abs(d["torque"]).max()
    tilt = np.degrees(np.arccos(np.clip(d["up"][:, 2].min(), -1, 1)))
    risk = max(0.0, x - 18.0) * 0.32 + max(0.0, tilt - 1.6) * 1.4 + max(0.0, tilt - 3.0) * 12.0
    quality = 0.35 * norm.max() + 0.89 * norm.mean() + 0.61 * np.linalg.norm(tail / scale)
    return float(risk + quality + np.linalg.norm(coeff) * 5.0), [
        *tail,
        *peak,
        float(x),
        float(tilt),
    ]


def fit(pool, pair, axis, rounds=48):
    rng = np.random.default_rng(3331 + axis)
    pop = 22
    all_cases = [
        (0, 0.05),
        (1, 0.05),
        (2, 0.05),
        (3, 0.05),
        (4, 0.05),
        (5, 0.05),
        (6, 0.05),
        (7, 0.05),
        (8, 0.05),
        (9, 0.05),
        (0, 0.025),
        (0, 0.075),
        (12, 0.05),
    ]
    center = np.zeros(6)
    sigma = 0.026
    best = None
    cost = 1000.0
    for r in range(rounds):
        full = r % 10 == 0 or r == rounds - 1
        candidates = np.clip(center + sigma * rng.normal(size=(pop, 6)), -0.045, 0.045)
        candidates[-1] = center
        candidates[-2] = best if best is not None else np.zeros(6)
        cases = all_cases if full else [all_cases[i] for i in [0, 1 + r % 12, 1 + (r + 5) % 12]]
        tasks = [(pair, axis, v, i, c) for i, v in cases for c in candidates]
        out = list(pool.map(trial, tasks, chunksize=2))
        mat = np.array([q[0] for q in out]).reshape(len(cases), pop)
        scores = 0.4 * mat[0] + 0.45 * mat.mean(axis=0) + 0.15 * mat.max(axis=0)
        order = np.argsort(scores)
        center = np.average(candidates[order[:6]], axis=0, weights=[6, 5, 4, 3, 2, 1])
        sigma *= 0.94
        if full:
            i = order[0]
            if scores[i] < cost:
                best = candidates[i].copy()
                cost = scores[i]
                result = dict(
                    axis=axis,
                    coeff=best.tolist(),
                    cases=cases,
                    score=float(cost),
                    rows=[out[j * pop + i][1] for j in range(len(cases))],
                )
                Path(pair[axis - 1] + "-bias.json").write_text(json.dumps(result, indent=1) + "\n")
            print(
                axis,
                r,
                round(cost, 3),
                np.round(best, 4).tolist(),
                np.round(result["rows"][0], 4).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    pair = tuple(sys.argv[1:3]) or ("load1", "dusk2")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for a in [1, 2]:
            fit(pool, pair, a)
