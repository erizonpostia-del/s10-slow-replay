"""Replay closed-loop observations through the Python and C++ filters."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from controller import Pilot, profiles
from sim import Trial, copy_trial, make_infer, model, session


class Recorder:
    def __init__(self, stock, params, start, records):
        self.pilot = Pilot(stock, params, start)
        self.stock = stock
        self.reset = start
        self.records = records

    def __call__(self, observation):
        base = self.stock(observation)
        action = self.pilot(observation)
        row = np.concatenate([observation, base, action])
        self.records.append((self.reset, self.pilot.axis, row))
        self.reset = -1
        return action


def records(pair):
    params = profiles(*pair)
    rows = []
    bare = make_infer(session())
    first = Recorder(bare, params, 0, rows)
    original = Trial(model(), first).settle()
    # Different starts, return transitions and a short interrupted gait.
    for j in range(3):
        trace = Recorder(bare, params, original.ticks, rows)
        trial = copy_trial(original, trace)
        for axis, speed, duration in (
            (j, 0.05, 490),
            (j, 0.0, 72),
            ((j + 1) % 3, 0.05, 228),
            ((j + 2) % 3, 0.05, 146),
            (0, 0.55, 155),
            (1, -0.05, 37),
            (0, 0.00, 80),
            (j, 0.05, 9),
            (2, 0.0, 30),
            (0, -0.05, 165),
            (0, 0.0, 100),
        ):
            cmd = np.eye(3)[axis] * speed
            for _ in range(duration):
                trial.tick(cmd)
    # Adversarially short switches and exact interface boundaries.
    rng = np.random.default_rng(20261227)
    seq = Recorder(bare, params, 154, rows)
    obs = np.zeros(57, np.float32)
    obs[5] = -1.0
    for j in range(1900):
        if j % 11 == 0:
            obs[6:9] = 0.0
            obs[6 + j % 3] = rng.choice([-0.05, 0.0, 0.010, 0.016, 0.025, 0.05, 0.083, 0.097, 0.2])
        obs[:3] = rng.normal(0.0, 0.012, 3)
        if j % 97 == 0:
            obs[2] = 0.85
        obs[5] = -0.95 if j % 137 == 0 else -1.0
        if j % 173 == 0:
            obs[7] += 0.01
        obs[41:57] = seq(obs)
    return rows


def run(exe, pair):
    lines = records(pair)
    payload = "".join(
        f"{start} {mode} " + " ".join(f"{float(v):.9g}" for v in row) + "\n"
        for start, mode, row in lines
    )
    proc = subprocess.run(
        [str(Path(exe).resolve())],
        input=payload.encode("ascii"),
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    summary = json.loads(proc.stdout)
    if summary["rows"] != len(lines) or summary["max_abs"] > 1e-5:
        raise ValueError("Trace mismatch")
    print(summary)
    Path("crosscheck.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1], tuple(sys.argv[2:4]) or ("load1", "dusk2"))
