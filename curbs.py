"""Screen paired flat ground, curb approach and traversal cases."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from controller import Pilot, profiles
from conventions import H
from sim import Trial, copy_trial, make_infer, metrics, model, session


@lru_cache(maxsize=1)
def weights():
    return make_infer(session())


@lru_cache(maxsize=2)
def ready(h, width=0.25, at=1.6):
    # Known flat ground elevation and fixed single low curb across y.
    xml = (
        ""
        if not h
        else f'<geom name="low_step" type="box" pos="{at + width * 0.5} -2.5 {h * 0.5}" size="{width * 0.5} 1.9 {h * 0.5}" friction="1 0.01 0.001"/>'
    )
    m = model(extra=xml)
    return Trial(m, weights()).settle()


def compare(args):
    h, v, warm = args
    width = 0.25
    at = 1.6
    b = ready(h, width, at)
    p = Pilot(b.infer, profiles(), b.ticks)

    def command(t):
        if t < warm:
            return (0.05, 0, 0)
        return (v, 0, 0)

    seconds = warm + 4.0 / v
    a = copy_trial(b).run(command, seconds, 0.0)
    x = copy_trial(b, p).run(command, seconds, 0.0)
    rec = dict(
        h=h,
        v=v,
        warm=warm,
        identical=all(np.array_equal(a[k], x[k]) for k in ("x", "vel", "torque", "up", "actions")),
    )
    for mode, log in [("stock", a), ("candidate", x)]:
        tilt = np.degrees(np.arccos(np.clip(log["up"][:, 2], -1.0, 1.0)))
        pose = log["x"]
        hit = np.flatnonzero(pose[:, 0] >= at + width + 0.6)
        rec[mode] = dict(
            finish=pose[-1].tolist(),
            tilt=float(tilt.max()),
            min_z=float(pose[:, 2].min()),
            clear_time=float(hit[0] * H) if hit.size else None,
            crossed=bool(
                hit.size
                and pose[-1, 0] >= at + width + 0.6
                and tilt.max() < 35
                and np.abs(pose[:, 1] + 2.5).max() < 1.25
            ),
            metrics=metrics(log).tolist(),
        )
    return rec


if __name__ == "__main__":
    tasks = [
        (h, v, w)
        for h in (0.025, 0.05, 0.075, 0.10, 0.125)
        for v in (0.6, 0.95, 1.2)
        for w in (0.0, 2.0)
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(compare, tasks))
    Path("curbs.json").write_text(json.dumps(rows, indent=1) + "\n")
    for temp in (0.0, 2.0):
        part = [r for r in rows if r["warm"] == temp]
        print(
            temp,
            "seconds primer",
            len(part),
            "pairs",
            sum(r["identical"] for r in part),
            "identical transients",
            sum(r["stock"]["crossed"] for r in part),
            "stock crossed",
            sum(r["candidate"]["crossed"] for r in part),
            "candidate crossed",
        )
    if any(r["warm"] == 0 and not r["identical"] for r in rows):
        raise RuntimeError("Direct bypass changed a run")
    if any(r["stock"]["crossed"] and not r["candidate"]["crossed"] for r in rows):
        raise RuntimeError("Lost a crossing")
