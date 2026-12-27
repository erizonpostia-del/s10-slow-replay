"""Compare the original model to the stateful wrapper in paired trials."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from controller import Pilot, profiles
from conventions import SDK_CMD, H
from sim import Trial, copy_trial, make_infer, metrics, mj, model, ort, session
from track import track

NOMINAL = (("forward", (0.05, 0, 0)), ("side", (0, 0.05, 0)), ("turn", (0, 0, 0.05)))
SCALED = tuple((f"scaled_{key}", tuple(SDK_CMD * np.asarray(cmd))) for key, cmd in NOMINAL)
OTHER = (
    ("fast", (0.5, 0, 0)),
    ("combined", (0.05, 0.05, 0)),
    ("other_turn", (0, 0, -0.05)),
    ("stand", (0, 0, 0)),
)


def tilt_degrees(log, start=0):
    return float(np.degrees(np.arccos(np.clip(log["up"][start:, 2].min(), -1.0, 1.0))))


def summarize(log, idle):
    a = metrics(log)
    k = log["skip"]
    torque = log["torque"][k:]
    load = np.sqrt(np.mean(torque**2, axis=(0, 1)))
    diff = log["x"][-1] - log["x"][0]
    stop = idle["x"] - idle["x"][0]
    # Delivered velocity ripple is a descriptive metric, not a gait score.
    return dict(
        steady_body_twist=a[:3].tolist(),
        twist_std=a[3:6].tolist(),
        world_delta_xyzyaw=diff.tolist(),
        integrated_body_twist=(H * log["vel"].sum(axis=0)).tolist(),
        z_std_mm=float(log["x"][k:, 2].std() * 1000.0),
        steady_peak_tilt_deg=tilt_degrees(log, k),
        all_peak_tilt_deg=tilt_degrees(log),
        torque_rms_Nm=load.tolist(),
        torque_squared_sum_Nm2=float(load @ load),
        max_joint_rms_Nm=float(load.max()),
        peak_abs_torque_Nm=float(np.abs(log["torque"]).max()),
        stop_peak_xy_m=float(np.linalg.norm(stop[:, :2], axis=1).max()),
        stop_peak_yaw_rad=float(abs(stop[:, 3]).max()),
        stop_steady_body_twist=metrics(idle)[:3].tolist(),
    )


def identical(a, b):
    return all(np.array_equal(a[key], b[key]) for key in ("actions", "x", "vel", "up", "torque"))


def precision(value):
    if isinstance(value, dict):
        return {key: precision(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [precision(x) for x in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8)
    return value


def run(pair, full, quick=False):
    m = track() if full else model()
    base = Trial(m, make_infer(session())).settle()
    rows = {}
    print(f"Scene: {m.ngeom} geoms. Policy clock: {H:g}s.")
    print("Case: stock -> filtered steady twist, units m/s, m/s, rad/s")
    for name, cmd in NOMINAL + (OTHER[:1] if quick else SCALED + OTHER):
        stats = {}
        traces = []
        stops = []
        for tag in ("stock", "filtered"):
            trial = copy_trial(base)
            if tag == "filtered":
                trial.infer = Pilot(base.infer, profiles(*pair), base.ticks)
            log = trial.run(cmd, 15.4, 1.4)
            idle = trial.run((0.0, 0.0, 0.0), 2.8, 1.4)
            if not all(np.isfinite(x["torque"]).all() for x in (log, idle)):
                raise ValueError(f"Invalid dynamics in {name}")
            stats[tag] = summarize(log, idle)
            traces.append(log)
            stops.append(idle)
        stats["identical_including_stop"] = identical(*traces) and identical(*stops)
        if name in dict(OTHER) and not stats["identical_including_stop"]:
            raise RuntimeError(f"Expected direct path: {name}")
        if name in dict(NOMINAL + SCALED):
            axis = int(np.argmax(cmd))
            after = stats["filtered"]
            stats["positive_response"] = bool(
                after["steady_body_twist"][axis] > 0 and after["integrated_body_twist"][axis] > 0
            )
            if not stats["positive_response"]:
                raise RuntimeError(f"Wrong direction: {name}")
        stats["rms_increased_indices"] = [
            int(v)
            for v in np.flatnonzero(
                np.asarray(stats["filtered"]["torque_rms_Nm"])
                > np.asarray(stats["stock"]["torque_rms_Nm"]) + 1.0e-6
            )
        ]
        print(
            f"{name:17s}",
            *(np.round(stats[k]["steady_body_twist"], 5).tolist() for k in ("stock", "filtered")),
            "identical" if stats["identical_including_stop"] else "",
            flush=True,
        )
        rows[name] = dict(command=cmd, **stats)
    env = dict(
        python=sys.version.split()[0],
        mujoco=mj.__version__,
        onnxruntime=ort.__version__,
        numpy=np.__version__,
    )
    return precision(
        dict(
            scene="S10_track" if full else "flat",
            versions=env,
            geometry_count=m.ngeom,
            stand_s=4.10,
            zero_s=4.0,
            motion_s=15.4,
            skip_s=1.4,
            stop_s=2.8,
            stop_skip_s=1.4,
            joint_order="FL FR HL HR, each hipx hipy knee wheel, zero-based",
            profiles=list(pair),
            cases=rows,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--profiles", nargs=2, default=("load1", "dusk2"))
    args = ap.parse_args()
    report = run(tuple(args.profiles), args.track, args.quick)
    name = "track" if args.track else "flat"
    if args.quick:
        name += "_quick"
    Path(name + ".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
