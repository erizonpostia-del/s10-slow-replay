"""Observation and action layout for offline S10 replays. SI units."""

import numpy as np

DT, CONTROL = 0.001, 20
H = DT * CONTROL
P = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15])
Q = np.argsort(P)
NOM = np.array(
    [0.05, -0.35, 0.65, 0, -0.05, -0.35, 0.65, 0, 0.05, 0.35, -0.65, 0, -0.05, 0.35, -0.65, 0],
    np.float32,
)
SCALE = np.tile(np.array([0.125, 0.25, 0.25, 5.0], np.float32), 4)
KP = np.tile([80.0, 80.0, 80.0, 0.0], 4)
KD = np.tile([2.0, 2.0, 2.0, 0.8], 4)
SDK_CMD = np.array([1.5, 0.5, 0.6])
POSE = np.array([0, -1, 2, 0, 0, -1, 2, 0, 0, 1, -2, 0, 0, 1, -2, 0], float)
LIE = np.array(
    [-0.438, -1.16, 2.76, 0, 0.438, -1.16, 2.76, 0, -0.438, 1.16, -2.76, 0, 0.438, 1.16, -2.76, 0]
)
for _a in (P, Q, NOM, SCALE, KP, KD, SDK_CMD, POSE, LIE):
    _a.setflags(write=False)


def smooth(s):
    s = max(0.0, min(1.0, s))
    return s * s * (3 - 2 * s)
