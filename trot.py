"""A smooth four-leg oscillator for the offline S10 micro-motion experiment."""

import math

import numpy as np

from conventions import NOM, SCALE, H, P, smooth

F = np.array([1.0, 1.0, -1.0, -1.0])
S = np.array([1.0, -1.0, 1.0, -1.0])
D = F * S
# mean, characteristic scale, lower and upper bounds
DOMAIN = np.array(
    [
        [0.178, 0.027, 0.095, 0.275],
        [0.77, 0.10, 0.5, 1.10],
        [0.165, 0.04, 0.075, 0.27],
        [0.012, 0.025, -0.09, 0.09],
        [-0.025, 0.025, -0.085, 0.085],
        [-0.022, 0.022, -0.085, 0.085],
        [0.0, 0.019, -0.075, 0.075],
        [0.0, 0.025, -0.075, 0.075],
        [0.0, 0.027, -0.13, 0.13],
        [0.0, 0.022, -0.08, 0.08],
        [0.0, 0.026, -0.09, 0.09],
        [0.0, 0.011, -0.06, 0.06],
        [0.0, 0.013, -0.06, 0.06],
        [0.0, 0.035, -0.14, 0.14],
        [0.0, 0.034, -0.16, 0.16],
        [1.0, 0.52, -1.0, 2.4],
        [0.0, 0.18, -0.7, 0.7],
        [0.0, 0.12, -0.55, 0.55],
        [0.0, 0.7, -3.0, 3.0],
        [0.0, 0.64, -3.0, 3.0],
        [0.0, 0.14, -0.8, 0.8],
        [0.0, 0.17, -0.65, 0.65],
        [0.0, 0.08, -0.31, 0.31],
        [0.0, 0.013, -0.05, 0.05],
        [0.0, 0.006, -0.019, 0.019],
        [0.05, 0.4, -2.0, 2.0],
        [1.6, 0.9, -0.5, 5.0],
        [0.10, 0.058, -0.04, 0.32],
        [0.9, 0.6, -0.5, 5.0],
        [0.05, 0.034, -0.03, 0.22],
        [0.6, 0.45, -1.0, 3.0],
        [0.07, 0.047, -0.08, 0.30],
        [0, 0.016, -0.06, 0.06],
        [0, 0.016, -0.06, 0.06],
        [0.0, 0.36, -1.2, 1.2],
        [0.0, 0.36, -1.2, 1.2],
        [0.0, 0.028, -0.12, 0.12],
        [0.0, 0.024, -0.11, 0.11],
    ]
)


def params(z):
    c, s, lo, hi = DOMAIN.T
    return np.clip(c + s * np.asarray(z), lo, hi)


def wave(p, a, r, gyro, grav):
    (
        b,
        k,
        lift,
        bias,
        skew,
        ys,
        yc,
        ws,
        wc,
        dx,
        dy,
        pitchs,
        pitchc,
        ks,
        kc,
        cancel,
        base,
        vx,
        turn,
        grip,
        pace,
        brake,
        roll,
        lean,
        delta,
        turn_gain,
        kr,
        dr,
        kp,
        dp,
        kh,
        dh,
        lk1,
        lk2,
        rot1,
        rot2,
        slide1,
        slide2,
    ) = p
    si, co = math.sin(a), math.cos(a)
    u = gyro[2]
    h = (
        b * S
        + bias
        + (D * (ys * si + yc * co) + S * (ws * si + wc * co))
        + roll * grav[1]
        + lean * F
        + slide1 * si
        + slide2 * co
    )
    knee = k + skew * S + delta * F + D * lift * co + S * (ks * si + kc * co)
    knee += (
        S * (-kr * grav[1] + dr * gyro[0])
        + F * (-kp * grav[0] - dp * gyro[1])
        + F * (lk1 * si + lk2 * co)
    )
    hip = -0.5 * F * knee + S * (dx * si + dy * co) + D * (pitchs * si + pitchc * co)
    h += kh * grav[1] - dh * gyro[0]
    spin = -0.5 * F * (-D * lift * si * r + S * (ks * co - kc * si) * r)
    wheel = base + vx * co + S * (turn - grip * u) + spin * cancel + S * (pace * si + brake * co)
    wheel += D * (rot1 * si + rot2 * co)
    out = np.empty(16, np.float32)
    out[::4] = h
    out[1::4] = hip
    out[2::4] = F * knee
    out[3::4] = wheel
    out[3::4] += S * turn_gain * si
    return ((out - NOM) / SCALE)[P]


class TestWave:
    def __init__(self, start, p, period, phase=0.0, ramp=0.48):
        self.start = start
        self.p = p
        self.i = 0
        self.rate = math.tau / period
        self.phase = phase
        self.ramp = ramp

    def __call__(self, o):
        b = smooth(self.i * H / self.ramp)
        a = self.i * self.rate + self.phase
        self.i += 1
        return (1 - b) * self.start + b * wave(self.p, a, self.rate / H, 4 * o[:3], o[3:6])
