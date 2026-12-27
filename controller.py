"""Experimental stateful wrapper for replay only.

The input is the same 57 floats as the public S10 policy. The wrapper has
no access to the free base pose, time, contacts or terrain in the simulator.
Create one instance per episode and reset at every entry into RL mode.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from conventions import NOM, SCALE, H, P, smooth
from trot import F, S, wave

RADIUS = 0.081


def roll(v):
    # Symmetric fore/hind leg pitch. Keep a finite flexion at rest.
    b, k, z, w = 0.055, 0.56, 0.008, -0.005
    targets = np.empty(16, np.float32)
    targets[0::4] = b * S + z
    targets[1::4] = -0.5 * F * (k + S * w)
    targets[2::4] = F * (k + S * w)
    targets[3::4] = -v / RADIUS
    return ((targets - NOM) / SCALE)[P]


@lru_cache(maxsize=4)
def profile(name, axis, use_entry=True):
    data = json.loads(Path(name + ".profile.json").read_text())
    n = data["period"]
    a = np.asarray(data["position"])
    gains = np.asarray(data["gain"])
    if (
        (a.shape, gains.shape) != ((38,), (38, 3))
        or not isinstance(n, int)
        or n != 14
        or data.get("axis") != axis
        or not np.isfinite(a).all()
        or not np.isfinite(gains).all()
    ):
        raise ValueError("Invalid gait profile")
    a.setflags(write=False)
    gains.setflags(write=False)
    bias = np.zeros(6)
    if use_entry:
        trim = json.loads(Path(name + "-bias.json").read_text())
        if trim.get("axis") != axis:
            raise ValueError("Mismatched entry trim")
        bias = np.asarray(trim["coeff"])
    if bias.shape != (6,) or not np.isfinite(bias).all() or (np.abs(bias) > 0.046).any():
        raise ValueError("Invalid entry gains")
    bias.setflags(write=False)
    return n, a, gains, bias


def profiles(lateral="load1", turn="dusk2", use_entry=True):
    return [None, profile(lateral, 1, use_entry), profile(turn, 2, use_entry)]


def hold_target(par):
    # Pose at the center of one gait, with a stationary wheel setpoint.
    b, k, _, bias, skew = par[:5]
    lean = par[23]
    delta = par[24]
    targets = np.empty(16, np.float32)
    targets[0::4] = b * S + bias + lean * F
    targets[2::4] = F * (k + S * skew + F * delta)
    targets[1::4] = -0.5 * targets[2::4]
    targets[3::4] = 0.0
    return ((targets - NOM) / SCALE)[P]


@lru_cache(maxsize=1)
def estimator():
    params = json.loads(Path("observer.json").read_text())
    bias = np.asarray(params["bias"])
    weights = np.asarray(params["weights"])
    if (
        bias.shape != (2,)
        or weights.shape != (14, 34, 2)
        or not np.isfinite(weights).all()
        or not np.isfinite(bias).all()
    ):
        raise ValueError("Bad stride estimate")
    weights.setflags(write=False)
    bias.setflags(write=False)
    return bias, weights


@lru_cache(maxsize=1)
def turn_adjustment():
    """Four harmonic correction in policy action order. Replayed after the nominal wave."""
    data = json.loads(Path("turn_adjust.json").read_text(encoding="utf8"))
    table = np.asarray(data["shape"], dtype=np.float32)
    if data.get("period") != 14 or table.shape != (14, 16) or not np.isfinite(table).all():
        raise ValueError("Invalid turn correction")
    table.setflags(write=False)
    return table


STOCK, FORWARD, SIDE, TURN, HOLD = -1, 0, 1, 2, 3
SETTLE, RETURN = 9, 15


class Pilot:
    """One state machine per replay. Every call is one 20 ms policy tick."""

    def __init__(self, orig, params, start=0, feedback=0.52, use_observer=True):
        self.entry = None
        self.probe = None  # set only while collecting simulation samples
        self.observer = estimator() if use_observer else None
        self.stride_gain = 0.47
        self.leak = 0.96
        self.offsets = (0, 4, 0)
        self.duration = (24, 12, 27)
        self.stock = orig
        self.parameters = params
        self.feedback = feedback
        self.ticks = start
        self.add_turn = turn_adjustment()
        self.axis = STOCK
        self.candidate = STOCK
        self.pending = 0
        self.before = None
        self.depart = None
        self.par = None
        self.rest = None
        self._clear_cycle()

    def _clear_cycle(self):
        self.count = self.phase = 0
        self.imu = self.want = 0.0
        self.adjust = self.correction = 0.0
        self.request = 0.0
        self.estimate = np.zeros(2)
        self.trim = np.zeros(2)
        self.smoothed_trim = np.zeros(2)
        self.accumulated_side = 0.0

    def mode(self, obs):
        # Full warm-up, near upright, single axis. Apply hysteresis only
        # to the engaged axis. No reverse sidestep or reverse turn here.
        if self.ticks < 160 or -obs[5] < 0.99 or np.linalg.norm(obs[:3]) > 0.53:
            return STOCK
        mag = np.abs(obs[6:9]).astype(float)
        axis = int(np.argmax(mag))
        if mag[axis] < 0.001 and self.axis != STOCK:
            return HOLD
        if mag.sum() - mag[axis] > 0.0005:
            return STOCK
        v = mag[axis] if axis == FORWARD else float(obs[6 + axis])
        lo, hi = (0.010, 0.097) if self.axis == axis else (0.016, 0.083)
        return axis if lo <= v <= hi else STOCK

    def _change(self, mode, obs):
        # Continue an established gait during crossfade. If a new command
        # interrupted a fade, anchor at the actual last output instead of
        # jumping to a full-amplitude outgoing waveform.
        moving = self.axis in (SIDE, TURN)
        self.depart = None
        if moving and self.count >= self.duration[self.axis]:
            self.depart = (
                self.par,
                self.phase + self.offsets[self.axis],
                self.parameters[self.axis][0],
                self.axis,
            )
        # Only apply the startup trim from the settled base policy.
        # Additional switches and returns have different initial conditions.
        self.entry = (
            self.parameters[mode][3]
            if mode in (SIDE, TURN) and self.axis == STOCK and self.before is None
            else None
        )
        if mode == HOLD:
            self.rest = hold_target(self.par) if moving and self.count >= 10 else roll(0.0)
        else:
            self.rest = None
        self.before = obs[41:57].copy()
        self.axis = mode
        self._clear_cycle()

    def _estimate(self, obs, n):
        bias, weights = self.observer
        # Feed back only completed lateral cycles. Keep tuning bounded even
        # outside the identification set. This estimate assumes a flat plane.
        if self.phase == 0:
            if self.count >= n * 5:
                err = -self.estimate
                err[1] += self.accumulated_side / n
                self.trim = self.leak * self.trim + self.stride_gain * err
                self.trim[0] = max(-0.012, min(0.012, self.trim[0]))
                self.trim[1] = max(-0.023, min(0.028, self.trim[1]))
            self.estimate = bias.copy()
            self.accumulated_side = 0.0
        samples = np.concatenate((obs[:6], obs[9:21], obs[25:41]))
        self.estimate += samples @ weights[self.phase]
        self.accumulated_side += self.request
        self.smoothed_trim += 0.17 * (self.trim - self.smoothed_trim)

    def _swing(self, obs):
        n, nominal, gain, _ = self.parameters[self.axis]
        # Mean yaw about the gravity axis over full gait periods. Wait
        # through entry, avoiding feedback on an incomplete startup cycle.
        if self.count and self.phase == 0:
            if self.count >= n * 3:
                err = (self.want - self.imu) / n
                limit = 0.06
                self.adjust = max(-limit, min(limit, 0.985 * self.adjust + self.feedback * err))
            self.imu = self.want = 0.0
        self.imu += 4.0 * float(np.dot(obs[:3], -obs[3:6]))
        self.want += self.request if self.axis == TURN else 0.0
        self.correction += 0.21 * (self.adjust - self.correction)
        delta = max(-0.032, min(0.036, self.request - 0.05))
        self.par = nominal + gain[:, self.axis] * delta + gain[:, TURN] * self.correction
        if self.axis == SIDE and self.observer is not None:
            self._estimate(obs, n)
            offsets = np.array(
                [
                    self.smoothed_trim[0],
                    max(-0.033, min(0.036, delta + self.smoothed_trim[1])) - delta,
                ]
            )
            self.par += gain[:, :2] @ offsets
        if self.axis == SIDE and self.probe is not None:
            self.par += gain[:, :2] @ self.probe
        if self.entry is not None and self.count < 70:
            t = self.count
            fast = 1.0 - smooth((t - 12.0) / 23.0)
            slow = smooth((t - 10.0) / 21.0) * (1.0 - smooth((t - 42.0) / 28.0))
            early, late = self.entry[:3], self.entry[3:6]
            self.par += gain @ (early * fast + late * slow)
        angle = math.tau / n
        result = wave(
            self.par,
            ((self.phase + self.offsets[self.axis]) % n) * angle,
            angle / H,
            4.0 * obs[:3],
            obs[3:6],
        )
        if self.axis == TURN:
            result += self.add_turn[(self.phase + self.offsets[self.axis]) % n]
        self.phase = (self.phase + 1) % n
        return result

    def __call__(self, obs):
        if obs.shape != (57,) or not np.isfinite(obs).all():
            raise ValueError("Expected one finite 57-element observation")
        mode = self.mode(obs)
        self.ticks += 1
        if mode != self.candidate:
            self.candidate = mode
            self.pending = 0
        self.pending += 1
        if mode != self.axis and (mode in (STOCK, HOLD) or self.pending >= 2):
            self._change(mode, obs)
        if self.axis == mode and mode in (FORWARD, SIDE, TURN):
            self.request = float(obs[6 + mode])
        if self.axis == STOCK:
            target, duration = self.stock(obs), RETURN
            if self.before is None:
                return target
        elif self.axis == HOLD:
            target, duration = self.rest, SETTLE
        elif self.axis == FORWARD:
            target, duration = roll(self.request), self.duration[self.axis]
        else:
            target, duration = self._swing(obs), self.duration[self.axis]
        if self.count >= duration:
            self.before = self.depart = None
            self.count += 1
            return target
        previous = self.before
        if self.depart is not None:
            par, phase, n, last_axis = self.depart
            angle = math.tau / n
            previous = wave(
                par, ((phase + self.count) % n) * angle, angle / H, 4.0 * obs[:3], obs[3:6]
            )
            if last_axis == TURN:
                previous += self.add_turn[(phase + self.count) % n]
        mix = smooth(self.count / duration)
        self.count += 1
        return (1.0 - mix) * previous + mix * target
