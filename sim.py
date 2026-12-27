"""Headless replay of the S10 SDK's 57 observations and PD targets.

Simulation only. No DDS, ROS, device, or network I/O. No thermal model.
Run from this directory with Python 3.12 and the pinned dependencies.
"""

import copy
import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from conventions import CONTROL, DT, KD, KP, LIE, NOM, POSE, SCALE, H, P, Q, smooth

BASE = Path("upstream")
POLICY = BASE / "original.onnx"


def xml_text(extra=""):
    raw = (BASE / "S10.xml").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if (
        hashlib.sha256(raw).hexdigest()
        != "78579a9a4538969fb4fdfeb7ef8e81025a770172abd256f36f87f92dbd504d70"
    ):
        raise ValueError("Check the pinned S10.xml")
    xml = ET.fromstring(raw)
    assert all(b.find("inertial") is not None for b in xml.findall(".//body"))
    vis = xml.find(".//default[@class='visual']/geom")
    assert vis.get("contype") == vis.get("conaffinity") == "0"
    for node in xml.iter():
        for c in list(node):
            if c.tag == "mesh" or (c.tag == "geom" and "mesh" in c.attrib):
                if c.tag == "geom":
                    assert c.attrib["class"] == "visual"
                node.remove(c)
    if extra:
        for item in ET.fromstring("<r>" + extra + "</r>"):
            assert item.tag == "geom" and item.get("type") == "box"
            xml.find("worldbody").append(item)
    return ET.tostring(xml, encoding="unicode")


def model(extra=""):
    m = mj.MjModel.from_xml_string(xml_text(extra))
    m.opt.timestep = DT
    assert (m.nq, m.nv, m.nu) == (23, 22, 16)
    assert [m.actuator(i).name for i in range(16)] == [m.joint(i + 1).name for i in range(16)]
    return m


def session(path=POLICY):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    raw = Path(path).read_bytes()
    if (
        Path(path) == POLICY
        and hashlib.sha256(raw).hexdigest()
        != "92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d"
    ):
        raise ValueError("Policy mismatch")
    return ort.InferenceSession(raw, cfg, providers=["CPUExecutionProvider"])


def make_infer(sess):
    def step(obs):
        return sess.run(["actions"], {"obs": obs.reshape(1, 57)})[0][0]

    return step


def yaw(d):
    w, x, y, z = d.qpos[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def stand(m, d):
    d.qpos[:3] = [0, -2.5, 0.2]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:23] = LIE
    mj.mj_forward(m, d)
    kp = np.tile([120.0, 120.0, 120.0, 0.0], 4)
    kd = np.tile([2.0, 2.0, 2.0, 0.0], 4)

    def position(t):
        pre = math.acos(0.08 / 0.36) * POSE
        if t <= 2:
            return LIE + (pre - LIE) * smooth(t / 2)
        return math.acos((0.08 + 0.20 * smooth((t - 2) / 2)) / 0.36) * POSE

    for i in range(0, 4100, 5):
        if i >= 2000:
            kd[3::4] = 1.0
        pos = position(i * 0.001)
        vel = (position(i * 0.001 + 0.005) - pos) / 0.005
        for _ in range(5):
            d.ctrl[:] = kp * (pos - d.qpos[7:23]) + kd * (vel - d.qvel[6:22])
            mj.mj_step(m, d)


class Trial:
    def __init__(self, m, infer):
        self.m, self.d, self.infer = m, mj.MjData(m), infer
        self.raw = np.zeros(16, np.float32)
        self.obs = np.zeros(57, np.float32)
        self.ticks = 0
        self.latency_ms = 0
        self.last_goal = None
        self.noise = None
        self.k_scale = 1.0
        self.d_scale = 1.0
        self.wg = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER
                and m.body(m.geom_bodyid[i]).name.endswith("_wheel")
            ]
        )
        assert self.wg.size == 4
        stand(m, self.d)

    def tick(self, cmd, keep_torque=False):
        m, d, o = self.m, self.d, self.obs
        o[:3] = 0.25 * d.sensordata[7:10]
        o[3:6] = -d.xmat[1, 6:9]
        o[6:9] = cmd
        o[9:25] = d.qpos[7:23][P].astype(np.float32) - NOM[P]
        o[21:25] = 0.0
        o[25:41] = 0.05 * d.qvel[6:22][P]
        o[41:57] = self.raw
        if self.noise is not None:
            o[:6] += self.noise()
        a = self.infer(o)
        self.raw[:] = a
        ratio = min(self.ticks / 150.0, 1.0)
        self.ticks += 1
        tgt = NOM + (a[Q] * np.float32(ratio)) * SCALE
        kp = KP * (0.2 + 0.8 * ratio)
        kd = KD * 1.5 if ratio < 1 else KD
        kp = kp * self.k_scale
        kd = kd * self.d_scale
        vel = np.zeros(16)
        vel[3::4] = tgt[3::4]
        if keep_torque:
            out = np.empty((CONTROL, 16))
        q = d.qpos[7:23]
        dq = d.qvel[6:22]
        early = self.last_goal
        self.last_goal = (tgt, vel, kp, kd)
        lag = self.latency_ms if early else 0
        if not (0 <= lag <= CONTROL):
            raise ValueError("latency must fit within one tick")
        for i in range(CONTROL):
            if i < lag:
                g, v, p, f = early
                d.ctrl[:] = p * (g - q) + f * (v - dq)
            else:
                d.ctrl[:] = kp * (tgt - q) + kd * (vel - dq)
            mj.mj_step(m, d)
            if keep_torque:
                out[i] = d.actuator_force
        if keep_torque:
            return out

    def settle(self, seconds=4.0):
        for _ in range(round(seconds / H)):
            self.tick((0.0, 0.0, 0.0))
        return self

    def run(self, cmd, seconds=6.0, skip=1.0):
        n = round(seconds / H)
        x = np.empty((n + 1, 4))
        torque = np.empty((n, CONTROL, 16))
        attitude = np.empty((n, 3))
        actions = np.empty((n, 16))
        clearance = np.empty((n, 4))

        def pose():
            return [*self.d.qpos[:3], yaw(self.d)]

        x[0] = pose()
        for i in range(n):
            torque[i] = self.tick(cmd if not callable(cmd) else cmd(i * H), True)
            x[i + 1] = pose()
            attitude[i] = self.d.xmat[1, 6:9]
            actions[i] = self.raw
            nz = np.abs(self.d.geom_xmat[self.wg, 8])
            sizes = self.m.geom_size[self.wg]
            clearance[i] = (
                self.d.geom_xpos[self.wg, 2]
                - sizes[:, 0] * np.sqrt(np.maximum(1.0 - nz * nz, 0.0))
                - sizes[:, 1] * nz
            )
        x[:, 3] = np.unwrap(x[:, 3])
        a = (x[1:, 3] + x[:-1, 3]) * 0.5
        dx, dy, dz, da = (np.diff(x, axis=0) / H).T
        vel = np.column_stack(
            [dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a), da]
        )
        return dict(
            x=x,
            clearance=clearance,
            vel=vel,
            torque=torque,
            up=attitude,
            actions=actions,
            skip=round(skip / H),
        )


def metrics(log):
    k = log["skip"]
    vel = log["vel"][k:]
    trq = log["torque"][k:]
    t2 = np.mean(trq**2, axis=(0, 1))
    tilt = np.arccos(np.clip(log["up"][k:, 2], -1, 1)) * 180 / np.pi
    return np.r_[
        vel.mean(axis=0),
        np.std(vel, axis=0),
        np.sum(t2),
        np.sqrt(t2.max()),
        tilt.max(),
        np.min(log["x"][k:, 2]),
    ]


def copy_trial(t, policy=None):
    a = copy.copy(t)
    a.d = copy.copy(t.d)
    a.obs, a.raw = t.obs.copy(), t.raw.copy()
    if policy is not None:
        a.infer = policy
    return a


def perturb(t, lag, noise, scale):
    if noise:
        rng = np.random.default_rng(9106)

        def noise_imu():
            # radians/sec gyro noise and additive projected gravity
            return rng.normal(size=6) * np.array([0.0025] * 3 + [0.0020] * 3) * noise

        t.noise = noise_imu
    t.latency_ms = lag
    t.k_scale = scale
    t.d_scale = math.sqrt(scale)
    return t
