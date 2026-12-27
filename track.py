"""Headless load of the official S10 SDK course, complete pinned model."""

from pathlib import Path

import mujoco as mj

from conventions import DT

ROOT = Path("upstream/course/mjcf")


def track():
    m = mj.MjModel.from_xml_path(str(ROOT / "S10_track.xml"))
    m.opt.timestep = DT
    assert (m.nq, m.nv, m.nu) == (30, 28, 16)
    assert [m.actuator(i).name for i in range(16)] == [m.joint(i + 1).name for i in range(16)]
    assert m.body(1).name == "base_link"
    return m
