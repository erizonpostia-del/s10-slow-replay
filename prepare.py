"""Copy the pinned simulation inputs out of an existing local SDK checkout.

Reads data only. No git operations, imported SDK code or remote access.
The replay uses relative paths so a Unicode parent directory works on Windows.
"""

import argparse
import hashlib
import tempfile
from pathlib import Path

REVISION = "603206852b92bdc9c7214ce55c9b5b28efe434b5"
POLICY = "92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d"
MODEL = "f6ef8e259b7eda9e9e780ec77e97b776332814e4039ce490888125603e2d263b"
COURSE = "6e30768db0d4866d1162f2cfe3e44a5d8c980971aeaa95f387fad17d1d7c0b5e"


def get_file(root, relative, expected=None):
    path = root / relative
    if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {relative}")
    if path.stat().st_size > 16_000_000:
        raise ValueError(f"Oversized asset: {relative}")
    data = path.read_bytes()
    if path.suffix == ".xml":
        data = data.replace(b"\r\n", b"\n")
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Check {relative} against {REVISION}")
    return data


def copy_course(folder, dest):
    files = ["mjcf/S10.xml", "mjcf/S10_track.xml", "mjcf/scene.xml", "mjcf/track_overlay.xml"]
    files += [
        "meshes/" + p.name for p in (folder / "meshes").iterdir() if p.suffix.lower() == ".stl"
    ]
    if len(files) != 2206:
        raise ValueError("Expected 4 XML files and 2202 STL assets. Check the SDK revision.")
    digest = hashlib.sha256()
    for name in sorted(files):
        data = get_file(folder, name)
        digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if digest.hexdigest() != COURSE:
        raise ValueError("Course manifest mismatch. Check SDK revision and Git LFS setup.")


def prepare(checkout, flat_only=False):
    root = Path(checkout).resolve()
    src = root / "src/S10_sdk_deploy"
    course = src / "S10_description/s10_mjcf"
    if not course.resolve().is_relative_to(root):
        raise ValueError("SDK path escapes its checkout")
    out = Path("upstream")
    if out.exists() or out.is_symlink():
        raise FileExistsError("upstream already exists. Use a fresh copy of the replay repository.")
    policy = get_file(root, "src/S10_sdk_deploy/policy/policy.onnx", POLICY)
    xml = get_file(root, "src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml", MODEL)
    with tempfile.TemporaryDirectory(prefix="inputs-", dir=".") as folder:
        stage = Path(folder) / "verified"
        stage.mkdir()
        (stage / "original.onnx").write_bytes(policy)
        (stage / "S10.xml").write_bytes(xml)
        if not flat_only:
            copy_course(course, stage / "course")
        stage.rename(out)
    print(f"Checked policy and model from {REVISION}. Full course: {not flat_only}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sdk_deploy", type=Path)
    cli.add_argument(
        "--flat-only", action="store_true", help="Skip the course, for flat and curb screens only"
    )
    args = cli.parse_args()
    prepare(args.sdk_deploy, args.flat_only)
