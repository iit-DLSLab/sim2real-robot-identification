"""Write the identified values into robot_model/g1.

    python sysid_mujoco/g1/export_model.py --mujoco FIT.json ... --isaaclab left_leg=MEAN.pt right_leg=MEAN.pt ...

--mujoco (results of fit.py, one per limb) writes g1.xml from g1_original.xml. --isaaclab (results of
sysid_isaaclab/my_fit.py) writes isaaclab_identified_parameters.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sysid_mujoco.g1 import model as g1  # noqa: E402

FOLDER = g1.MODEL_XML.parent
KEYS = ("armature", "damping", "frictionloss")
WAIST_ARMATURE = {"waist_yaw": 0.0102, "waist_roll": 0.0072, "waist_pitch": 0.0072}  # published, not identified
# The right ankle of our robot sticks: its fit is not a property of the G1, use the left one
REPLACED = {f"right_ankle_{axis}_joint": f"left_ankle_{axis}_joint" for axis in ("pitch", "roll")}


def published_armature(joint: str) -> float:
    kind = g1.joint_type(joint)
    return WAIST_ARMATURE.get(kind) or g1.ARMATURE_GUESS[kind]


def write_xml(fits: list[Path]) -> None:
    values, std = {}, {}
    for fit in fits:
        report = json.loads(fit.read_text())
        values.update(report["parameters"])
        std.update(report["std"])
    joints = {}
    for name in g1.JOINT_NAMES:
        source = REPLACED.get(name, name)
        if name.startswith("waist"):
            joints[name] = (published_armature(name), 0.0, 0.0)
            continue
        armature, damping, friction = (values[f"{source}_{key}"] for key in KEYS)
        if armature < 1.1e-3 or armature < 3 * std[f"{source}_armature"]:  # on the bound or lost in the noise
            print(f"{name}: armature not identified ({armature:.4f}), published value used")
            armature = published_armature(name)
        joints[name] = (armature, damping, friction)
    text = g1.MODEL_XML.read_text()
    text = text[:text.index("  <!-- setup scene -->")].rstrip() + "\n</mujoco>\n"
    text = text.replace('<mujoco model="g1_29dof_rev_1_0">', '<mujoco model="g1">')
    for name, (armature, damping, friction) in joints.items():
        text, count = re.subn(rf'(<joint name="{name}" [^/]*)/>',
                              rf'\1 armature="{armature:.4f}" damping="{damping:.4f}" frictionloss="{friction:.4f}"/>', text)
        if count != 1:
            raise RuntimeError(f"{name} found {count} times")
    (FOLDER / "g1.xml").write_text(text)
    print(f"Saved {FOLDER / 'g1.xml'}")


def write_isaaclab(results: dict[str, Path]) -> None:
    import torch

    columns = {}
    for limb, path in results.items():
        names = g1.LIMBS[limb]
        params = torch.load(path, map_location="cpu").float()[:3 * len(names)].view(3, -1)
        columns.update({name: params[:, i].tolist() for i, name in enumerate(names)})
    names = [name for name in g1.JOINT_NAMES if name in columns]
    rows = {key: [columns[REPLACED.get(name, name)][i] for name in names]
            for i, key in enumerate(("armature", "viscous_friction", "dynamic_friction"))}
    kp, kd = g1.gains("falcon")
    index = [g1.JOINT_NAMES.index(name) for name in names]
    lines = ["# Order: " + ", ".join(name.removesuffix("_joint") for name in names),
             "# The waist was not identified. The right ankle of our robot sticks: the values are those of the left one.", ""]
    lines += [f"{key} = {value}" for key, value in rows.items()]
    lines += [f"bias = {[0.0] * len(names)}", "delay = 0.0033  # [s], measured, not fitted", "",
              "# Gains of the recordings, as commanded. The torque of the real joints is 1.3 times lower than the commanded",
              "# one: in simulation divide the gains of the robot by torque_scale.",
              f"Kp = {kp[index].tolist()}", f"Kd = {kd[index].tolist()}", "torque_scale = 1.3", "",
              "# An example on how to use them can be found here: https://github.com/iit-DLSLab/basic-locomotion-isaaclab/blob/"
              "main/source/basic_locomotion_isaaclab/basic_locomotion_isaaclab/assets/go2_asset.py"]
    (FOLDER / "isaaclab_identified_parameters.py").write_text("\n".join(lines) + "\n")
    print(f"Saved {FOLDER / 'isaaclab_identified_parameters.py'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mujoco", nargs="+", type=Path, default=[])
    parser.add_argument("--isaaclab", nargs="+", default=[], metavar="LIMB=PATH")
    args = parser.parse_args()
    if args.mujoco:
        write_xml(args.mujoco)
    if args.isaaclab:
        write_isaaclab({limb: Path(path) for limb, path in (item.split("=", 1) for item in args.isaaclab)})
