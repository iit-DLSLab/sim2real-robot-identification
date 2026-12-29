"""Unitree G1 definitions for the lying-down identification, and the one-limb model used by the fit.

The robot lies on its back and moves one limb at a time. The body the limb hangs from (pelvis for the legs, torso
for the arms) is not fixed: it rocks on the floor. The fit therefore simulates only the limb, on a base that
follows the motion measured by the IMU of that body.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_XML = REPO_ROOT / "robot_model/g1/g1_original.xml"
MODEL_MODE = 5  # mode_machine of this model
SIM_DATASET_DIR = REPO_ROOT / "datasets/g1_sim"
DEFAULT_SPEED = {"leg": 0.35, "arm": 0.5}  # excitation speed scale; faster legs rock the pelvis up to 20 deg
RECORD_HZ = 500  # 200 Hz, as for the quadrupeds, is too coarse for the light arm joints
FIT_SUBSTEPS = 4  # the light joints with a damping gain need a 0.5 ms step: 2 ms biases their armature
FIT_DT = 1.0 / RECORD_HZ / FIT_SUBSTEPS
GRAVITY = np.array([0.0, 0.0, -9.81])
LYING_QUAT = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0])  # on the back: robot x axis up


@dataclass(frozen=True)
class Joint:
    rest: float  # posture held while another limb moves
    center: float  # center and half range of the excitation (left side)
    half: float
    mirrored: bool  # the right side has the opposite sign


# Deployment gains (kp, kd). The identified damping and friction are only trustworthy near the gains of the recording.
GAINS = {
    # LeCAR-Lab/FALCON, sim2real/config/g1/g1_29dof_falcon.yaml
    "falcon": {
        "hip_pitch": (100, 2.5), "hip_roll": (100, 2.5), "hip_yaw": (100, 2.5), "knee": (200, 5),
        "ankle_pitch": (20, 0.2), "ankle_roll": (20, 0.1),
        "waist_yaw": (300, 5), "waist_roll": (300, 5), "waist_pitch": (300, 5),
        "shoulder_pitch": (90, 2), "shoulder_roll": (60, 1), "shoulder_yaw": (20, 0.4), "elbow": (60, 1),
        "wrist_roll": (4, 0.2), "wrist_pitch": (4, 0.2), "wrist_yaw": (4, 0.2),
    },
    # HybridRobotics/whole_body_tracking, robots/g1.py: 10 Hz and damping ratio 2 on the armature of each motor
    "beyondmimic": {
        "hip_pitch": (40.179, 2.558), "hip_roll": (99.098, 6.309), "hip_yaw": (40.179, 2.558), "knee": (99.098, 6.309),
        "ankle_pitch": (28.501, 1.814), "ankle_roll": (28.501, 1.814),
        "waist_yaw": (40.179, 2.558), "waist_roll": (28.501, 1.814), "waist_pitch": (28.501, 1.814),
        "shoulder_pitch": (14.251, 0.907), "shoulder_roll": (14.251, 0.907), "shoulder_yaw": (14.251, 0.907),
        "elbow": (14.251, 0.907), "wrist_roll": (14.251, 0.907),
        "wrist_pitch": (16.778, 1.068), "wrist_yaw": (16.778, 1.068),
    },
}
DEFAULT_GAINS = "falcon"
# Published armatures of the motors (HybridRobotics/whole_body_tracking, robots/g1.py), the initial guess of the fit
ARMATURE_GUESS = {
    "hip_pitch": 0.0102, "hip_roll": 0.0251, "hip_yaw": 0.0102, "knee": 0.0251, "ankle_pitch": 0.0072, "ankle_roll": 0.0072,
    "shoulder_pitch": 0.0036, "shoulder_roll": 0.0036, "shoulder_yaw": 0.0036, "elbow": 0.0036, "wrist_roll": 0.0036,
    "wrist_pitch": 0.00425, "wrist_yaw": 0.00425,
}
# Poses: lying on the back, the robot rests on a narrow pelvis. A leg raised outwards tips it over (15 deg in
# simulation), hence the raised leg near the midline, small hip roll and yaw, spread resting limbs and a waist held
# stiff. The leg also sags under its weight: the foot needs room above the floor.
LEG = {
    "hip_pitch": Joint(0.0, -1.35, 0.30, False),
    "hip_roll": Joint(0.4, 0.0, 0.12, True),
    "hip_yaw": Joint(0.0, 0.0, 0.20, True),
    "knee": Joint(0.05, 0.80, 0.40, False),
    "ankle_pitch": Joint(0.0, -0.15, 0.30, False),
    "ankle_roll": Joint(0.0, 0.0, 0.18, True),
}
ARM = {
    "shoulder_pitch": Joint(0.0, -1.40, 0.40, False),
    "shoulder_roll": Joint(0.9, 0.40, 0.25, True),
    "shoulder_yaw": Joint(0.0, 0.0, 0.40, True),
    "elbow": Joint(0.3, 0.60, 0.50, False),
    "wrist_roll": Joint(0.0, 0.0, 0.60, True),
    "wrist_pitch": Joint(0.0, 0.0, 0.50, False),
    "wrist_yaw": Joint(0.0, 0.0, 0.50, True),
}
WAIST = {
    "waist_yaw": Joint(0.0, 0.0, 0.0, False),
    "waist_roll": Joint(0.0, 0.0, 0.0, False),
    "waist_pitch": Joint(0.0, 0.0, 0.0, False),
}


def _build_table() -> dict[str, Joint]:
    table = {}
    for group in (LEG, WAIST, ARM):  # same order as the Unitree motors: left leg, right leg, waist, arms
        if group is WAIST:
            table.update({f"{name}_joint": joint for name, joint in group.items()})
            continue
        for side in ("left", "right"):
            for name, joint in group.items():
                sign = -1.0 if side == "right" and joint.mirrored else 1.0
                table[f"{side}_{name}_joint"] = Joint(
                    sign * joint.rest, sign * joint.center, joint.half, joint.mirrored
                )
    return table


JOINTS = _build_table()
JOINT_NAMES = list(JOINTS)


def joint_type(joint: str) -> str:
    return re.sub("^(left|right)_|_joint$", "", joint)


def gains(name: str) -> tuple[np.ndarray, np.ndarray]:
    """kp and kd of the 29 joints for one of the GAINS sets."""
    values = np.array([GAINS[name][joint_type(joint)] for joint in JOINT_NAMES], dtype=float)
    return values[:, 0], values[:, 1]


REST = np.array([joint.rest for joint in JOINTS.values()])
LIMBS = {
    f"{side}_{limb}": [f"{side}_{name}_joint" for name in group]
    for side in ("left", "right")
    for limb, group in (("leg", LEG), ("arm", ARM))
}


def base_of(limb: str) -> str:
    """Body the limb hangs from; it carries an IMU (pelvis: LowState, torso: rt/secondary_imu)."""
    return "pelvis" if limb.endswith("leg") else "torso"


def joint_columns(limb: str) -> list[int]:
    return [JOINT_NAMES.index(name) for name in LIMBS[limb]]


# ------------------------------------------------------------------------------------------- one-limb fit model
BASE_JOINTS = ("base_x", "base_y", "base_z", "base_rx", "base_ry", "base_rz")
BASE_ARMATURE = 1e4  # so heavy that the limb cannot disturb the prescribed motion
BASE_OMEGA = 2 * np.pi * 30.0  # [rad/s], bandwidth of the servo on the prescribed motion
BASE_KP = BASE_ARMATURE * BASE_OMEGA**2
BASE_KD = 2.0 * BASE_ARMATURE * BASE_OMEGA


def limb_spec(limb: str, base_quat: np.ndarray, kp: np.ndarray, kd: np.ndarray, delay_samples: int = 48):
    """MjSpec of one limb of the Unitree model on a base with 6 position-driven joints, placed at the IMU."""
    source = ET.parse(MODEL_XML).getroot()
    base = next(b for b in source.iter("body") if b.get("name") == {"pelvis": "pelvis", "torso": "torso_link"}[base_of(limb)])
    imu = np.fromstring(next(s for s in base.findall("site")).get("pos"), sep=" ")
    names = LIMBS[limb]
    limb_root = next(b for b in base.findall("body") if any(j.get("name") == names[0] for j in b.iter("joint")))
    limb_root.set("pos", " ".join(map(str, np.fromstring(limb_root.get("pos"), sep=" ") - imu)))
    for parent in list(limb_root.iter()):
        for child in list(parent):
            if child.tag in ("geom", "site"):  # link inertias are explicit; the limb must not touch anything
                parent.remove(child)

    root = ET.Element("mujoco", model=f"g1_{limb}")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=repr(FIT_DT), integrator="implicitfast",
                  gravity=" ".join(map(str, GRAVITY)))
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="base", quat=" ".join(map(str, base_quat)))
    ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
    for i, name in enumerate(BASE_JOINTS):
        axis = " ".join("1" if k == i % 3 else "0" for k in range(3))
        ET.SubElement(body, "joint", name=name, type="slide" if i < 3 else "hinge", axis=axis, armature=str(BASE_ARMATURE))
    body.append(limb_root)

    actuators = ET.SubElement(root, "actuator")
    for name in BASE_JOINTS:
        ET.SubElement(actuators, "general", name=name, joint=name, biastype="affine", gainprm=repr(BASE_KP),
                      biasprm=f"0 {-BASE_KP!r} {-BASE_KD!r}")
    for name, p, d in zip(names, kp, kd, strict=True):
        ET.SubElement(actuators, "general", name=name, joint=name, biastype="affine", gainprm=repr(float(p)),
                      biasprm=f"0 {-float(p)!r} {-float(d)!r}", user=f"{float(p)!r} {float(d)!r}", nsample=str(delay_samples), interp="linear")
    sensors = ET.SubElement(root, "sensor")
    for name in names:
        ET.SubElement(sensors, "jointpos", name=f"{name}_pos", joint=name)
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def base_motion(quat: np.ndarray, gyro: np.ndarray, accel: np.ndarray, cutoff_hz: float = 40.0):
    """Reference of the 6 base joints from an IMU recording (quat wxyz, body gyro, body accelerometer).

    Integrating the accelerometer makes the position drift. It does not matter: the limb only feels the
    acceleration and the rotation of its base, not its position or its constant velocity.

    Returns the mean orientation (wxyz), and position, velocity and actuator command of the base joints.
    """
    dt = 1.0 / RECORD_HZ
    sos = butter(2, cutoff_hz, fs=RECORD_HZ, output="sos")
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    mean = rotation.mean()
    angles = np.unwrap((mean.inv() * rotation).as_euler("XYZ"), axis=0)
    angles = sosfiltfilt(sos, angles, axis=0)
    # intrinsic XYZ rates from the gyro: less noisy than differentiating the angles
    _, b, c = angles.T
    w = sosfiltfilt(sos, gyro, axis=0)
    rx = (np.cos(c) * w[:, 0] - np.sin(c) * w[:, 1]) / np.cos(b)
    ry = np.sin(c) * w[:, 0] + np.cos(c) * w[:, 1]
    rates = np.stack([rx, ry, w[:, 2] - np.sin(b) * rx], axis=1)
    angular_acc = np.gradient(rates, dt, axis=0)

    acc = mean.inv().apply(rotation.apply(sosfiltfilt(sos, accel, axis=0)) + GRAVITY)
    velocity = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (acc[1:] + acc[:-1]) * dt, axis=0)])
    position = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * dt, axis=0)])

    q = np.hstack([position, angles])
    qd = np.hstack([velocity, rates])
    qdd = np.hstack([acc, angular_acc])
    return mean.as_quat()[[3, 0, 1, 2]], q, qd, q + (BASE_KD * qd + BASE_ARMATURE * qdd) / BASE_KP
