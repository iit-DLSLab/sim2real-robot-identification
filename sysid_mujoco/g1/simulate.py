"""Simulated recording: the whole G1 lies free on the ground and moves one limb. No robot, no DDS.

The joint parameters of the simulated robot are drawn at random and saved with the dataset, so that fit.py can be
checked against them.

    python sysid_mujoco/g1/simulate.py --limb left_leg --seed 1
    python sysid_mujoco/g1/simulate.py --limb left_leg --seed 1 --check      # clearances only
    python sysid_mujoco/g1/simulate.py --limb left_leg --seed 1 --view
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collection_trajectories as trajectories  # noqa: E402
from sysid_mujoco.g1 import model as g1  # noqa: E402

SIM_DT = 0.00025  # finer than the fit, so that the fit is not checked against its own discretization
SETTLE_S = 2.0
LIFT_S = 3.0
MIN_FLOOR_CLEARANCE = 0.03  # [m]


def reference(limb: str, seed: int, speed: float) -> np.ndarray:
    """Joint references of the recorded part, shape (n, 29): excitation of the limb, the rest held."""
    names = g1.LIMBS[limb]
    center = np.array([g1.JOINTS[n].center for n in names])
    half = np.array([g1.JOINTS[n].half for n in names])
    excitation = trajectories.generate_excitation(
        center - half, center + half, frequency=g1.RECORD_HZ, seed=seed, speed_scale=speed)
    excitation = trajectories.add_start_end_ramps(excitation, center, g1.RECORD_HZ)
    desired = np.tile(g1.REST, (len(excitation), 1))
    desired[:, g1.joint_columns(limb)] = excitation
    return desired


def true_parameters(seed: int = 0) -> dict[str, np.ndarray]:
    """Hidden parameters of the simulated robot, the same for every recording. Plausible sizes, not measured."""
    rng = np.random.default_rng(1000 + seed)
    armature = np.array([
        0.025 if any(k in n for k in ("knee", "hip_roll")) else 0.010 if any(k in n for k in ("hip", "waist_yaw"))
        else 0.0072 if any(k in n for k in ("ankle", "waist")) else 0.00425 if any(k in n for k in ("wrist_p", "wrist_y"))
        else 0.0036 for n in g1.JOINT_NAMES])
    size = np.clip(armature / 0.010, 0.4, 2.0)
    return {
        "armature": armature * rng.uniform(0.7, 1.5, len(armature)),
        "damping": size * rng.uniform(0.1, 0.6, len(armature)),
        "frictionloss": size * rng.uniform(0.1, 0.6, len(armature)),
    }


def full_model(truth: dict[str, np.ndarray], gains: str = g1.DEFAULT_GAINS, torque_scale: float = 1.0) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(g1.MODEL_XML))
    spec.option.timestep = SIM_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # set before compiling: MuJoCo derives the friction regularization from the armatures
    for i, name in enumerate(g1.JOINT_NAMES):
        joint = spec.joint(name)
        joint.armature = truth["armature"][i]
        joint.damping[0] = truth["damping"][i]
        joint.frictionloss = truth["frictionloss"][i]
    model = spec.compile()
    if [model.actuator(i).name for i in range(model.nu)] != g1.JOINT_NAMES:
        raise RuntimeError("The joint order of the model differs from the Unitree motor order")
    kp, kd = (value / torque_scale for value in g1.gains(gains))
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 2] = -kd
    return model


def lowest_point(model, data, bodies) -> float:
    """Lowest point of the given bodies, visual meshes included."""
    lowest = np.inf
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in bodies:
            continue
        height = data.geom_xpos[geom, 2]
        row = data.geom_xmat[geom].reshape(3, 3)[2]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            height += (model.mesh_vert[start:start + model.mesh_vertnum[mesh]] @ row).min()
        else:
            height -= model.geom_rbound[geom]
        lowest = min(lowest, height)
    return lowest


def place_lying(model, joints) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[3:7] = g1.LYING_QUAT
    data.qpos[7:] = joints
    mujoco.mj_forward(model, data)
    data.qpos[2] -= lowest_point(model, data, range(1, model.nbody)) - 0.002
    mujoco.mj_forward(model, data)
    return data


def limb_bodies(model, limb: str) -> set[int]:
    root = model.jnt_bodyid[model.joint(g1.LIMBS[limb][0]).id]
    bodies = {int(root)}
    for body in range(root + 1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return bodies


def check_motion(model, limb: str, desired: np.ndarray) -> None:
    """Kinematic check of the moving limb: joint limits, distance to the floor, collisions with the robot."""
    limits = model.jnt_range[1:]
    if np.any(desired < limits[:, 0]) or np.any(desired > limits[:, 1]):
        raise RuntimeError("The trajectory exceeds the joint limits")
    data = place_lying(model, g1.REST)
    bodies = limb_bodies(model, limb)
    # the root link of a leg is inside the hip and always close to the floor
    moving = bodies - {min(bodies)}
    clearance, hits = np.inf, set()
    for q in desired[::25]:
        data.qpos[7:] = q
        mujoco.mj_forward(model, data)
        clearance = min(clearance, lowest_point(model, data, moving))
        for contact in data.contact:
            pair = {int(model.geom_bodyid[g]) for g in contact.geom}
            if pair & moving and contact.dist < 0:
                hits.add(tuple(sorted(model.body(b).name for b in pair)))
    print(f"{limb}: lowest point of the moving links {clearance:.3f} m above the floor, collisions: {hits or 'none'}")
    if clearance < MIN_FLOOR_CLEARANCE or hits:
        raise RuntimeError("Unsafe trajectory")


def simulate(model, limb, desired, base: str, delay: float, noise_seed: int, view: bool) -> dict[str, np.ndarray]:
    data = place_lying(model, g1.REST)
    if base == "fixed":  # reference case: a pelvis and a waist that cannot move
        frozen = list(range(6)) + [int(model.joint(n).dofadr[0]) for n in g1.JOINT_NAMES if n.startswith("waist")]
        model.dof_armature[frozen] = 1e8
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    hz = g1.RECORD_HZ
    lift = np.linspace(0, 1, int(LIFT_S * hz))[:, None]
    lift = lift**2 * (3 - 2 * lift)
    commands = np.concatenate([
        np.tile(g1.REST, (int(SETTLE_S * hz), 1)),
        g1.REST + lift * (desired[0] - g1.REST),
        np.tile(desired[0], (int(SETTLE_S * hz), 1)),
        desired,
    ])
    first = len(commands) - len(desired)
    substeps = round(1.0 / hz / SIM_DT)
    delay_steps = round(delay / SIM_DT)
    rows = {k: [] for k in ("dof_pos", "dof_vel", "pelvis_quat", "torso_quat", "sensors", "contacts")}
    torso, pelvis = model.body("torso_link").id, model.body("pelvis").id
    bodies = limb_bodies(model, limb)
    moving = bodies - {min(bodies)}
    viewer = None
    if view:
        from mujoco import viewer as mujoco_viewer
        viewer = mujoco_viewer.launch_passive(model, data)
        viewer.cam.lookat[:], viewer.cam.distance = data.body("pelvis").xpos, 2.5
        viewer.cam.azimuth, viewer.cam.elevation = 120, -25
    shown_from = time.monotonic()
    for k in range(len(commands)):
        if k >= first:
            mujoco.mj_forward(model, data)
            rows["dof_pos"].append(data.qpos[7:].copy())
            rows["dof_vel"].append(data.qvel[6:].copy())
            rows["pelvis_quat"].append(data.xquat[pelvis].copy())
            rows["torso_quat"].append(data.xquat[torso].copy())
            rows["sensors"].append(data.sensordata.copy())
            rows["contacts"].append(sum(
                bool({int(model.geom_bodyid[g]) for g in c.geom} & moving) for c in data.contact))
        for s in range(substeps):
            data.ctrl[:] = commands[max(k * substeps + s - delay_steps, 0) // substeps]
            mujoco.mj_step(model, data)
        if viewer is not None and k % 8 == 0:  # about 60 frames per second, in real time
            if not viewer.is_running():
                raise SystemExit("Viewer closed, recording not saved")
            viewer.sync()
            time.sleep(max(0.0, shown_from + k / hz - time.monotonic()))
    if viewer is not None:
        viewer.close()
    rows = {k: np.asarray(v) for k, v in rows.items()}
    if rows["contacts"].any():
        raise RuntimeError(f"The moving limb touched something in {np.count_nonzero(rows['contacts'])} samples: "
                           "not saved, the fit does not model contacts")

    rng = np.random.default_rng(noise_seed)
    n = len(desired)
    out = {
        "time": np.arange(n) / hz,
        "dof_pos": rows["dof_pos"] + rng.normal(0, 2e-4, (n, 29)),
        "dof_vel": rows["dof_vel"] + rng.normal(0, 1e-2, (n, 29)),
        "des_dof_pos": desired,
        "des_dof_vel": np.zeros((n, 29)),
        "kp": model.actuator_gainprm[:, 0], "kd": -model.actuator_biasprm[:, 2],
    }
    imu_rng = np.random.default_rng(77)  # constant errors of the IMUs, the same in every recording
    order = ["torso", "pelvis"]  # sensor order of the Unitree model: gyro and accelerometer of each IMU
    for i, name in enumerate(order):
        # orientation error [rad]: constant part of about 0.3 deg, and noise
        tilt = imu_rng.normal(0, 5e-3, 3) + rng.normal(0, 5e-4, (n, 3))
        accel_bias = imu_rng.normal(0, 0.05, 3)
        quat = np.empty((n, 4))
        for j in range(n):
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, tilt[j] / np.linalg.norm(tilt[j]), np.linalg.norm(tilt[j]))
            mujoco.mju_mulQuat(quat[j], rows[f"{name}_quat"][j], dq)
        out[f"{name}_quat"] = quat
        out[f"{name}_gyro"] = rows["sensors"][:, 6 * i:6 * i + 3] + rng.normal(0, 5e-3, (n, 3))
        out[f"{name}_accel"] = rows["sensors"][:, 6 * i + 3:6 * i + 6] + accel_bias + rng.normal(0, 0.05, (n, 3))
    for name in order:
        relative = [2 * np.arccos(np.clip(abs(rows[f"{name}_quat"][0] @ q), 0, 1)) for q in rows[f"{name}_quat"]]
        print(f"{name} rotation during the recording: up to {np.degrees(np.max(relative)):.2f} deg")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limb", choices=list(g1.LIMBS), required=True)
    parser.add_argument("--seed", type=int, default=trajectories.DEFAULT_SEED, help="excitation seed")
    parser.add_argument("--speed", type=float, default=None, help="excitation speed scale in (0, 1]")
    parser.add_argument("--gains", choices=list(g1.GAINS), default=g1.DEFAULT_GAINS)
    parser.add_argument("--base", choices=("ground", "fixed"), default="ground")
    parser.add_argument("--delay", type=float, default=0.003, help="command delay of the simulated robot [s]")
    parser.add_argument("--torque-scale", type=float, default=1.0,
                        help="commanded torque over real torque of the simulated robot (about 1.3 on the real one)")
    parser.add_argument("--check", action="store_true", help="only check limits and clearances")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()

    if args.speed is None:
        args.speed = g1.DEFAULT_SPEED[args.limb.split("_")[1]]
    truth = true_parameters()
    model = full_model(truth, args.gains, args.torque_scale)
    desired = reference(args.limb, args.seed, args.speed)
    check_motion(model, args.limb, desired)
    if args.check:
        return
    recording = simulate(model, args.limb, desired, args.base, args.delay, args.seed, args.view)

    import torch
    data = {k: torch.from_numpy(np.asarray(v).copy()) for k, v in recording.items()}
    data.update(limb=args.limb, joint_names=g1.JOINT_NAMES, excitation_seed=args.seed,
                excitation_speed_scale=args.speed, base=args.base, gains=args.gains,
                sim_truth={**{k: v.tolist() for k, v in truth.items()}, "delay": args.delay, "torque_scale": args.torque_scale})
    data["kp"], data["kd"] = (torch.from_numpy(value) for value in g1.gains(args.gains))  # as commanded
    g1.SIM_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.torque_scale == 1.0 else f"_scale{args.torque_scale:g}"
    path = g1.SIM_DATASET_DIR / f"{args.limb}_{args.gains}_{args.base}_{args.seed}{suffix}.pt"
    torch.save(data, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
