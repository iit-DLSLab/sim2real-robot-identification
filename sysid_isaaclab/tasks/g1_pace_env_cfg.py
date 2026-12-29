"""PACE tasks for the Unitree G1, one per limb.

The G1 was recorded lying on its back, one limb moving at a time, so its base was not fixed. Here the root is fixed
and gravity is off: G1PaceEnv applies to every link of the limb the force it feels in the frame of its base (pelvis
for the legs, torso for the arms), from the accelerometer and the gyroscope of that body. In MuJoCo this gives the
same joint motion as a moving base within 0.5 mrad. Use the datasets written by g1_dataset.py.
"""

import os
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import configclass
from pace_sim2real import PaceCfg, PaceSim2realEnvCfg, PaceSim2realSceneCfg
from pace_sim2real.tasks.manager_based.pace.pace_sim2real_env_cfg import CMAESOptimizerCfg

from .pace_actuator import PaceDCMotorCfg
from .physics_cfg import PacePhysicsCfg

ISAAC_ASSET_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = f"{ISAAC_ASSET_DIR}/../../datasets/g1/isaaclab"

TORQUE_SCALE = 1.3  # commanded torque over real torque, measured on the robot
# FALCON gains, as commanded, and torque limit [Nm]: kp, kd, limit. G1PaceEnv replaces them with those of the recordings
LEG = {"hip_pitch": (100.0, 2.5, 88.0), "hip_roll": (100.0, 2.5, 139.0), "hip_yaw": (100.0, 2.5, 88.0),
       "knee": (200.0, 5.0, 139.0), "ankle_pitch": (20.0, 0.2, 50.0), "ankle_roll": (20.0, 0.1, 50.0)}
ARM = {"shoulder_pitch": (90.0, 2.0, 25.0), "shoulder_roll": (60.0, 1.0, 25.0), "shoulder_yaw": (20.0, 0.4, 25.0),
       "elbow": (60.0, 1.0, 25.0), "wrist_roll": (4.0, 0.2, 25.0), "wrist_pitch": (4.0, 0.2, 5.0),
       "wrist_yaw": (4.0, 0.2, 5.0)}
# Position of the IMU in the frame of its body, from the model
BASES = {"leg": ("pelvis", (0.04525, 0.0, -0.08339)), "arm": ("torso_link", (-0.03959, -0.00224, 0.14792))}


class G1PaceEnv(ManagerBasedRLEnv):
    """Applies the measured motion of the base as forces on the links of the limb."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        robot = self.scene["robot"]
        files = [cfg.sim2real.data_dir] if isinstance(cfg.sim2real.data_dir, str) else cfg.sim2real.data_dir
        datasets = [torch.load(file, map_location=self.device) for file in files]
        for file, data in zip(files, datasets, strict=True):
            if data["limb"] != cfg.limb:
                raise ValueError(f"{file} moves the {data['limb']}, the task is for the {cfg.limb}")
        num_steps = max(len(data["time"]) for data in datasets)

        def stack(key):  # (trajectories, steps, 3), same padding as my_fit.py
            return torch.stack([torch.cat([data[key], data[key][-1:].expand(num_steps - len(data[key]), -1)])
                                for data in datasets])

        self._accel, self._gyro, self._angular_acc = (
            stack(key) for key in ("base_accel", "base_gyro", "base_angular_acc"))
        if self.num_envs % len(datasets):
            raise ValueError(f"{self.num_envs} envs cannot be split over {len(datasets)} trajectories")
        # env k * num_candidates + i replays trajectory k, as in my_fit.py
        self._envs_per_trajectory = self.num_envs // len(datasets)
        # every trajectory is replayed with the gains of its recording: explicit actuators have their own tensors
        for i, joint in enumerate(cfg.joint_gains):
            actuator = robot.actuators[joint]
            for tensor, key in ((actuator.stiffness, "kp"), (actuator.damping, "kd")):
                gains = torch.stack([data[key][i] for data in datasets]) / TORQUE_SCALE
                tensor[:] = gains.repeat_interleave(self._envs_per_trajectory)[:, None]
        side, part = cfg.limb.split("_")
        words = ("hip", "knee", "ankle") if part == "leg" else ("shoulder", "elbow", "wrist")
        self._limb_bodies = [i for i, name in enumerate(robot.body_names)
                             if name.startswith(side) and any(word in name for word in words)]
        self._base_body = robot.body_names.index(cfg.base_body)
        self._imu_offset = torch.tensor(cfg.imu_offset, device=self.device)
        self._mass = robot.data.body_mass.torch[:, self._limb_bodies].clone()
        self._recording_step = 0

    def reset(self, *args, **kwargs):
        self._recording_step = 0
        return super().reset(*args, **kwargs)

    def step(self, action):
        k = min(self._recording_step, self._accel.shape[1] - 1)
        # the root and the waist are fixed at zero: the axes of the base are the world axes
        accel, gyro, angular_acc = (value[:, k].repeat_interleave(self._envs_per_trajectory, dim=0)[:, None]
                                    for value in (self._accel, self._gyro, self._angular_acc))
        data = self.scene["robot"].data
        imu = data.body_link_pos_w.torch[:, [self._base_body]] + self._imu_offset
        position = data.body_com_pos_w.torch[:, self._limb_bodies] - imu
        velocity = data.body_com_lin_vel_w.torch[:, self._limb_bodies]
        gyro, angular_acc = gyro.expand_as(position), angular_acc.expand_as(position)
        apparent = (accel + torch.linalg.cross(angular_acc, position)
                    + torch.linalg.cross(gyro, torch.linalg.cross(gyro, position))
                    + 2.0 * torch.linalg.cross(gyro, velocity))
        self.scene["robot"].permanent_wrench_composer.set_forces_and_torques_index(
            forces=-self._mass[..., None] * apparent, body_ids=self._limb_bodies, is_global=True)
        self._recording_step += 1
        return super().step(action)


def _actuators(limb: str) -> dict:
    side, part = limb.split("_")
    actuators = {}
    for joint, (kp, kd, effort) in (LEG if part == "leg" else ARM).items():
        actuators[joint] = PaceDCMotorCfg(
            joint_names_expr=[f"{side}_{joint}_joint"],
            saturation_effort=10.0 * effort,  # the recordings are far from the torque-speed limit
            effort_limit=effort,
            velocity_limit=37.0,
            stiffness=kp / TORQUE_SCALE,
            damping=kd / TORQUE_SCALE,
            encoder_bias=0.0,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.0,
            max_delay=1,
        )
    # every other joint is held at zero
    moving = "|".join((LEG if part == "leg" else ARM))
    actuators["held"] = ImplicitActuatorCfg(
        joint_names_expr=[rf"(?!{side}_({moving})_joint$).*"], stiffness=1.0e4, damping=1.0e3, armature=10.0,
        effort_limit_sim=1.0e5, friction=0.0)
    return actuators


def _robot(limb: str) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_ASSET_DIR}/../../robot_model/g1/generated_usd/g1.usda",
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
                max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
            # nothing touches in the recordings, but the collision meshes of hip and pelvis overlap
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
        actuators=_actuators(limb),
        soft_joint_pos_limit_factor=1.0,
    )


@configclass
class G1PaceCfg(PaceCfg):
    robot_name: str = "g1_sim"
    data_dir: str | list[str] = ""
    joint_order: list[str] = []
    bounds_params: torch.Tensor = torch.zeros((1, 2))
    cmaes: CMAESOptimizerCfg = CMAESOptimizerCfg(max_iteration=50, epsilon=0.02)


@configclass
class G1PaceEnvCfg(PaceSim2realEnvCfg):
    limb: str = "left_arm"
    gains_from_datasets: bool = True  # the recordings may have different gains, see G1PaceEnv
    joint_gains: dict = {}
    base_body: str = ""
    imu_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scene: PaceSim2realSceneCfg = PaceSim2realSceneCfg(robot=_robot("left_arm"))
    sim2real: G1PaceCfg = G1PaceCfg()

    def __post_init__(self):
        side, part = self.limb.split("_")
        self.joint_gains = LEG if part == "leg" else ARM
        self.base_body, self.imu_offset = BASES[part]
        self.scene.robot = _robot(self.limb)
        n = len(self.joint_gains)
        bounds = torch.zeros((4 * n + 1, 2))  # bias and delay stay at zero, see g1_dataset.py
        bounds[:n, 0] = 1e-3
        bounds[:n, 1] = 0.1  # armature [kgm2]
        bounds[n:2 * n, 1] = 1.0  # damping [Nm s/rad]
        bounds[2 * n:3 * n, 1] = 2.0 if part == "leg" else 1.0  # friction [Nm]
        self.sim2real = G1PaceCfg(
            robot_name=f"g1_{self.limb}_sim", joint_order=[f"{side}_{joint}_joint" for joint in self.joint_gains],
            bounds_params=bounds,
            data_dir=[str(path) for path in sorted(Path(DATASET_DIR).glob(f"{self.limb}_*_real_*.pt"))])
        super().__post_init__()
        self.sim.dt = 0.002  # 500 Hz, as the recordings
        self.sim.gravity = (0.0, 0.0, 0.0)
        self.sim.physics = PacePhysicsCfg()
        self.sim.use_newton_actuators = False
        self.decimation = 1


@configclass
class G1LeftArmPaceEnvCfg(G1PaceEnvCfg):
    limb: str = "left_arm"


@configclass
class G1RightArmPaceEnvCfg(G1PaceEnvCfg):
    limb: str = "right_arm"


@configclass
class G1LeftLegPaceEnvCfg(G1PaceEnvCfg):
    limb: str = "left_leg"


@configclass
class G1RightLegPaceEnvCfg(G1PaceEnvCfg):
    limb: str = "right_leg"
