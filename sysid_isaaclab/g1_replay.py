"""Replay G1 recordings in Isaac Lab with given joint parameters and print the error of every joint.

    python sysid_isaaclab/g1_replay.py --dataset datasets/g1/isaaclab/left_arm_falcon_real_2_1.pt --params mean_100.pt

--params takes results of my_fit.py (mean_XXX.pt) and of sysid_mujoco/g1/fit.py (.json). Every recording is replayed
with every set of parameters and the gains it was made with; all the recordings must have the same limb.
"""

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", nargs="+", type=Path, required=True)
parser.add_argument("--params", nargs="+", type=Path, required=True)
parser.add_argument("--output", type=Path, default=None, help="save the simulated joint positions (.npz)")
parser.add_argument("--steps", type=int, default=None, help="replay only the first steps")
add_launcher_args(parser)
args, presets = parser.parse_known_args()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import register_my_tasks  # noqa: E402, F401


def load_params(path: Path, joints: list[str]) -> torch.Tensor:
    """Armature, damping and friction of the joints, shape (3, joints)."""
    if path.suffix == ".json":
        values = json.loads(path.read_text())["parameters"]
        return torch.tensor([[values[f"{j}_{key}"] for j in joints] for key in ("armature", "damping", "frictionloss")])
    return torch.load(path, map_location="cpu").float()[:3 * len(joints)].view(3, -1)


def main(env_cfg, datasets):
    env = gym.make(task, cfg=env_cfg)
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    joints = env_cfg.sim2real.joint_order
    ids = torch.tensor([robot.joint_names.index(name) for name in joints], device=device)
    n = len(args.params)
    params = torch.stack([load_params(path, joints) for path in args.params]).to(device).repeat(len(datasets), 1, 1)
    target, measured = (torch.stack([d[key] for d in datasets]).to(device).repeat_interleave(n, dim=0)
                        for key in ("des_dof_pos", "dof_pos"))
    target, measured = target[:, :args.steps], measured[:, :args.steps]
    env.reset()
    robot.write_joint_armature_to_sim_index(armature=params[:, 0], joint_ids=ids)
    friction = {"joint_friction_coeff": params[:, 2], "joint_viscous_friction_coeff": params[:, 1]}
    if hasattr(robot, "write_joint_dynamic_friction_coefficient_to_sim_index"):
        friction["joint_dynamic_friction_coeff"] = params[:, 2]
    robot.write_joint_friction_coefficient_to_sim_index(**friction, joint_ids=ids)
    robot.write_joint_position_to_sim_index(position=measured[:, 0], joint_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(measured[:, 0]), joint_ids=ids)
    for actuator in robot.actuators.values():
        if hasattr(actuator, "update_time_lags"):
            actuator.update_time_lags(torch.zeros(len(params), dtype=torch.int, device=device))
            actuator.reset(torch.arange(len(params), device=device))
    simulated = torch.empty_like(measured)
    with torch.inference_mode():
        for k in range(target.shape[1]):
            simulated[:, k] = robot.data.joint_pos.torch[:, ids]
            actions = torch.zeros(env.action_space.shape, device=device)
            actions[:, ids] = target[:, k]
            env.step(actions)
    error = 1e3 * (simulated - measured).square().mean(dim=1).sqrt()
    print("\nJoint RMSE [mrad]:", " ".join(joints))
    for i, row in enumerate(error.tolist()):
        print(f"{args.dataset[i // n].stem} | {args.params[i % n]} | {' '.join(f'{v:.2f}' for v in row)}")
    if args.output:
        np.savez(args.output, simulated=simulated.cpu().numpy(), measured=measured.cpu().numpy())
    env.close()


if __name__ == "__main__":
    data = [torch.load(path, map_location="cpu") for path in args.dataset]
    if any(d["limb"] != data[0]["limb"] for d in data):
        parser.error("the recordings must have the same limb")
    task = "IsaacLab-Pace-g1-" + data[0]["limb"].title().replace("_", "")
    cfg = parse_env_cfg(task, device=args.device, num_envs=len(args.dataset) * len(args.params), overrides=presets)
    cfg.sim2real.data_dir = [str(path) for path in args.dataset]
    with launch_simulation(cfg, args):
        main(cfg, data)
