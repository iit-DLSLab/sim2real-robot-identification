"""Convert the recordings of sysid_mujoco/g1/collect.py for the G1 tasks of the calibration in Isaac Lab.

    python sysid_isaaclab/g1_dataset.py datasets/g1/left_arm_falcon_real_1_1.npz --offsets fit_1.json fit_2.json

Only the moving limb is kept. The robot was lying on the ground, so the motion of the base of the limb is stored too
(see tasks/g1_pace_env_cfg.py). `des_dof_pos` is the command as the motor sees it: late by the measured delay, which
is not a multiple of the simulation step, and shifted by the constant torque of the motor found by the MuJoCo fit,
as PACE has no parameter for it. `des_dof_pos_sent` is the command as sent.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sysid_mujoco.g1 import model as g1  # noqa: E402

DELAY = 0.0033  # [s], measured from the commands and the motor torques
TORQUE_SCALE = 1.3  # commanded torque over real torque
CUTOFF_HZ = 40.0


def convert(path: Path, fits: list[Path]) -> dict:
    with np.load(path) as file:
        data = {key: file[key] for key in file.files}
    limb = str(data["limb"])
    columns, names, base = g1.joint_columns(limb), g1.LIMBS[limb], g1.base_of(limb)
    kp, kd = data["kp"][columns], data["kd"][columns]
    values = [json.loads(fit.read_text())["parameters"] for fit in fits]
    offset = np.array([np.mean([v[f"{name}_offset"] for v in values]) if values else 0.0 for name in names])
    time, sent = data["time"], data["des_dof_pos"][:, columns]
    command = np.stack([np.interp(time - DELAY, time, column) for column in sent.T], axis=1)
    sos = butter(2, CUTOFF_HZ, fs=g1.RECORD_HZ, output="sos")
    accel, gyro = (sosfiltfilt(sos, data[f"{base}_{key}"], axis=0) for key in ("accel", "gyro"))
    out = {
        "time": time, "dof_pos": data["dof_pos"][:, columns], "des_dof_pos": command + offset * TORQUE_SCALE / kp,
        "des_dof_pos_sent": sent, "kp": kp, "kd": kd, "motor_offset": offset,
        "base_accel": accel, "base_gyro": gyro, "base_angular_acc": np.gradient(gyro, 1.0 / g1.RECORD_HZ, axis=0),
    }
    out = {key: torch.from_numpy(np.array(value, dtype=np.float32)) for key, value in out.items()}
    out.update(limb=limb, joint_names=names, base=base, gains=str(data["gains"]), delay=DELAY, torque_scale=TORQUE_SCALE,
               excitation_seed=int(data["excitation_seed"]), excitation_speed_scale=float(data["excitation_speed_scale"]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--offsets", nargs="*", type=Path, default=[], help="results of sysid_mujoco/g1/fit.py, averaged")
    args = parser.parse_args()
    for path in args.recordings:
        output = path.parent / "isaaclab" / f"{path.stem}.pt"
        output.parent.mkdir(exist_ok=True)
        torch.save(convert(path, args.offsets), output)
        print(f"Saved {output} ({output.stat().st_size / 1e6:.1f} MB)")
