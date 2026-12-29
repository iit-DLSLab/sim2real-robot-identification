"""Read-only check of the G1: machine type, message rates, IMUs, joint positions. It never sends a command.

    python sysid_mujoco/g1/read_state.py --interface enp98s0      # robot lying on its back, still
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sysid_mujoco.g1 import model as g1  # noqa: E402
from sysid_mujoco.g1 import robot  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interface")
    parser.add_argument("--sim", action="store_true", help="simulated robot of sim_robot.py")
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    robot.connect(args.sim, args.interface)
    reader = robot.StateReader()
    reader.start()
    first, _ = reader.wait()
    print(f"mode_machine: {first['mode_machine']} -> {robot.MODELS.get(first['mode_machine'], 'unknown')}")
    print(f"mode_pr: {first['mode_pr']} (0: ankles and waist as pitch/roll)")
    print(f"Listening for {args.seconds:.0f} s, keep the robot still...")
    # as in collect.py: a garbage collection stops the reader and looks like a gap in the messages
    gc.collect()
    gc.freeze()
    gc.disable()
    with reader.lock:
        reader.logging = True
    time.sleep(args.seconds)
    with reader.lock:
        reader.logging = False
    for name, log in (("pelvis (rt/lowstate)", reader.state_log), ("torso (rt/secondary_imu)", reader.torso_log)):
        if len(log) < 10:
            print(f"{name}: only {len(log)} messages")
            continue
        t = np.array([s["t"] for s in log])
        up = np.mean([robot.upward(s["quat"]) for s in log], axis=0)
        accel = np.array([s["accel"] for s in log])
        mean = accel.mean(axis=0)
        error = np.degrees(np.arccos(np.clip(up @ mean / np.linalg.norm(up) / np.linalg.norm(mean), -1, 1)))
        repeated = np.mean(np.all(np.diff(accel, axis=0) == 0, axis=1))
        print(f"{name}: {(len(t) - 1) / (t[-1] - t[0]):.0f} Hz, longest gap {1e3 * np.diff(t).max():.1f} ms, "
              f"repeated samples {100 * repeated:.0f}%")
        print(f"  up in body axes {up.round(3)} ({'on its back' if up[0] > 0.9 else 'NOT on its back'})")
        print(f"  accelerometer {mean.round(3)} m/s2, norm {np.linalg.norm(mean):.3f}, noise {accel.std(axis=0).round(3)}, "
              f"{error:.2f} deg from the orientation")
        print(f"  gyroscope {np.mean([s['gyro'] for s in log], axis=0).round(4)} rad/s")
    last = reader.state_log[-1] if reader.state_log else first
    print(f"Hottest motor {last['temperature']} C. Joint positions [rad]:")
    for name, q in zip(g1.JOINT_NAMES, last["q"], strict=True):
        print(f"  {name:<28}{q:>8.3f}")


if __name__ == "__main__":
    main()
