"""Simulated G1 lying on the ground, with the DDS messages of the real one. Loopback and domain 1 only.

    python sysid_mujoco/g1/sim_robot.py                                     # terminal 1
    python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --sim        # terminal 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sysid_mujoco.g1 import model as g1  # noqa: E402
from sysid_mujoco.g1 import robot, simulate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--mode-machine", type=int, default=5)
    parser.add_argument("--posture", choices=("back", "front"), default="back")
    parser.add_argument("--freeze-after", type=float, default=None, help="stop publishing after this time, to test the collector")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__IMUState_, unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowCmd_, LowState_

    robot.connect(sim=True, interface=None)
    simulate.SIM_DT = 0.0005
    model = simulate.full_model(simulate.true_parameters())
    model.actuator_gainprm[:, 0] = 0
    model.actuator_biasprm[:, :3] = 0
    model.actuator_biasprm[:, 2] = -3.0  # damping until the first command, as when the robot is switched on
    start = g1.REST * 0.4
    data = simulate.place_lying(model, start)
    if args.posture == "front":
        data.qpos[3:7] = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]
        data.qpos[2] += 0.1
    received = {"message": None, "count": 0}

    def on_command(msg):
        received["message"] = msg
        received["count"] += 1

    subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
    subscriber.Init(on_command, 10)
    low, imu = ChannelPublisher("rt/lowstate", LowState_), ChannelPublisher("rt/secondary_imu", IMUState_)
    low.Init()
    imu.Init()
    state, torso = unitree_hg_msg_dds__LowState_(), unitree_hg_msg_dds__IMUState_()
    state.mode_machine = args.mode_machine
    bodies = {"torso": model.body("torso_link").id, "pelvis": model.body("pelvis").id}
    rng = np.random.default_rng(5)
    viewer = None
    if args.view:
        from mujoco import viewer as mujoco_viewer
        viewer = mujoco_viewer.launch_passive(model, data)

    def fill_imu(target, body, offset):
        target.quaternion = data.xquat[bodies[body]].tolist()
        target.gyroscope = (data.sensordata[offset:offset + 3] + rng.normal(0, 5e-3, 3)).tolist()
        target.accelerometer = (data.sensordata[offset + 3:offset + 6] + rng.normal(0, 0.05, 3)).tolist()

    print("Simulated G1 running on loopback, domain 1", flush=True)
    begin = next_tick = time.monotonic()
    late = 0
    last = None
    while time.monotonic() - begin < args.seconds:
        message = received["message"]
        if message is not None and message is not last:
            last = message
            motors = message.motor_cmd[:29]
            kp, kd = np.array([m.kp for m in motors]), np.array([m.kd for m in motors])
            model.actuator_gainprm[:, 0], model.actuator_biasprm[:, 1], model.actuator_biasprm[:, 2] = kp, -kp, -kd
            data.ctrl[:] = [m.q for m in motors]
        mujoco.mj_step(model, data, 4)
        if args.freeze_after is None or time.monotonic() - begin < args.freeze_after:
            state.tick = int(1e3 * data.time)
            q, dq = data.qpos[7:].tolist(), data.qvel[6:].tolist()
            for motor, a, b, c in zip(state.motor_state, q, dq, data.actuator_force.tolist()):
                motor.q, motor.dq, motor.tau_est = a, b, c
            fill_imu(state.imu_state, "pelvis", 6)
            fill_imu(torso, "torso", 0)
            low.Write(state)
            imu.Write(torso)
        if viewer is not None and int(data.time * 500) % 10 == 0:
            viewer.sync()
        next_tick += 0.002
        wait = next_tick - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.005:
            late += 1
            next_tick = time.monotonic()
    print(f"Commands received: {received['count']}, late steps: {late}; gains at the end {np.abs(model.actuator_gainprm[:, 0]).max()}")


if __name__ == "__main__":
    main()
