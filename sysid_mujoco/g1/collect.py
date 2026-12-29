"""Record one limb of the real G1 lying on its back. THIS MOVES THE ROBOT (except with --preview).

    python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --preview
    python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --interface enp98s0 --rehearse
    python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --interface enp98s0

Sequence: hold the current posture, go to the resting posture, lift the limb, wait for the operator, excitation,
back to the resting posture, release. While it moves, Enter or any button of the remote stops it: every motor
goes to damping, a raised limb comes down slowly. Keep the hardware emergency stop at hand anyway.
"""

from __future__ import annotations

import argparse
import gc
import select
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collection_trajectories as trajectories  # noqa: E402
from sysid_mujoco.g1 import model as g1  # noqa: E402
from sysid_mujoco.g1 import robot, simulate  # noqa: E402

DT = 1.0 / g1.RECORD_HZ
STATE_TIMEOUT = 0.05  # [s]
MAX_JOINT_SPEED = 8.0  # [rad/s]
MAX_TRACKING_ERROR = 0.8  # [rad]; a leg sags and lags by up to 0.6 rad at the default gains
MAX_BASE_ROTATION = 20.0  # [deg], pelvis or torso, from the start of the motion
MAX_TEMPERATURE = 80  # [C]
MAX_LATE = 0.02  # [s], delay of the command loop
RAMP_SPEED = 0.4  # [rad/s]
REHEARSAL_SLOWDOWN = 3
STOP_DAMPING = np.array([8.0 if any(k in n for k in ("hip", "knee", "waist")) else 2.0 for n in g1.JOINT_NAMES])
STOP_DURATION = 3.0  # [s]


class Stop(RuntimeError):
    pass


def ramp(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    return trajectories.reset_ramp_trajectory(start, end, g1.RECORD_HZ, max_velocity=RAMP_SPEED).positions


def check_self_collision(model, path: np.ndarray, start: np.ndarray) -> None:
    """The ramps start from wherever the robot is: refuse new contacts between its links (the floor is ignored)."""
    data = mujoco.MjData(model)

    def touching(q):
        data.qpos[:7] = [0, 0, 5, 1, 0, 0, 0]
        data.qpos[7:] = q
        mujoco.mj_forward(model, data)
        return {tuple(sorted(model.body(model.geom_bodyid[g]).name for g in c.geom)) for c in data.contact if c.dist < 0}

    allowed = touching(start)
    for q in path[::25]:
        if new := touching(q) - allowed:
            raise SystemExit(f"The way to the resting posture makes links collide: {sorted(new)}. "
                             "Move the limbs by hand closer to the resting posture and retry.")


def resample(log: list[dict], grid: np.ndarray, key: str) -> np.ndarray:
    t = np.array([s["t"] for s in log])
    values = np.array([s[key] for s in log], dtype=float)
    if key == "quat":
        flips = np.sign(np.sum(values[1:] * values[:-1], axis=1))
        values[1:] *= np.cumprod(np.where(flips == 0, 1, flips))[:, None]
    out = np.stack([np.interp(grid, t, c) for c in values.T], axis=1)
    return out / np.linalg.norm(out, axis=1, keepdims=True) if key == "quat" else out


class Controller:
    """Sends the commands at 500 Hz and checks the state at every step."""

    def __init__(self, reader: robot.StateReader, kp: np.ndarray, kd: np.ndarray) -> None:
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self.reader, self.crc = reader, CRC()
        self.kp, self.kd = kp, kd
        state, torso = reader.latest()
        self.up = {"pelvis": robot.upward(state["quat"]), "torso": robot.upward(torso["quat"])}
        self.command = unitree_hg_msg_dds__LowCmd_()
        self.command.mode_pr = 0
        self.command.mode_machine = state["mode_machine"]
        for i, motor in enumerate(self.command.motor_cmd):
            motor.mode = 1 if i < 29 else 0
            motor.q = motor.dq = motor.tau = motor.kp = motor.kd = 0.0
        self.publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.publisher.Init()
        self.next = time.monotonic()
        self.worst = {"late [ms]": 0.0, "tracking [rad]": 0.0, "speed [rad/s]": 0.0, "rotation [deg]": 0.0}

    def send(self, q, kp, kd) -> None:
        for motor, a, b, c in zip(self.command.motor_cmd, q.tolist(), kp.tolist(), kd.tolist()):
            motor.q, motor.kp, motor.kd = a, b, c
        self.command.crc = self.crc.Crc(self.command)
        self.publisher.Write(self.command)

    def check(self, target, tracking: bool) -> None:
        state, torso = self.reader.latest()
        now = time.monotonic()
        for name, sample in (("rt/lowstate", state), ("rt/secondary_imu", torso)):
            if now - sample["t"] > STATE_TIMEOUT:
                raise Stop(f"no {name} for {1e3 * (now - sample['t']):.0f} ms")
        if not (np.isfinite(state["q"]).all() and np.isfinite(state["dq"]).all()):
            raise Stop("invalid joint state")
        if state["buttons"]:
            raise Stop("button of the remote pressed")
        speed = np.abs(state["dq"])
        error = np.abs(state["q"] - target)
        rotation = max(np.degrees(np.arccos(np.clip(robot.upward(s["quat"]) @ self.up[n], -1, 1)))
                       for n, s in (("pelvis", state), ("torso", torso)))
        for key, value in (("speed [rad/s]", speed.max()), ("tracking [rad]", error.max() if tracking else 0.0),
                           ("rotation [deg]", rotation)):
            self.worst[key] = max(self.worst[key], float(value))
        if speed.max() > MAX_JOINT_SPEED:
            raise Stop(f"{g1.JOINT_NAMES[speed.argmax()]} at {speed.max():.1f} rad/s")
        if tracking and error.max() > MAX_TRACKING_ERROR:
            raise Stop(f"{g1.JOINT_NAMES[error.argmax()]} is {error.max():.2f} rad away from its target")
        if rotation > MAX_BASE_ROTATION:
            raise Stop(f"the body turned by {rotation:.0f} deg")
        if state["temperature"] > MAX_TEMPERATURE:
            raise Stop(f"motor at {state['temperature']} C")

    def tick(self) -> None:
        self.next += DT
        wait = self.next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
            return
        self.worst["late [ms]"] = max(self.worst["late [ms]"], -1e3 * wait)
        if -wait > MAX_LATE:
            raise Stop(f"the command loop is {-1e3 * wait:.0f} ms late")

    def play(self, path: np.ndarray, kp_scale=None, tracking: bool = True) -> float:
        """Send a path, one row per step; returns the time of the first command."""
        first = None
        for k, target in enumerate(path):
            self.check(target, tracking)
            if k % 10 == 0 and line_typed() is not None:
                raise Stop("Enter pressed")
            now = time.monotonic()
            first = now if first is None else first
            self.send(target, self.kp * (1.0 if kp_scale is None else kp_scale[k]), self.kd)
            self.tick()
        return first

    def hold_until_line(self, target) -> str:
        while True:
            self.check(target, True)
            self.send(target, self.kp, self.kd)
            if (line := line_typed()) is not None:
                return line
            self.tick()

    def damp(self) -> None:
        """Damping on every motor, then no torque. It does not need the state of the robot."""
        q, zero = np.zeros(29), np.zeros(29)
        for _ in range(int(STOP_DURATION * g1.RECORD_HZ)):
            self.send(q, zero, STOP_DAMPING)
            time.sleep(DT)
        for _ in range(10):
            self.send(q, zero, zero)
            time.sleep(DT)


def line_typed() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if line == "":
            raise Stop("the terminal was closed")
        return line.strip()
    return None


def someone_else_commands(seconds: float = 0.5) -> bool:
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    seen = []
    subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
    subscriber.Init(lambda msg: seen.append(1), 1)
    time.sleep(seconds)
    subscriber.Close()
    return bool(seen)


def release_motion_mode() -> None:
    """Turn off Unitree's own controller, which would fight with ours."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    client = MotionSwitcherClient()
    client.SetTimeout(5.0)
    client.Init()
    for _ in range(5):
        status, mode = client.CheckMode()
        if status != 0:
            raise SystemExit(f"CheckMode failed ({status})")
        if not mode.get("name"):
            return
        print(f"Active Unitree controller: {mode['name']}. Releasing it leaves the robot limp.")
        if input("Type RELEASE to turn it off: ").strip() != "RELEASE":
            raise SystemExit("Cancelled, nothing was sent")
        client.ReleaseMode()
        time.sleep(1.0)
    raise SystemExit("The Unitree controller is still active")


def save(reader, args, desired, start: float, mode_machine: int) -> bool:
    """Put the messages on the time grid of the commands. Returns False if the recording is not usable."""
    grid = start + np.arange(len(desired)) * DT
    state_log, torso_log = reader.state_log, reader.torso_log
    problems = []
    for name, log in (("lowstate", state_log), ("secondary_imu", torso_log)):
        t = np.array([s["t"] for s in log])
        inside = t[(t >= grid[0] - 0.05) & (t <= grid[-1] + 0.05)]
        if len(inside) < 2:
            raise RuntimeError(f"no {name} messages during the recording")
        rate, gap = (len(inside) - 1) / (inside[-1] - inside[0]), np.diff(inside).max()
        values = np.array([np.r_[s["accel"], s["gyro"]] for s in log])
        repeated = np.mean(np.all(np.diff(values, axis=0) == 0, axis=1))
        print(f"{name}: {rate:.0f} Hz, longest gap {1e3 * gap:.1f} ms, repeated samples {100 * repeated:.0f}%")
        if rate < 300 or gap > 0.02 or repeated > 0.4:
            problems.append(name)
    kp, kd = g1.gains(args.gains)
    data = {
        "time": np.arange(len(desired)) * DT, "des_dof_pos": desired, "des_dof_vel": np.zeros_like(desired),
        "dof_pos": resample(state_log, grid, "q"), "dof_vel": resample(state_log, grid, "dq"),
        "tau_est": resample(state_log, grid, "tau"), "kp": kp, "kd": kd,
        "limb": args.limb, "joint_names": g1.JOINT_NAMES, "excitation_seed": args.seed,
        "excitation_speed_scale": args.speed, "base": "sim_robot" if args.sim else "real", "mode_machine": mode_machine,
        "gains": args.gains,
    }
    for name, log in (("pelvis", state_log), ("torso", torso_log)):
        for key in ("quat", "gyro", "accel"):
            data[f"{name}_{key}"] = resample(log, grid, key)
    folder = g1.REPO_ROOT / ("datasets/g1_sim" if args.sim else "datasets/g1")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{'BAD_' if problems else ''}{args.limb}_{args.gains}_{'dds' if args.sim else 'real'}_{args.seed}"
    n = 1
    while (path := folder / f"{stem}_{n}.npz").exists():
        n += 1
    np.savez(path, **data)
    print(f"Saved {path}")
    if problems:
        print(f"PROBLEM with {', '.join(problems)}: do not use this recording for the fit")
    return not problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limb", choices=list(g1.LIMBS), required=True)
    parser.add_argument("--seed", type=int, default=trajectories.DEFAULT_SEED)
    parser.add_argument("--speed", type=float, default=None, help="excitation speed scale in (0, 1]")
    parser.add_argument("--gains", choices=list(g1.GAINS), default=g1.DEFAULT_GAINS)
    parser.add_argument("--interface", help="wired interface of the robot, e.g. enp98s0")
    parser.add_argument("--preview", action="store_true", help="print the motion and check it, no connection")
    parser.add_argument("--rehearse", action="store_true", help=f"same path {REHEARSAL_SLOWDOWN} times slower, not saved")
    parser.add_argument("--sim", action="store_true", help="simulated robot of sim_robot.py")
    args = parser.parse_args()
    if args.speed is None:
        args.speed = g1.DEFAULT_SPEED[args.limb.split("_")[1]]

    model = simulate.full_model({k: np.full(29, 0.01) for k in ("armature", "damping", "frictionloss")})
    desired = simulate.reference(args.limb, args.seed, args.speed)
    simulate.check_motion(model, args.limb, desired)
    lift = ramp(g1.REST, desired[0])
    simulate.check_motion(model, args.limb, lift[len(lift) // 2:])
    columns = g1.joint_columns(args.limb)
    print(trajectories.JointTrajectory(desired[:, columns], g1.RECORD_HZ, "excitation").describe(g1.LIMBS[args.limb]))
    kp, kd = g1.gains(args.gains)
    print(f"Gains of the limb ({args.gains}): kp", kp[columns], "kd", kd[columns])
    if args.preview:
        return

    robot.connect(args.sim, args.interface)
    reader = robot.StateReader()
    reader.start()
    state, torso = reader.wait()
    mode_machine = state["mode_machine"]
    print(f"mode_machine {mode_machine}: {robot.MODELS.get(mode_machine, 'unknown')}")
    if mode_machine not in robot.FREE_WAIST_29DOF:
        raise SystemExit("Only the 29-joint G1 with a free waist is supported")
    if mode_machine != g1.MODEL_MODE:
        print(f"NOTE: the fit model is for mode {g1.MODEL_MODE}. The recording stays valid, the model must be changed.")

    def check_posture(state, torso):
        for name, s in (("pelvis", state), ("torso", torso)):
            if robot.upward(s["quat"])[0] < 0.9 or s["accel"][0] < 0.9 * 9.81:
                raise SystemExit(f"The {name} is not lying on its back: up {robot.upward(s['quat']).round(2)}, "
                                 f"accelerometer {s['accel'].round(1)}")
        if np.abs(state["dq"]).max() > 0.3:
            raise SystemExit("The robot is moving")

    check_posture(state, torso)
    if not args.sim:
        release_motion_mode()
        time.sleep(1.0)
    if someone_else_commands():
        raise SystemExit("Another program is sending commands on rt/lowcmd: stop it first")

    state, torso = reader.latest()
    check_posture(state, torso)
    start_q = state["q"].copy()
    limits = model.jnt_range[1:]
    if np.any(start_q < limits[:, 0] - 0.05) or np.any(start_q > limits[:, 1] + 0.05):
        raise SystemExit("A joint is outside the limits of the model")
    to_rest = ramp(start_q, g1.REST)
    check_self_collision(model, to_rest, start_q)
    print(f"Largest move to the resting posture: {np.abs(start_q - g1.REST).max():.2f} rad in {len(to_rest) * DT:.1f} s")
    print("Nobody within reach. While it moves, Enter or any button of the remote stops it.")
    if input("Type MOVE to start: ").strip() != "MOVE":
        raise SystemExit("Cancelled, nothing was sent")
    state, torso = reader.wait()
    check_posture(state, torso)
    if np.abs(state["q"] - start_q).max() > 0.05:
        raise SystemExit("The robot moved in the meantime: start again")

    if args.rehearse:
        fine = np.arange((len(desired) - 1) * REHEARSAL_SLOWDOWN + 1) / REHEARSAL_SLOWDOWN
        motion = np.stack([np.interp(fine, np.arange(len(desired)), c) for c in desired.T], axis=1)
    else:
        motion = desired
    controller = Controller(reader, *g1.gains(args.gains))
    clean = False
    recorded_from = None
    # a garbage collection stops every thread for about 45 ms, commands included
    gc.collect()
    gc.freeze()
    gc.disable()
    controller.next = time.monotonic()
    try:
        n = int(2.0 / DT)
        controller.play(np.tile(start_q, (n, 1)), np.linspace(0, 1, n))
        controller.play(to_rest)
        controller.play(lift)
        print("Limb lifted. Enter: start the excitation. Anything else and Enter: put it down.")
        if controller.hold_until_line(desired[0]) == "":
            print("Moving. Enter stops it.")
            with reader.lock:
                reader.logging = not args.rehearse
            started = controller.play(motion)
            controller.play(np.tile(motion[-1], (25, 1)))
            with reader.lock:
                reader.logging = False
            if not args.rehearse:
                recorded_from = started
        controller.play(lift[::-1])
        controller.play(np.tile(g1.REST, (n, 1)), np.linspace(1, 0, n), tracking=False)
        clean = True
    except (Stop, KeyboardInterrupt) as reason:
        print(f"\nSTOPPED: {reason or 'Ctrl+C'}. Damping.")
    finally:
        if not clean:
            controller.damp()
        with reader.lock:
            reader.logging = False
        controller.send(np.zeros(29), np.zeros(29), np.zeros(29))
    gc.enable()
    print("Largest values:", {k: round(v, 2) for k, v in controller.worst.items()})
    ok = clean
    if recorded_from is not None:
        ok = save(reader, args, desired, recorded_from, mode_machine) and clean
    elif not args.rehearse:
        print("Nothing recorded")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
