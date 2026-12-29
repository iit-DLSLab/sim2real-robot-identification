"""State of the G1 over Unitree SDK2 (unitree_hg messages). Nothing in this file sends commands."""

from __future__ import annotations

import threading
import time

import numpy as np

SIM_DOMAIN, SIM_INTERFACE = 1, "lo"  # simulated robot (sim_robot.py), never the real one

# mode_machine -> Unitree model (unitree_ros, robots/g1_description/README.md)
MODELS = {
    1: "g1_23dof (deprecated)", 2: "g1_29dof (deprecated)", 3: "g1_29dof_lock_waist (deprecated)",
    4: "g1_23dof_rev_1_0", 5: "g1_29dof_rev_1_0", 6: "g1_29dof_lock_waist_rev_1_0", 9: "g1_dual_arm",
    10: "g1_23dof_mode_10", 11: "g1_29dof_mode_11", 12: "g1_29dof_mode_12 (waist locked)", 13: "g1_29dof_mode_13",
    14: "g1_29dof_mode_14 (waist locked)", 15: "g1_29dof_mode_15", 16: "g1_29dof_mode_16 (waist locked)",
    18: "g1_29dof_mode_18", 23: "g1_pl (G1+)",
}
FREE_WAIST_29DOF = (2, 5, 11, 13, 15, 18)  # modes the collector accepts


def connect(sim: bool, interface: str | None) -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    if sim:
        ChannelFactoryInitialize(SIM_DOMAIN, SIM_INTERFACE)
    else:
        if not interface or interface == "lo":
            raise SystemExit("Give the wired interface of the robot with --interface (for example enp98s0)")
        ChannelFactoryInitialize(0, interface)


def upward(quat: np.ndarray) -> np.ndarray:
    """World vertical seen from the body (quat wxyz). Lying on the back it is close to [1, 0, 0]."""
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class StateReader:
    """Keeps the last LowState and torso IMU message, and logs all of them while `logging` is set."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.logging = False
        self.state = None
        self.torso = None
        self.state_log: list[dict] = []
        self.torso_log: list[dict] = []
        self.count = {"state": 0, "torso": 0}

    def start(self) -> None:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowState_
        self._low = ChannelSubscriber("rt/lowstate", LowState_)
        self._low.Init(self._on_state, 10)
        self._imu = ChannelSubscriber("rt/secondary_imu", IMUState_)
        self._imu.Init(self._on_torso, 10)

    @staticmethod
    def _imu_dict(imu) -> dict:
        return {"quat": np.array(imu.quaternion), "gyro": np.array(imu.gyroscope), "accel": np.array(imu.accelerometer)}

    def _on_state(self, msg) -> None:
        now = time.monotonic()
        motors = msg.motor_state[:29]
        sample = {
            "t": now, "tick": msg.tick, "mode_machine": msg.mode_machine, "mode_pr": msg.mode_pr,
            "q": np.array([m.q for m in motors]), "dq": np.array([m.dq for m in motors]),
            "tau": np.array([m.tau_est for m in motors]), "temperature": max(max(m.temperature) for m in motors),
            "buttons": msg.wireless_remote[2] | msg.wireless_remote[3] << 8, **self._imu_dict(msg.imu_state),
        }
        with self.lock:
            self.state = sample
            self.count["state"] += 1
            if self.logging:
                self.state_log.append(sample)

    def _on_torso(self, msg) -> None:
        sample = {"t": time.monotonic(), **self._imu_dict(msg)}
        with self.lock:
            self.torso = sample
            self.count["torso"] += 1
            if self.logging:
                self.torso_log.append(sample)

    def latest(self) -> tuple[dict | None, dict | None]:
        with self.lock:
            return self.state, self.torso

    def wait(self, timeout: float = 5.0) -> tuple[dict, dict]:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            state, torso = self.latest()
            if state is not None and torso is not None:
                return state, torso
            time.sleep(0.02)
        state, torso = self.latest()
        missing = [n for n, v in (("rt/lowstate", state), ("rt/secondary_imu", torso)) if v is None]
        raise SystemExit(f"No message on {' and '.join(missing)} within {timeout:.0f} s")
