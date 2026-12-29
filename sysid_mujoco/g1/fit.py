"""Identify armature, damping and friction of the joints of one G1 limb, and the command delay.

    python sysid_mujoco/g1/fit.py datasets/g1_sim/left_leg_falcon_ground_1.pt --validate datasets/g1_sim/left_leg_falcon_ground_2.pt

The base of the limb follows the motion measured by its IMU. --assume-fixed-base holds it still instead, as the
quadruped pipeline does, for comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
from mujoco import sysid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sysid_mujoco.common import load_torch_dataset, make_shared_joint_attribute_modifier  # noqa: E402
from sysid_mujoco.g1 import model as g1  # noqa: E402

ATTRIBUTES = ("armature", "damping", "frictionloss")
START = {"damping": 0.2, "frictionloss": 0.1}
BOUNDS = {"armature": (1e-3, 0.3), "damping": (0.0, 5.0), "frictionloss": (0.0, 2.0)}  # above it a joint can stick, and the fit has no gradient to leave
DELAY_BOUNDS = (0.0, 0.02)  # [s]
TILT_BOUND = 0.01  # [rad], a 0.1 m/s2 error of the accelerometer; wider, it takes the place of offsets and masses
TORQUE_SCALE_BOUNDS = (0.6, 2.0)
OFFSET_BOUND = 1.0  # [Nm]
DELAY_SAMPLES = 48  # history of the fit model, at g1.FIT_DT: 24 ms


def load(path: Path) -> dict:
    if path.suffix == ".npz":  # collect.py runs in an environment without torch
        with np.load(path) as file:
            data = {key: file[key] for key in file.files}
    else:
        data = load_torch_dataset(path)
    if "mode_machine" in data and int(data["mode_machine"]) != g1.MODEL_MODE:
        raise ValueError(f"{path} is from a robot with mode_machine {data['mode_machine']}, "
                         f"but {g1.MODEL_XML.name} is for mode {g1.MODEL_MODE}")
    data["limb"] = str(data["limb"])
    if [str(n) for n in data["joint_names"]] != g1.JOINT_NAMES:
        raise ValueError(f"{path}: unexpected joint order")
    if not np.allclose(np.diff(data["time"]), 1.0 / g1.RECORD_HZ, atol=1e-5):
        raise ValueError(f"{path} is not sampled at {g1.RECORD_HZ} Hz")
    return data


def initial_state(model, qpos, qvel, desired, samples: int) -> np.ndarray:
    """Full physics state, with the first command already in the delay buffers.

    The buffers are zero by default: the delayed motors would start with a jump towards 0 rad.
    """
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = qpos, qvel
    times = -g1.FIT_DT * np.arange(samples, 0, -1.0)
    for i, value in enumerate(desired):
        mujoco.mj_initCtrlHistory(model, data, len(g1.BASE_JOINTS) + i, times, np.full(samples, value))
    state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return state


def make_sequence(path: Path, data: dict, fixed_base: bool, delay: float | None, torque_scale: float | None = None):
    """The limb model on its base, and the recording as a sysid sequence."""
    limb, base, columns = data["limb"], g1.base_of(data["limb"]), g1.joint_columns(data["limb"])
    quat, q, qd, command = g1.base_motion(data[f"{base}_quat"], data[f"{base}_gyro"], data[f"{base}_accel"])
    if fixed_base:
        q, qd, command = np.zeros_like(q), np.zeros_like(qd), np.zeros_like(command)
    scale = torque_scale or 1.0
    # the history is part of the state, which the fit stores at every step: with 24 ms of it a fit takes 8 GB
    samples = DELAY_SAMPLES if delay is None else int(np.ceil(delay / g1.FIT_DT)) + 2
    spec = g1.limb_spec(limb, quat, data["kp"][columns] / scale, data["kd"][columns] / scale, samples)
    if delay is not None:
        for name in g1.LIMBS[limb]:
            spec.actuator(name).delay = delay
    model = spec.compile()
    state = initial_state(model, np.concatenate([q[0], data["dof_pos"][0, columns]]),
                          np.concatenate([qd[0], data["dof_vel"][0, columns]]), data["des_dof_pos"][0, columns], samples)
    measured = sysid.TimeSeries.from_names(data["time"], data["dof_pos"][:, columns], model)
    # finer steps than the recording: the base moves smoothly, the motor commands are held between two messages
    fine = np.arange((len(command) - 1) * g1.FIT_SUBSTEPS + 1) * g1.FIT_DT
    base_fine = np.stack([np.interp(fine, data["time"], c) for c in command.T], axis=1)
    desired_fine = np.repeat(data["des_dof_pos"][:, columns], g1.FIT_SUBSTEPS, axis=0)[:len(fine)]
    control = sysid.TimeSeries(fine, np.hstack([base_fine, desired_fine]))
    return sysid.ModelSequences(f"{path.stem}", spec, path.stem, state, control, measured)


def residual(params, predicted, measured, model, return_pred_all, **kwargs):
    # sensors are computed before the step but stamped after it (see sysid_mujoco/my_fit.py)
    predicted = sysid.TimeSeries(predicted.times - model.opt.timestep, predicted.data, predicted.signal_mapping)
    measured = sysid.apply_delayed_ts_window(measured, predicted, 0.0, 0.0)
    predicted = predicted.resample(measured.times)
    scale = np.std(measured.data, axis=0) * np.sqrt(measured.data.shape[0])
    return (predicted.data - measured.data) / scale, predicted, measured


def make_parameters(names: list[str], delay: float | None = None, torque_scale: float | None = None):
    params = sysid.ParameterDict()
    for name in names:
        for attribute in ATTRIBUTES:
            start = START.get(attribute, g1.ARMATURE_GUESS[g1.joint_type(name)])
            params.add(sysid.Parameter(f"{name}_{attribute}", start, *BOUNDS[attribute],
                                       modifier=make_shared_joint_attribute_modifier((name,), attribute)))

    def set_delay(spec, param):
        for actuator in spec.actuators:
            if actuator.name in names:  # not the actuators that move the base
                actuator.delay = float(param.value[0])

    # Constant torque of each motor. On the real robot it is the same in Nm with different gains, so it is not an
    # encoder error, which would grow with kp.
    def offset_setter(name):
        def set_offset(spec, param):
            spec.actuator(name).biasprm[0] = float(param.value[0])
        return set_offset

    for name in names:
        params.add(sysid.Parameter(f"{name}_offset", 0.0, -OFFSET_BOUND, OFFSET_BOUND, modifier=offset_setter(name)))

    if delay is None:
        params.add(sysid.Parameter("delay", 0.005, *DELAY_BOUNDS, modifier=set_delay))

    # Commanded (and reported) torque over the torque that the link masses explain. The joint positions cannot tell a
    # wrong torque constant from link masses that are all wrong by the same factor; the weight of the robot can.
    def set_torque_scale(spec, param):
        for actuator in spec.actuators:
            if actuator.name in names:
                kp, kd = np.asarray(actuator.userdata)[:2] / float(param.value[0])
                actuator.gainprm[0] = kp
                actuator.biasprm[1], actuator.biasprm[2] = -kp, -kd

    if torque_scale is None:
        params.add(sysid.Parameter("torque_scale", 1.0, *TORQUE_SCALE_BOUNDS, modifier=set_torque_scale))

    # The limb feels the specific force measured by the accelerometer: an error of the orientation estimate cancels out
    # (2 deg on the torso of the real robot), a constant error of the accelerometer does not. Correct the direction
    # of gravity (world x and y) for it.
    def set_gravity(spec, param):
        x, y = param.value
        spec.option.gravity = np.linalg.norm(g1.GRAVITY) * np.array([x, y, -np.sqrt(1 - x**2 - y**2)])

    params.add(sysid.Parameter("gravity_tilt", [0.0, 0.0], [-TILT_BOUND] * 2, [TILT_BOUND] * 2, modifier=set_gravity))
    return params


def rmse(residual_fn, params, names):
    """Joint RMSE [rad] over all the sequences."""
    _, predictions, records = residual_fn(params.as_vector(), params, return_pred_all=True)
    error = np.concatenate([p[0].data - r[0].data for p, r in zip(predictions, records, strict=True)])
    return dict(zip(names, np.sqrt(np.mean(error**2, axis=0)).tolist(), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="+", type=Path)
    parser.add_argument("--validate", nargs="+", type=Path, default=[], help="held-out recordings")
    parser.add_argument("--assume-fixed-base", action="store_true")
    parser.add_argument("--delay", type=float, default=None,
                        help="known command delay [s], not fitted; it is hard to tell apart from armature and damping")
    parser.add_argument("--torque-scale", type=float, default=None,
                        help="known ratio between the commanded torque and the real one, not fitted")
    parser.add_argument("--max-iters", type=int, default=30)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if {p.resolve() for p in args.dataset} & {p.resolve() for p in args.validate}:
        parser.error("a validation recording is also used for the fit")
    recordings = {path: load(path) for path in (*args.dataset, *args.validate)}
    limbs = {data["limb"] for data in recordings.values()}
    if len(limbs) != 1:
        parser.error(f"all the recordings must move the same limb, got {sorted(limbs)}")
    limb = limbs.pop()
    gains = {str(data["gains"]) for data in recordings.values() if "gains" in data}
    if len({tuple(np.r_[recordings[p]["kp"], recordings[p]["kd"]].round(3)) for p in args.dataset}) > 1:
        print("NOTE: the recordings used for the fit have different gains")
    names = g1.LIMBS[limb]

    def residual_of(paths):
        return sysid.build_residual_fn(
            models_sequences=[make_sequence(p, recordings[p], args.assume_fixed_base, args.delay, args.torque_scale)
                              for p in paths],
            modify_residual=residual, resample_true=False)

    params = make_parameters(names, args.delay, args.torque_scale)
    fit_fn = residual_of(args.dataset)
    start = time.time()
    fitted, result = sysid.optimize(initial_params=params, residual_fn=fit_fn, optimizer="mujoco",
                                    max_iters=args.max_iters, x_scale="jac", verbose=False)
    values = {}
    for key in fitted.keys():
        vector = np.asarray(fitted[key].value, dtype=float).reshape(-1)
        values.update({key if vector.size == 1 else f"{key}_{'xy'[i]}": float(v) for i, v in enumerate(vector)})
    trace = result.extras.get("objective", []) if hasattr(result, "extras") else []
    if len(trace) >= args.max_iters:
        print(f"WARNING: stopped after {args.max_iters} iterations, before converging")
    # uncertainty from the residual and the Jacobian (white noise assumption: optimistic)
    jac, res = np.asarray(result.jac), np.concatenate([np.ravel(r) for r in fit_fn(fitted.as_vector(), fitted)[0]])
    sigma = np.sqrt(np.diag(np.linalg.pinv(jac.T @ jac)) * (res @ res) / max(len(res) - len(values), 1))
    std = dict(zip(values, sigma.tolist(), strict=True))

    report = {
        "limb": limb, "gains": sorted(gains), "base": "fixed" if args.assume_fixed_base else "imu", "seconds": round(time.time() - start, 1),
        "fit": [str(p) for p in args.dataset], "validation": [str(p) for p in args.validate],
        "parameters": values, "std": std, "rmse_fit": rmse(fit_fn, fitted, names),
    }
    if args.delay is not None:
        values["delay"] = args.delay
    if args.torque_scale is not None:
        values["torque_scale"] = args.torque_scale
    if args.validate:
        report["rmse_validation"] = rmse(residual_of(args.validate), fitted, names)

    truth = recordings[args.dataset[0]].get("sim_truth")
    truth = truth.item() if truth is not None else None
    print(f"\n{limb}, base from {'nothing (assumed fixed)' if args.assume_fixed_base else 'IMU'}, {report['seconds']} s")
    offsets = [values[f"{name}_offset"] for name in names]
    header = "".join(f"{a:>12}{'(true)' if truth else '(std)':>9}" for a in ATTRIBUTES)
    print(f"{'joint':<28}{header}{'offset Nm':>11}{'fit mrad':>10}{'val mrad':>10}")
    for name, offset in zip(names, offsets, strict=True):
        row = f"{name:<28}"
        for attribute in ATTRIBUTES:
            key = f"{name}_{attribute}"
            other = truth[attribute][g1.JOINT_NAMES.index(name)] if truth else std[key]
            row += f"{values[key]:>12.4f}{other:>9.4f}"
        row += f"{offset:>11.3f}{1e3 * report['rmse_fit'][name]:>10.2f}"
        row += f"{1e3 * report['rmse_validation'][name]:>10.2f}" if args.validate else ""
        print(row)
    for name in names:
        at_bound = [a for a in ATTRIBUTES if min(abs(values[f"{name}_{a}"] - b) for b in BOUNDS[a]) < 1e-5]
        if at_bound:
            print(f"WARNING: {name}: {', '.join(at_bound)} on a bound, not identified")
        if report["rmse_fit"][name] > 3 * np.median(list(report["rmse_fit"].values())) and report["rmse_fit"][name] > 2e-3:
            print(f"WARNING: {name}: error much larger than the other joints, do not trust this fit")
    print(f"delay {1e3 * values['delay']:.2f} ms" + (f" (true {1e3 * truth['delay']:.2f})" if truth else "")
          + f", torque scale {values['torque_scale']:.3f}" + (f" (true {truth.get('torque_scale', 1.0):.3f})" if truth else "")
          + f", gravity tilt {1e3 * values['gravity_tilt_x']:.1f} {1e3 * values['gravity_tilt_y']:.1f} mrad")
    if truth:
        report["sim_truth"] = {f"{n}_{a}": truth[a][g1.JOINT_NAMES.index(n)] for n in names for a in ATTRIBUTES}
        report["sim_truth"]["delay"] = truth["delay"]

    output = args.output or g1.REPO_ROOT / "sysid_mujoco/results/g1" / (
        f"{limb}_{'-'.join(sorted(gains)) or 'unknown'}_{report['base']}_{datetime.now():%Y%m%d_%H%M%S}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
