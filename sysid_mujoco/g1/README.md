# Unitree G1, lying on its back

One limb moves at a time, the others are held. The pelvis and the torso are not fixed: the fit simulates the limb
on a base that follows the IMU of the body it hangs from (pelvis for legs, torso for arms).

```bash
python sysid_mujoco/g1/simulate.py --limb left_leg --seed 1 [--view | --check]
python sysid_mujoco/g1/simulate.py --limb left_leg --seed 2
python sysid_mujoco/g1/fit.py datasets/g1_sim/left_leg_falcon_ground_1.pt --validate datasets/g1_sim/left_leg_falcon_ground_2.pt --delay 0.003
```

Poses, gains and speeds are in `model.py`. `simulate.py` and `collect.py` take `--gains falcon` (default) or
`--gains beyondmimic`; the gains are stored in the recording and in its name, and the fit reads them from there.
Validating a fit on a recording with the other gains tells whether the parameters hold beyond their own gains.

## On the robot

These scripts need [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python), which is not in the
pixi environments of this repository; the fit does not (`pixi shell -e humble` or `lyrical`).

```bash
python sysid_mujoco/g1/read_state.py --interface enp98s0                          # read only: mode_machine, IMUs
python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --preview              # no connection
python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --interface enp98s0 --rehearse   # MOVES, 3x slower
python sysid_mujoco/g1/collect.py --limb left_arm --seed 1 --interface enp98s0              # MOVES, records
```

- Put the robot on its back, arms and legs slightly spread, on something soft; nobody within reach.
- Have the remote at hand: L2+B is the only stop that does not need the computer and the cable.
- `collect.py` stops by itself (damping) on stale states, late commands, high speed, tracking error, motor
  temperature or a body rotation above 20 deg; and on Enter or any button of the remote.
- After a stop a raised leg comes down in damping and the foot can hit the ground at about 1.3 m/s (simulation).
- Run nothing else heavy on the computer: a delay above 20 ms in the command loop stops the motion.
- Start with an arm. Record several seeds and keep at least one for `--validate`.

`sim_robot.py` is a simulated G1 with the same messages, on loopback only: run it in a terminal and add `--sim`
instead of `--interface`.

## Checked in simulation (2026-12-28)

The joint parameters of the simulated robot are known, the IMU has noise and constant errors, link masses are exact.

- With the IMU base, wrists, elbows, knees and ankles are recovered well. Hip armatures stay uncertain (up to
  70% off): they are small compared to the inertia of the leg.
- `--assume-fixed-base`, as for the quadrupeds, gives hip and shoulder roll armatures 7-11 times too high.
- The delay trades off against armature and damping: fitted together with them it can end far off (0.4 ms instead
  of 3 ms on the left leg). Measure it on the robot and pass `--delay`.
- With the FALCON gains (2026-12-29) wrists, knees and ankles are within a few percent, shoulders and elbows within
  30%. BeyondMimic is similar, up to 60% on the shoulder roll and 80% on the hips: being softer, the raised limb sags
  up to 0.66 rad at hip and shoulder pitch.
- The fit starts from the published motor armatures: from a generic guess the soft FALCON ankles could end in a wrong
  solution. It warns when a parameter is on a bound or a joint fits much worse than the others.
- Legs: keep `--speed` at 0.35. At 0.5 the pelvis rocks up to 20 deg and the foot reaches the floor.

## Results on the real robot (2026-12-30)

G1 with `mode_machine` 5 and rubber hands, lying on a yoga mat. Two excitation seeds per limb with the FALCON gains,
and two per arm with the BeyondMimic gains at `--speed 0.3` (at full speed the shoulder gets close to the limit of the
tracking error; with these gains a leg touches the floor or tips the pelvis in simulation, so the legs were not recorded).

Mean joint RMSE [mrad] on seed 2, with parameters fitted on seed 1:

| | stock model | MuJoCo fit | Isaac Lab fit |
|:--|--:|--:|--:|
| left arm, FALCON | 32.2 | 9.7 | 9.8 |
| right arm, FALCON | 29.9 | 10.2 | 10.2 |
| left arm, BeyondMimic | 45.8 | 16.2 | 15.9 |
| right arm, BeyondMimic | 42.2 | 14.4 | 13.9 |
| left leg, FALCON | 23.3 | 9.6 | 9.3 |
| right hip and knee, FALCON | 20.5 | 6.1 | 6.0 |

The stock model has the published armatures, no friction and the measured delay. The values in `robot_model/g1` are
fitted on both seeds, so they have no held-out recording of their own. The Isaac Lab fits use motor offsets averaged
over the MuJoCo fits of both seeds, and torque scale and delay come from all the recordings, so seed 2 is not
completely independent.

- **Torque scale 1.3.** The torque computed from the commands (and reported by the motors) is 1.3 times the one that the
  model needs, on nearly every loaded joint and with both gains. Without `torque_scale` the fit gives shoulder armatures
  of 0.12. Links that are all 30% heavier would give the same motion, but the robot would weigh 43 kg instead of the 35 kg
  of the manual (the model: 33.3 kg).
- **Delay 3.3 ms**, from the lag between the commands and the measured torques. Pass it with `--delay`.
- **Offset.** Most motors have a constant torque, about 0.15 Nm on the arms, equal in Nm with both gains.
- **Friction** is repeatable between seeds, mostly within 20%. **Armature** repeats only on some joints and the fitted
  **damping** is about zero: with the published armatures the held-out error is the same.
- **Right ankle.** It sticks (3.5 Nm against 1.5 Nm of the left one) and releases suddenly: not usable.
- The largest errors left are the shoulders with the soft gains and the wrist roll: joints that stick and release are not
  described well by a constant friction.

```bash
python sysid_mujoco/g1/fit.py --delay 0.0033 datasets/g1/left_arm_{falcon,beyondmimic}_real_1_1.npz \
    --validate datasets/g1/left_arm_{falcon,beyondmimic}_real_2_1.npz
python sysid_mujoco/g1/fit.py --delay 0.0033 --torque-scale 1.3 datasets/g1/left_leg_falcon_real_1_1.npz
python sysid_mujoco/g1/export_model.py --mujoco FIT.json ...                       # writes robot_model/g1/g1.xml
```

The recordings of `collect.py` (16 MB each) are not in the repository; the ones converted for Isaac Lab are, in
`datasets/g1/isaaclab`.

## Isaac Lab

The base of the other robots is fixed, here it moved: `sysid_isaaclab/tasks/g1_pace_env_cfg.py` keeps it fixed and
applies to each link the force it feels because of the measured motion of the base, gravity included. In MuJoCo this
gives the same joint motion as a moving base within 0.5 mrad. Torque scale, delay and offsets are the ones found above;
armature, damping and friction are identified. With the same parameters Isaac Lab and MuJoCo give the same errors.

```bash
python sysid_isaaclab/g1_dataset.py datasets/g1/left_arm_*.npz --offsets FIT.json   # for new recordings
python sysid_isaaclab/my_fit.py --task IsaacLab-Pace-g1-LeftArm --num_envs 256      # RightArm, LeftLeg, RightLeg
python sysid_isaaclab/my_fit.py --task IsaacLab-Pace-g1-LeftArm --num_envs 256 \
    --init-params mean_049.pt --sigma 0.1 --max-iterations 60                       # 50 iterations are not enough
python sysid_isaaclab/g1_replay.py --dataset datasets/g1/isaaclab/left_arm_falcon_real_2_1.pt --params mean_059.pt
```

## Not covered

- Only `mode_machine` 5 (`g1_29dof_rev_1_0`). Wrong link masses go into the parameters.
- Waist, link masses, soft ground, and the parallel linkage of ankles and waist (modelled as serial joints).
