# Unitree G1, 29 joints

- `g1.xml`, `scene_empty.xml`, `scene_flat.xml`: model with the values identified in MuJoCo.
- `g1_original.xml` and `meshes`: unmodified files from
  [unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description), commit
  `aba18f45d1bc4398b9e78293c63f4e2e6c520b71` (`g1_29dof_rev_1_0.xml`, for `mode_machine` 5), under the license in
  `LICENSE`. Other values of `mode_machine` have other link masses and gear ratios.
- `generated_usd`: `g1.xml` converted with MuJoCo USD Converter 0.11, without the attribute `newton:jointsAddMobility`,
  which Isaac Lab 3.0 cannot move when it fixes the base.
- `isaaclab_identified_parameters.py`: values identified in Isaac Lab.

How they were identified, and the errors on recordings not used for the fit: [sysid_mujoco/g1](../../sysid_mujoco/g1).

## Before using the values

- **Torque scale.** The real joints give about 1.3 times less torque than commanded: in simulation divide the kp and kd
  sent to the robot by 1.3.
- **Delay.** 3.3 ms from the command to the measured effect on the motor.
- **Not identified:** the waist, and the armature of both hip pitch joints and of the left shoulder roll in `g1.xml`
  (values published by [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking)). In general armatures and
  damping are weakly identified; friction and torque scale are repeatable.
- **Right ankle.** It sticks on our robot, so it has the values of the left one.
