# Real-drone notes (bench session 2026-11-16)

What we found on `noducksgiven` and what still has to be fixed. Keep this list
current: every item is a place where the real drone differs from training.

## Out-of-range sensor values: TO FIX / KEEP HANDLED

* **ToF "no target" = 999.** The Duckietown VL53L1X driver publishes `range: 999`
  when nothing is in range (seen on the top ToF facing the ceiling), and its
  `max_range` is 3.6 m. Training encodes "no target" as 4.0 m (input 1.0).
  - Handled in the node: `dd24_policy_core.clean_tof` maps 999, inf, NaN, negative
    and anything beyond the message's `max_range` to 4.0 m; values below 0.04 m are
    clamped to 0.04 m, as in training (tested against the simulator before release).
  - TODO: any other sensor added later must go through the same cleaning; never feed a
    raw driver value to the policy.
  - TODO (training): set the simulated ToF max range to 3.6 m (`TOF_MAX_RANGE_M`) so
    readings 3.6-4.0 m, which the real sensor never produces, aren't trained on.
* **ToF floor 0.05 m.** Sitting on the ground the bottom ToF reads a fixed 0.05.
  Matches training's minimum closely enough; flow is invalid there anyway (< 8 cm).
* **Flow is raw angular flow, not velocity.** `/noducksgiven/optical_flow/raw` is
  `mavros_msgs/OpticalFlowRad` (radians over `integration_time_us`, gyro integrals,
  `quality`, `distance` = -1). The node converts: velocity = (flow - gyro) / dt x
  down-ToF height; `quality` 0 -> invalid. Sign convention assumed from MAVLink;
  **verify on the bench** (DEPLOY.md step 3.3) and record the result here.

* **Top ToF reads ~0.07 m constantly** in the first dry run (drone held by hand):
  likely the drone's own deck in view. If confirmed, re-aim/move it or run the node with
  `-p tof_up:=none`. A blocked top ToF looks like a ceiling 7 cm away: the policy
  commanded minimum thrust 4 cm above the target height.

## Dry-run results with the real policy (iter 713), checked offline with policy.npz

* **Directions are right:** height below target -> more thrust, above -> less; at the
  target the first command is ~0.243 (about hover). Small tilts (5-8 deg) -> rotation
  rates back towards level, roll and pitch. Checked from a fresh history, as at the
  OFFBOARD switch.
* **Dry-run outputs saturate after ~1-2 s and are NOT meaningful then:** the drone is
  held still, so commands never take effect (gyro stays 0, height never changes) and the
  policy's own "previous command" input drifts to its limits. Large held tilts (>= 15 deg
  with zero rotation) are rarer than anything in training and also give odd outputs.
  Judge only the first moment after a change.
* **Built-in offsets:** level and still it asks for pitch rate +0.18 rad/s and a little
  yaw; training drones also spun slowly in yaw (gyro_z mean -0.22 rad/s). Expect a slow
  yaw rotation and possibly a slight forward lean in flight.
* **Thrust is used bang-bang in training** (previous-thrust input std 0.56 on a +-1
  scale): watch for height "pumping" on the first flights.
* My stand-in simulator (outside Isaac) could not reproduce Isaac's 94% with this policy
  (vertical oscillation). Isaac remains the reference; the stand-in difference is still
  unexplained, so the first real hovers must be short with the RC switch ready.

## Training bugs found

* **Accelerometer input is effectively unused.** Isaac's IMU accel had std 19-87 m/s^2
  in the training statistics (spikes, most likely when episodes reset and the drone is
  teleported), so the input normalisation scales real accelerations to ~0.
  FIXED (needs a retrain): the env reports gravity-only acceleration for the first 3
  policy steps of each episode and clips every reading to +-30 m/s^2 (`imu_settle_steps`,
  `accel_clip`); the node applies the same clip (stored in the policy file). The trainer
  logs the accelerometer normalisation spread (`acc_std` in progress.csv, healthy: a
  few m/s^2) and `oscar/check_smoke.py` refuses to launch a long run above 10.

* **Accelerometer scaled by the decimation (why the first real flight failed).**
  Isaac Lab updates sensors lazily by default: the IMU was only recomputed when the env
  read it, once per policy step (4 physics steps), but Isaac Lab v2.2.1 divides the
  velocity change by ONE physics dt. Trained reading = 4 x thrust/m (body z) + 3 g x
  gravity direction, instead of the real specific force (thrust/m along body z only).
  So in training body x/y read ~29 m/s^2 per unit of tilt (a 5 deg roll -> -2.6 m/s^2 on y),
  and vertical acceleration changes were 4x too big. Evidence in `policy.npz` (iter 675):
  accel std x/y 1.03 (a correct IMU gives ~0.08), z 9.6 (just under the old limit of 10).
  The policy uses this as its tilt sensor: at 5 deg tilt it commands ~1.2 rad/s back to
  level with the trained accelerometer and ~0.05 rad/s with a real one. Closed loop
  (`tools/check_accel_closed_loop.py`, same airframe + PX4 rate loop, ideal sensors):
  both exported policies hover 20/20 with the trained accelerometer and crash 0/20 within
  ~3-4 s with a real one. This is also why the stand-in simulator oscillated, and why
  bench dry runs looked fine (a drone held still DOES show gravity on its accelerometer).
  FIXED (needs a retrain; `policy.npz` and `policy_1116_A_s1.npz` must not fly):
  `lazy_sensor_update=False` in the scene config; `check_smoke.py` now stops above 3.
  Before flying a new export, run `python3 tools/check_accel_closed_loop.py deploy deploy/policy.npz`:
  the "real" row must survive too.

## Retrain for the real drone (from the Dec 2-5 flight logs)

Logs: Dec 2 policy flights 6-9 (iter 675, recordings/*.csv + node logs) and the Dec 4-5
OFFBOARD system-ID flights (logs/sysid_*.csv). Two independent failures on Dec 2:
flight 9 (no thrust gain) never got above 19 cm because the policy's max command (0.47)
is below the hover throttle (0.49); flights 7-8 (thrust gain ~1.25) got airborne, tilted
20 deg in 0.5 s and tumbled (4-5 rad/s, 50-60 deg): the accelerometer bug above.
`tools/check_accel_closed_loop.py` reproduces both (never took off 10/10; crash 10/10).

| Measured on DD24 | Was in training | Now |
|---|---|---|
| Hover throttle 0.47-0.50 (8 flights) -> 4.9-5.5 N/motor, k 0.2-0.47 | 10.8 N, thrust centre 0.27 +-0.20 | 5.2 N, centre 0.49 +-0.25, motor spread 0.85-1.10 |
| Accel noise 0.6-1.3 m/s^2 x/y, 0.4-0.8 z in hover; offsets to 0.25-0.5 | 0.05 noise, 0.10 offset | per-episode noise x/y 0.4-1.4, z 0.3-0.9; offset 0.30 |
| IMU gaps median 20-28 ms, p95 43-55 ms | 40-60 Hz, 0-5 % dropped | 33-52 Hz, 0-15 % dropped |
| Down ToF 26-29 Hz; up/front/left/right ToFs 5 Hz (gaps to 450 ms) | all 18-22 Hz | down 24-32 Hz, others 4-6 Hz (separate HeldSensor) |
| Flow 11-15 Hz (7-10 Hz in some logs), gaps to 270 ms | 13-17 Hz, 0-15 % dropped | 8-16 Hz, 0-30 % dropped |
| Flow latency often ~250 ms (team measurement; flow vs IMU rotation lines up at 0.12-0.30 s) | 60-120 ms (buffer capped at 160 ms) | 120-350 ms, buffer 400 ms |
| Flow gyro fields barely follow the IMU (corr <= 0.3) | 5 % leftover rotation | node de-rotates with the IMU gyro (`flow_derotate:=imu`); training leftover 0-30 % |
| PX4 rate tracking 0.5-0.9x setpoint (small inputs) | gains x0.8-1.2 | x0.5-1.3 |
| Every policy flight armed in OFFBOARD on the floor | always spawned 0.3-1.2 m up | 30 % ground starts, motors idle, 1.5 s takeoff grace, PX4 integrators held while landed |
| Exploration noise grew to log_std +2.4 (seed 1) | unbounded | `--max_log_std -0.5` |

Gate before flying any new export (all of them):
`python3 tools/check_accel_closed_loop.py deploy deploy/policy.npz` (defaults = the real
drone: 5.2 N, gain 1.0, accel noise 1.0) and the same with `--start ground`: "real" row
>= 19/20 in both. Policies exported before this change (centre 0.27) cannot hover this
drone at thrust gain 1.0.

## Hardware / setup

* ToFs re-plugged to the Duckietown standard multiplexer channels: bottom CHL0
  (i2c-23), left CHL1 (24), right CHL2 (25), top CHL3 (26), front CHL4 (27).
* The bottom driver's per-robot override `/data/config/node/tof_driver_bottom/noducksgiven.yaml`
  was changed from bus 28 to 23 (backup `.bak` next to it).
* Four extra driver + ROS 2 bridge containers (`driver-tof-{left,right,top,front}`,
  `ros2-tof-*`) were started by hand. TODO: add them to the `duckiedrone.yaml` stack
  (billyan's machine) so a stack update doesn't drop them.
* The battery cable was hanging in front of the bottom ToF (constant 0.05 reading).
  Secure it: in flight it would corrupt height and flow scaling.

## Timing measured on the drone (Pi busy with camera + flow)

| topic | rate | longest gap | trained |
|---|---|---|---|
| `/mavros/imu/data` | 50 Hz | 39 ms | 40-60 Hz, freezes up to 0.05/s |
| bottom ToF | 30 Hz | 49 ms | 18-22 Hz, freezes up to 0.2/s |
| optical flow | 15.6 Hz | 144 ms | 13-17 Hz |
| setpoints to PX4 | not measured yet | | freezes up to 0.05/s |

TODO (training): ToF rate range -> 28-32 Hz; IMU/ToF freeze rates much lower than
assumed (none seen in ~1.5 min each). The flight recorder showed IMU and command-link
freezes cause most simulated crashes, so the real drone should do better than the
93.8% simulated success if the setpoint link is as steady as the IMU.

## Still to check

* Hover throttle (`MPC_THR_HOVER`) vs the policy's 0.27 thrust centre.
* Setpoint link timing PX4-side: PX4 log (.ulg) from a bench run with the node sending.
