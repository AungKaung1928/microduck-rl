# Issues to open on GitHub

One block per issue: title, then body. This list was written on 2026-09-22, before steps 3 to 5 were run.
Done since then, with the results in [DETAILS.md](DETAILS.md):

- the v2 `joint_vel` weight, set from the measured share: −4.2e-2
- the v2 PD baseline: 175.2 ± 3.1 over 20 seeds
- step 3: 50M steps under reward v2, three training seeds
- step 4: the domain randomisation run and the gap table, first of two chunks (25M steps)

Open:

---

**Step 4: the second chunk of the domain randomisation run**

The DR policy has 25M steps, so every step 4 comparison uses the chunk-1 policy of step 3. The second 25M steps,
and more than one training seed, were not run.

---

**Action-scale sweep (0.2 / 0.35 / 0.5)**

Not run. `ppo.py --action-scale` exists; every result uses 0.35.

---

**Sensor noise is applied by the environment, not by MuJoCo**

MuJoCo 3.12 has no `mjENBL_SENSORNOISE` flag. `env.py` now reads
`model.sensor_noise` and adds Gaussian noise to the gyro and orientation
reads itself when `sensor_noise=True`. Verify the magnitudes against a real
IMU trace once the physical robot exists (see the step-6 issue), because
0.005 rad/s is upstream's declared value, not a measurement of a specific
unit.

---

**Walking gait is out of scope**

400M steps is about 25 to 30 h at the mean rate of the three step 3 runs
(3,700 to 4,512 env-steps/s). Stand-and-recover is
the deliverable; the gait stays out unless the recover result lands with
budget to spare. This issue exists so nobody reads "steps 3-5 done" as
"walks".

---

**Step 6: the physical robot**

The endpoint of the project is running the exported policy on a real
Microduck. Not ordered, no date. When it opens: ONNX Runtime on the onboard
computer, first rollouts held above the bench, torque and episode length
capped, and a re-measurement of `sensor_noise` and the servo class from the
actual unit.
