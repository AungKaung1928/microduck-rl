# microduck-rl: full write-up

The short version is the [README](../README.md). Every number here is checked against `runs/*.json` by `test_readme.py`.

## At a glance

Five steps, each gated by a measurement. Node text is the measured result; every number is reproduced in the folded sections below.

```mermaid
flowchart LR
    S1["Step 1 — feasibility gate<br/>28,749 env-steps/s burst, 8 processes (gate 5,000: PASS, 5.7x)<br/>sustained budget ~13,300; with the policy in the loop 3,139–3,875"]
    S2["Step 2 — environment contract<br/>48-dim obs (sensors the robot has), 14-dim action, 50 Hz, 250-step episodes<br/>PD baseline 108.7 ± 2.9 (reward v1), topples in 0.79 s"]
    S3["Step 3 — reward v2 + PPO, 50M steps<br/>return 344.8 ± 2.9 vs PD 175.8 ± 0.2 of 500<br/>survival 0.73 vs 0.47; KL stop cut mean KL 0.53 → 0.032"]
    S4["Step 4 — domain randomisation, 25M vs 25M<br/>NEGATIVE: upright 0.28 vs 0.47 on groundcontact<br/>rollers 147.3 vs 373.6 return; backlash +3.2 vs −15.2"]
    S5["Step 5 — ONNX export<br/>max torch–onnx diff 2.4e-06 over 1,000 rollout obs<br/>p50 / p99 0.010 / 0.033 ms, 0.2% of the 20 ms period"]
    S1 --> S2 --> S3 --> S4
    S3 --> S5
```

The baseline the policy has to beat. The shipped PD controller holding the STAND keyframe on `groundcontact` (5 s filmstrip): it holds for 0.79 s, topples, and settles face-down at 4.30 s.

![hold drop](../out/drop_groundcontact_hold.png)

### Results

| method | metric | value | condition |
|---|---|---|---|
| PD hold-pose, reward v2 | return (of 500) | 175.8 ± 0.2 | `groundcontact`, 100 episodes × 5 seeds, pushes 0.15–0.45 m/s |
| PPO v2, 25M steps (chunk 1) | return | 332.6 ± 5.1 | same seeds; survival 0.74, upright 0.47 ± 0.02 |
| PPO v2, 50M steps (`--target-kl 0.02` in chunk 2) | return | 344.8 ± 2.9 | same seeds; survival 0.73, upright 0.50 ± 0.01, median trunk 5.9 cm |
| PPO v2 seeds 1, 2 (same Python env) | return | 357.3 ± 7.6 / 342.2 ± 5.1 | same protocol; 3-seed mean 348.1 ± 8.1, survival 0.87 ± 0.14 |
| Upright 2 s after a push, PPO seeds 0 / 1 / 2 | pushes held | 17 % / 17 % / 15 % | 124 of 713 / 125 of 723 / 106 of 704; PD 0 of 57; none came back after leaving the upright band |
| nominal 25M → `groundcontact_backlash` | return / upright gap | −15.2 / −0.09 | held-out physics, survival 0.74 → 0.56 |
| nominal 25M → `rollers` | return / upright gap | +41.1 / +0.26 | held-out physics, 373.6 ± 11.6 |
| DR 25M → `groundcontact` | return, upright | 312.2 ± 5.7, 0.28 ± 0.01 | training model; survival 1.00 but median trunk 9.1 cm (crouch) |
| DR 25M → `groundcontact_backlash` | return / upright gap | +3.2 / −0.04 | held-out physics |
| DR 25M → `rollers` | return / upright gap | −164.9 / −0.15 | held-out physics, 147.3 ± 2.3 |
| ONNX vs torch | max abs difference | 2.4e-06 | 1,000 rollout observations, normaliser folded into the graph |
| ONNX Runtime | p50 / p99 latency | 0.010 / 0.033 ms | 1 intra-op thread, batch 1; torch eager 0.026 / 0.128 ms |
| ONNX Runtime from C++ | p50, 5 runs | 0.0063–0.0064 ms vs Python 0.0088 ms | same ORT 1.30.0 library, same 1,000 obs, outputs bit-identical; on battery |
| CPU physics, `walk`, 8 processes | env-steps/s | 28,749 burst, ~19,400 after 4 min | 20 s windows; 55% scaling efficiency |
| training loop, 8 workers | env-steps/s | 3,875 → 3,139 (chunk 1) | 2.4 h per 25M steps; 50M = 4.4 h |

### Key points

- **PPO doubles the PD baseline on the same seeds.** 344.8 ± 2.9 against 175.8 ± 0.2 return of 500 at 50M steps, survival 0.73 against 0.47, and 629 pushes landing on an already-fallen robot against 1,443; chunk 2 raised every seed (+8.6 to +16.0) after a `--target-kl 0.02` stop brought the mean approximate KL from 0.53 to 0.032 and the clip fraction from 0.66 to 0.28.
- **Domain randomisation made the policy worse.** At 25M steps against 25M, the DR policy is upright 0.28 of steps against the nominal 0.47 on the training model, scores 147.3 against 373.6 on `rollers`, and holds a 9 cm crouch that never counts as a fall; the one gain is backlash insensitivity, +3.2 return against the nominal −15.2.
- **Getting up after a fall is not demonstrated.** The 50M policy is still upright 2 s after 124 of 713 pushes that hit it standing (17 %; PD 0 of 57); after 589 it left the upright band, and it came back after none of them. Until 2026-12-23 this line gave a recovery of 0.99–1.00, from a rule that counted being upright at the push itself. Half of all steps are spent outside the upright band, at a median trunk height of 5.9 cm against 12 cm standing.
- **The throughput figure was wrong five times.** 28,749 → 18,400 → 8,000 → 13,300 → ~3,300 env-steps/s once the policy was in the loop, so 50M steps took 4.4 h rather than the budgeted 1.0 h; the host power state alone moved the burst number by 40%, and WSL2 cannot read it.
- **The exported policy costs 0.2% of the control period.** ONNX agrees with torch to 2.4e-06 over 1,000 rollout observations with the normaliser inside the graph, and runs 0.010 / 0.033 ms p50 / p99 on one thread against a 20 ms control step.

<details><summary><b>Background, scope, step list, and what is not proven</b></summary>

The reason this project exists in this form: upstream trains the duck with
mjlab on MuJoCo Warp, which requires CUDA. There is no GPU on this machine and
no hardware to buy. So the whole thing runs the same MJCF in plain CPU MuJoCo,
parallel across processes, inside an 8-of-14-thread budget on a laptop that
has other work to do.

**Steps 1 and 2 are measured. Step 3 has run its full 50M steps (344.8 against the PD baseline's 175.8), step 4 its first 25M-step chunk, and step 5 is measured on step 3's chunk-1 policy.**
Step 1 is the feasibility gate: is this machine fast enough to train a policy
at all. Step 2 is the environment contract — what the policy sees, what it
emits, when an episode ends — and the baseline it has to beat. Step 3 is PPO
against that baseline, step 4 domain randomisation evaluated on held-out
physics, step 5 ONNX export. Step 3 has run both 25M-step chunks, step 4 the
first of its two, and step 5 is measured on step 3's chunk-1 policy. Step 4's answer is
that randomisation, as run here, made the policy worse at standing (see *Step 4 results*).

Step 1's throughput numbers were re-measured on 2026-09-10 and came back 40%
higher across 8 processes. The original table had been taken on a machine in a
reduced-power state that is not visible from inside WSL. Both tables are kept
below, because the difference between them is the useful part.

## Scope, now that the gate has been measured

- **In:** stand under pushes (getting back up was planned too; no policy does it), on `groundcontact`, ~50M env steps.
  **1.0 h** at the measured rate. One comfortable sitting, checkpointed
  anyway.
- **In:** domain randomisation over the four measured actuator classes,
  evaluated on `walk_backlash` as held-out physics.
- **In at this point, never run, now out of scope:** a walking gait, 400M steps. **8.4 h,
  five chunks** of ≤2 h, against the 36 h that had put it out of reach. The
  estimate moved four times while the scope conclusion never did, which is the
  only reason the moving was tolerable.
- **Out:** anything requiring mjlab, MuJoCo Warp, or a GPU.

## Steps

1. **Feasibility gate — done.** Asset fetch, model inspection, CPU throughput,
   drop tests. This README.
2. **Environment contract — done.** 48-dim observation, 14-dim action, 50 Hz,
   fixed-length episodes with seeded pushes, hand-written multiprocess vector
   env, 27 contract tests.
3. **PPO — measured, 50M steps in two chunks.** Vectorised PPO from
   [ppo-from-scratch](https://github.com/AungKaung1928/ppo-from-scratch) with a
   running observation normaliser, truncation bootstrap and chunked checkpoints,
   against the PD hold-pose baseline under a re-decided reward (below).
   Metric: recovery rate under randomised pushes, 100 episodes x 5 seeds.
4. **Domain randomisation — chunk 1 measured; it did not help.** Ranges from the four
   measured servo fits; evaluated on `groundcontact_backlash` and `rollers`,
   not `walk_backlash` (see step 4 for why the plan changed). Report the gap.
5. **ONNX export — measured on the chunk-1 policy.** Normaliser folded into the
   graph, verified against PyTorch on rollout observations, 1-thread p50/p99.

## What steps 1 and 2 do not prove

- Nothing here trains anything. Throughput is measured with random actions
  around STAND. A real PPO loop adds policy forward passes, advantage
  computation and optimiser steps on top, so the measured rate is an upper
  bound on the rollout half only, not on training.
- **The 13,300 env-steps/s budget figure was the rollout physics, not the
  training loop.** It is a directly measured sustained 8-process
  `groundcontact` rate times a single-core wrapper cost. Step 3 measured the
  loop itself at roughly a quarter of that; the bullet below has the chain.
- **Neither sustained run reached a steady state.** `walk` was still falling
  −1.0% per window after twelve; `groundcontact` bottomed out at window 11 and
  was still climbing +0.6% after eighteen. The 9% plateau band on the latter
  is the honest uncertainty on the budget rate, and `--windows 30` is what
  would close it.
- **This README's throughput figure has been wrong five times: 28,749,
  18,400, 8,000, 13,300, and now about 3,300 with a policy in the loop.**
  Three corrections downward from unmeasured optimism, one upward from
  stacking two derates on the same effect, and a fifth downward when step 3
  finally ran the thing itself: `ppo.py` reports 3,000–3,750 env-steps/s
  (see *Step 3 results*). The 13,300 was bare physics × a wrapper factor; the
  eight pipe round trips per step and the policy forward pass were never in
  the composition. [mujoco-vecenv-cpp](https://github.com/AungKaung1928/mujoco-vecenv-cpp)
  measured the same env from the other side and put the Python vector env at
  about 6,400 env-steps/s under random actions at 8 processes; its rerun of
  step 3 on its C++ env took 3.1 h for 50M steps against 4.4 h here. Treat any
  number here as provisional until a script in this repo reproduces it on the
  workload it is quoted for, and note that the conservative direction was
  wrong too — a safety factor applied to a number that already contains it is
  not caution, it is an error.
- The 0.79 s fall time is one deterministic rollout from one keyframe. It is a
  baseline to beat, not a distribution. The 108.7 ± 2.9 return is the
  distributional version of it, over 20 seeds, and that is the number step 3
  should be compared against.
- The reward weights are chosen, not tuned, and now also measured. They are a
  starting point and the first thing to suspect if step 3 learns something
  strange.
- The environment is not validated by a policy learning in it. Twenty-seven
  contract tests say it does what it claims, and a review against the consumer
  found five things the tests did not. Neither can say the task is learnable.
  That is what step 3 is for.
- The reward has still never had anything optimise against it. Three of its
  four penalties are measurably inert and the fallen region is nearly flat;
  both are written up above rather than quietly retuned, because changing
  either invalidates the 108.7 baseline they would be measured against.
- No observation noise, no domain randomisation, no actuator variation. The
  environment runs one nominal physics model. Step 4 adds the spread.
- Earlier revisions of this README described every rate as measured against a
  background process taking about 9% of one core. That figure came from
  `ps -o pcpu`, which reports CPU time averaged over a process's entire
  lifetime — a long-lived interactive process that was busy an hour ago and is
  idle now still reads several percent there. `bench.py` now samples
  `/proc/<pid>/stat` twice a fraction of a second apart and reports the rate
  *now*, in percent of one core, warning only above 20% of a core. The
  certified sweep raised no warning under the corrected check.
- Every policy here comes from one training seed, except step 3's final run. It was
  repeated on this repo's Python env with seeds 1 and 2, for the comparison in
  [mujoco-vecenv-cpp](https://github.com/AungKaung1928/mujoco-vecenv-cpp) (`runs/ppo_v2_s1.pt`, `runs/ppo_v2_s2.pt`, same protocol in
  12.5M-step invocations). They score 357.3 ± 7.6 and 342.2 ± 5.1 with survival
  0.999 and 0.895, so the 0.73 survival above is the low draw of three
  (mean 348.1 ± 8.1, survival 0.87 ± 0.14). Step 3 ran its full 50M steps;
  step 4 has one chunk of two, and step 4's gap table and step 5 are measured on
  step 3's chunk-1 policy so that they compare like with like. Step 4 found that
  randomisation made this policy worse at standing; that is a finding about one
  seed, half the schedule and one reward, not about domain randomisation in
  general. The gap table would move if the DR run's second chunk ran.
- Run-to-run spread on the certified sweep is about 1% at 8 processes, from
  two runs seven minutes apart. That is not enough samples to call it a
  distribution, and it says nothing about spread across days, where the host
  power state is the dominant term and has already moved these numbers by 40%.
  Two significant figures is still all any of this supports.

</details>

<details><summary><b>Step 1 — CPU throughput gate: scaling, power state, sustained rate, budget</b></summary>

## Step 1 — can this box simulate the duck fast enough?

One **env step** is one 50 Hz control decision, which is 10 physics steps at the
model's 500 Hz timestep. RL budgets are quoted in env steps, so the gate is
written in them. The gate was set before measuring: **below 5,000 env-steps/s at
8 processes, walking leaves the scope and the project becomes stand-only.**

MuJoCo's step for a 16-body model is single-threaded and small enough to stay in
cache, so parallelism has to come from processes. Every worker runs with
`OMP_NUM_THREADS=1`, set before MuJoCo loads, or the workers spawn thread pools
and fight each other.

### Scaling, `walk` variant, 20 s per configuration

| processes | env-steps/s | per process | speedup | efficiency |
|---|---|---|---|---|
| 1 | 6,521 | 6,521 | 1.00x | 100% |
| 2 | 12,555 | 6,278 | 1.93x | 96% |
| 4 | 21,424 | 5,356 | 3.29x | 82% |
| 8 | 28,749 | 3,594 | 4.41x | 55% |

**Every row here is a 20-second burst.** The sweep pauses between
configurations to re-measure its single-process reference, and the package
cools in those pauses. Held for four minutes the 8-process row falls to 19,356
and the speedup to 2.97x — see *What a training run gets is not 28,749*. Use
this table for scaling behaviour, never for a training budget.

**Gate: PASS, 5.7x over.** The single-process reference window between
configurations held to within 6% across the whole sweep, so the four rows were
measured on the same machine as each other. `runs/bench_main.json`.

The sweep was run twice, seven minutes apart, and the 8-process row came back
28,960 and 28,749 — 0.7% apart. `runs/bench_main2.json` is the first of the
two, kept because a single benchmark is an anecdote. Note that this is much
tighter than the ±10% run-to-run spread quoted further down, which was measured
on the machine in its degraded state; on a healthy box the sweep is repeatable
to about a percent.

### These are the second set of numbers, and the first set is the interesting one

Step 1 originally certified this:

| processes | env-steps/s | efficiency | vs the table above |
|---|---|---|---|
| 1 | 6,666 | 100% | +2% |
| 2 | 9,801 | 74% | −22% |
| 4 | 14,275 | 54% | −33% |
| 8 | 20,474 | 38% | −29% |

Same code, same variant, same 8-of-14 thread budget, same laptop on mains
power. The difference is a host state the guest cannot read.

Read the shape rather than the totals, because the shape is the whole
diagnosis: **single-process is flat within run-to-run spread, and every
multi-process row is roughly a third lower.** Thermal throttling decays with
time under load and would have moved the reference windows within the sweep.
Another process competing for CPU depresses every row, the single-process one
included. A sustained all-core power limit does exactly this and nothing else —
single-core turbo never depended on the all-core budget, every additional core
did.

The tell that should have caught it at the time is the 2-process row. **Two
processes on a fourteen-core machine returned 74% efficiency.** There is no
core-count explanation for that; two workers cannot contend for cores when
twelve are idle. I read 74% as a property of the chip and built a scaling story
on top of it, and it was a property of the machine's power state that
afternoon.

There was a deeper excursion in the same window. While step 2 was being built
the single-process rate fell to **3,069 env-steps/s**, 46% of certified, with
the box idle. `bench.py`'s reference bracket called that run stable, and it was
right to: the tool detects a reference that *moves during a sweep*, and this was
a machine that was uniformly slow for the whole sweep. Worth naming as a
limitation of the method — **a drift guard cannot catch a bias that is already
in place when the first window opens.** The only defence is an absolute
expectation, which is what the certified table now provides.

Both recovered after a check on the Windows side. **Which setting changed is
not recorded, and that is the finding rather than a hole in it:** a WSL2 guest
cannot read power mode, charger wattage, package power or core frequency, so
host state is unrecoverable after the fact and has to be written down at
measurement time or lost. The guest-visible substitute is the single-thread
versus all-core shape above.

**None of this is a reason to push the machine harder.** The thread budget
stays at 8 of 14.

### What a training run gets is not 28,749

Three separate reasons, and all of them cut the number.

**First, the sweep pauses and a training run does not.** The sweep brackets
every configuration with a single-process reference window, which lets the
package cool between measurements. A training run never gets that pause.
Holding 8 processes flat out for four minutes on the recovered machine:

| elapsed | env-steps/s | vs peak |
|---|---|---|
| 20 s | 33,349 | — |
| 40 s | 30,935 | −7% |
| 80 s | 29,262 | −12% |
| 100 s | 27,313 | −18% |
| 140 s | 25,323 | −24% |
| 180 s | 23,931 | −28% |
| 220 s | 19,456 | −42% |
| 240 s | 19,256 | −42% |

Monotonic in all twelve windows. The final step is −1.0%, so the curve has
just about flattened — but only just, and twelve windows is the least that
shows a floor at all.

The same test in the reduced-power state read 27,905 in its first window and
then eleven windows at 20,152 ± 287: a 5% spread with no trend. **That is not
a decay curve, and the −28% this README previously quoted from it was the
ratio of a flat plateau to one turbo window.** The two runs are worth more
together than separately:

| | first window | after four minutes |
|---|---|---|
| reduced-power state | 27,905 | 20,152 |
| recovered | 33,349 | 19,356 |

**The floors agree to 3.9%.** The host power state changed how much burst the
machine had to spend, not where it ended up. Four minutes into an 8-process
load this box does about 19,400 env-steps/s of bare `walk` physics in either
state, and that — not 28,749 — is what a training run lives on.

`runs/bench_sustained.json`, reproduced by:

```bash
nice -n 10 python3 bench.py --sustained 8 --seconds 20 --windows 12 --tag sustained
```

**Second, `bench.py` does not measure the thing that gets trained.** Its worker
is a bare `mj_step` loop on `walk`. The task runs the Python environment
wrapper on `groundcontact`, and both of those cost:

| single process, 10 s windows | bare `mj_step` | through `MicroduckEnv` | wrapper cost |
|---|---|---|---|
| `walk` | 7,505 | 5,692 | 32% |
| `groundcontact` | 5,223 | 4,175 | **25%** |

`runs/bench_wrapper.json`, reproduced by `bench_wrapper.py`. `groundcontact`
enables ten ground-collidable geoms against `walk`'s two, so it is 30% slower
before any Python runs.

About half of that 25% is a correctness fix rather than wrapper overhead.
`mj_step` integrates `qpos` and `qvel` but leaves `sensordata` and `xpos` a
substep behind, so `step()` now calls `mj_forward` before reading them; that
alone costs 7% of throughput and is the reason the figure moved from 13% to
25% during step 2. It is not an optimisation target — see *Known risks going
into step 3*.

This also corrects an earlier claim in this README that the wrapper cost
**0%**, measured at 2,771 against 2,776 env-steps/s. That measurement was taken
during the reduced-power window, where the physics was slow enough to hide a
fixed Python cost underneath it. On a healthy box the wrapper is visible. 0%
was wrong, and it was wrong in the flattering direction.

**Third, `groundcontact` does not scale like `walk`.** Running the sweep on
the variant the task actually uses, same conditions, `runs/bench_gc.json`:

| processes | `groundcontact` | efficiency | `walk` | efficiency |
|---|---|---|---|---|
| 1 | 4,405 | 100% | 6,521 | 100% |
| 2 | 7,440 | 84% | 12,555 | 96% |
| 4 | 10,701 | 61% | 21,424 | 82% |
| 8 | 14,790 | **42%** | 28,749 | 55% |

Gate PASS, 3.0x over. **These rows were measured on a dirty box and the
absolute numbers are not quotable.** The run was started eight seconds after
the four-minute sustained soak above, and `bench.py` said so at the time —
`WARNING 1-min load average 7.38` — but printed the warning to the terminal
and wrote a JSON marked `"stable": true` with no trace of it. The file was
later read on its own and believed.

The contamination is visible in the reference sequence: 4,172 → 4,382 → 4,541
→ 4,534 → 4,321. Three rising windows spanning 8.8%. That is not scatter, it
is the machine recovering from the soak *during* the sweep, so the 1-process
row was taken at the bottom of the recovery and the 8-process row after it.
The old drift check tested only magnitude against a 10% bar and passed it.

**What survives is the comparison, not the levels.** The efficiency column is
a ratio of two rows measured minutes apart on the same recovering box, and the
bias runs against the conclusion: the 1-process baseline was the most
depressed row, which *overstates* efficiency at 8 processes. Recomputed
against the recovered reference of 4,541 it is 40.7%, not 42%. Either way it
is far below `walk`'s 55%, and that gap is the finding.

**Scaling was not a property of the machine alone.** The variant with five
times the ground-collidable geoms loses efficiency earlier and ends 13 points
lower at 8 processes. That is the signature of a shared resource outside the
core — L3 or memory bandwidth — and against a performance-core/efficiency-core
split, which would not care how much contact work each process does. It does
not prove the bandwidth hypothesis, but it is the first evidence for it that
was obtainable from inside the guest, and it arrived by accident: the point of
the run was the budget number.

### The number a training run should be budgeted on

Measured directly, on the variant that gets trained, under the load it gets
trained at: `--sustained 8 --variant groundcontact --windows 18`,
`runs/bench_gc_sustained.json`.

| elapsed | env-steps/s | vs peak |
|---|---|---|
| 20 s | 30,129 | — |
| 60 s | 23,868 | −21% |
| 120 s | 21,160 | −30% |
| 180 s | 18,761 | −38% |
| 240 s | 15,530 | −48% ← contaminated, see below |
| 300 s | 15,806 | −48% |
| 360 s | 17,266 | −43% |

The shape is not the `walk` shape. `walk` slid monotonically to a floor and
stayed there. `groundcontact` **undershoots at window 11 and then climbs back
for six windows**, ending 11% above its minimum and still rising +0.6% at the
last window. So this is not a steady state either, and eighteen windows found
the dip rather than the floor.

Two disclosures. **Window 11, the global minimum, is contaminated** — a
10-second two-process benchmark of my own overlapped it, on a box already
running eight workers, and for a bandwidth-bound variant that is the sensitive
axis. It is excluded below. And an earlier version of the settled-check in
`bench.py` called this curve settled, because it only tested for a *fall*; a
rising tail is equally not a steady state, and it now tests both directions
and prints the plateau band instead of a single tail number.

Excluding window 11, the last nine windows run **15,806 to 17,266, a 9% band,
mean 16,590.** That band is the honest uncertainty, and the budget uses its
middle rather than its top.

**One factor is still inherited:** the wrapper, 4,175 / 5,223 = 0.799,
measured single-core on an idle box. Everything else is now a direct
measurement of the right workload in the right state.

**16,590 × 0.799 = ~13,300 env-steps/s.** Range 12,600–13,800 across the band.

#### This correction went the other way, and that is the interesting part

The previous figure was 8,000, and it was too low for two compounding reasons,
both visible only once this run existed:

- The `groundcontact` sweep it was built on read **14,790 at 8 processes —
  11% *below* this sustained run.** A burst measurement cannot legitimately
  come in under a sustained one. That is proof, after the fact, that the sweep
  was measured on a soaked box.
- That already-depressed number was then multiplied by a 0.673 sustained
  derate borrowed from `walk`. **The derate was counted twice.**

So the tally for this one number is 28,749 → 18,400 → 8,000 → 13,300. Three
corrections downward from unmeasured optimism, then one upward from stacking
two safety factors on the same effect. **Being conservative is not free and it
is not automatically honest** — an unmeasured pessimistic assumption is the
same error as an unmeasured optimistic one, and it costs real scope. The fix
in both directions was identical: measure the thing itself instead of
composing estimates of its parts.

| budget | at ~13,300 |
|---|---|
| 10M (hyperparameter probe) | 13 min |
| 50M (stand + push recovery, expected) | 1.0 h |
| 100M (stand, generous) | 2.1 h → 2 chunks |
| 400M (walking gait, upstream-scale) | 8.4 h → 5 chunks |

**Scope conclusion: stand-and-recover is one comfortable sitting, walking is
five chunks.** That was the question the gate had to answer, and it survived
all four revisions of the number, which is the only reason the revisions were
tolerable.

What would still improve it, in order of value: a re-run with `--windows 30`
to find whether the climb after window 11 continues or plateaus, and a
wrapper measurement taken under 8-process load instead of single-core.
Neither changes the scope conclusion, so neither blocks step 3.


### Why efficiency still falls to 55% at 8 processes, and what I could not determine

96% at two processes and 82% at four are unremarkable. 55% at eight is not.
This chip is an Intel Core Ultra 5 225H: 14 cores, no hyperthreading, and
heterogeneous — a handful of performance cores alongside efficiency cores. The
obvious hypothesis is that workers 5-8 land on slower cores.

I tried to test it by pinning four workers to CPUs 0-3 and then to CPUs 10-13:

| pinned to | per process | 1-process reference |
|---|---|---|
| CPUs 0-3 | 3,883 | 6,129 |
| CPUs 10-13 | 3,379 | 5,769 |

A 15% difference under load, 6% single-threaded. Far too small for a
performance-core versus efficiency-core split, which would show roughly 2x.

The explanation is that **CPU affinity inside WSL2 does not pin to a physical
core.** `sched_setaffinity` binds the process to a virtual CPU, and the
hypervisor schedules virtual CPUs onto physical cores on its own. So this
experiment cannot answer the question, and neither can any other experiment run
from inside the guest. The remaining candidates — shared 18 MB L3, memory
bandwidth, hypervisor scheduling, sustained power — are not separable from here.

**Pinning was the wrong instrument. Changing the workload worked.** The
`groundcontact` sweep above loses efficiency earlier than `walk` and ends 13
points lower at 8 processes, on the same cores in the same session. A
core-type split cannot produce that: which physical core a process lands on
does not depend on how much contact solving it does. A shared resource outside
the core can, and does. That points at L3 and memory bandwidth over the other
two candidates. It is one comparison between two variants, not a proof, and
the honest way to test it would be to sweep a variant with more geoms still.

Those two rows predate the recovery described above and have not been repeated;
their single-process references, 6,129 and 5,769, sit between the degraded and
recovered rates, so the machine was somewhere in the middle when they were
taken. The conclusion they support is architectural rather than numeric, so it
survives, but the numbers themselves should not be quoted.

I am recording this as unresolved rather than picking the plausible-sounding
answer. What matters operationally is settled anyway: **8 processes is the
right choice**, because it delivers the most total throughput even at 55%
efficiency.

</details>

<details><summary><b>Three model findings and the drop tests</b></summary>

## Three things about the model that changed the plan

### 1. On the `walk` model, only the feet can touch the ground

MuJoCo lets two geoms collide only if one's `contype` shares a bit with the
other's `conaffinity`. In `robot_walk.xml` the floor is 1/1, the two foot geoms
are 1/1, and **every other body and limb geom is 2/2**. Two and one share no
bits. So the trunk, head and legs cannot touch the floor at all.

Hold the STAND pose and let it topple:

| variant | geoms that can touch the floor | trunk at rest |
|---|---|---|
| `walk` | 2 (the feet) | **−10.5 cm — through the floor** |
| `groundcontact` | 10 | +3.2 cm — resting on it |

This is deliberate upstream. A walking task terminates the episode the instant
the robot falls, so what happens afterwards never has to be physical, and
dropping the collision geometry makes the sim faster. It makes `walk` the wrong
model for anything that involves lying on the ground or getting back up.

The failure is silent. Nothing raises, no contact is reported, the robot just
sinks. A reward function reading trunk height would have been quietly rewarded
for falling through the world.

**Decision: the stand-and-recover task in step 2 uses `groundcontact`, not
`walk`.** Recovery requires the robot to actually rest on the floor.

### 2. The backlash variant renumbers qpos, and that is the variant policies get evaluated on

Four variants ship, all exposing the **same 14 actuators under the same names in
the same order**:

| variant | nq | nv | passive joints | action space |
|---|---|---|---|---|
| `walk` | 21 | 20 | 0 | identical |
| `groundcontact` | 21 | 20 | 0 | identical |
| `rollers` | 25 | 24 | 4 | identical |
| `walk_backlash` | 35 | 34 | 14 | identical |

That the action space is identical is what makes the sim-to-sim step possible: a
policy trained on one variant runs on another with no remapping. The held-out
physics is supplied by the robot's own authors rather than invented here, which
is a much stronger position than randomising parameters and testing on the same
randomisation.

But `walk_backlash` inserts a passive backlash joint in series with **every**
actuated joint, and those passive joints interleave. The actuated joint angles
sit at qpos indices 7, 9, 11 … 33, not the contiguous 7…20 they occupy on
`walk`. Any observation builder that hardcodes `qpos[7:21]` reads a mixture of
joint angles and backlash deflections on the evaluation model — plausible
numbers, wrong meaning, no error. Everything here goes through
`common.actuated_qpos_index()` instead, and a test asserts the stride.

### 3. Joint friction is the parameter the hardware people disagree about by 6.7x

`joints_properties.xml` ships four fitted actuator classes for the same XL330
servo — different people, different benches, all left in the file:

| class | damping | frictionloss | armature | kp | force limit |
|---|---|---|---|---|---|
| `chosen_actuator` | 0.053 | 0.0048 | 0.0018 | 0.550 | 0.96 |
| `chosen_actuator_old` | 0.048 | 0.0060 | 0.0020 | 0.520 | 0.91 |
| `chosen_actuator_new` | 0.041 | 0.0320 | 0.0020 | 0.386 | 0.67 |
| `chosen_actuator_antoine` | 0.044 | 0.0130 | 0.0017 | 0.430 | 0.75 |
| **spread (max/min)** | **1.29x** | **6.67x** | **1.18x** | **1.42x** | **1.43x** |

Damping, armature, gain and torque limit agree to within about 40%. Friction
loss disagrees by a factor of seven.

This is a measured parameter uncertainty, not a guess, and it is the honest
place to get a domain-randomisation range from in step 4 — rather than the usual
±20% around a nominal, chosen because it sounds reasonable. It also says where
to spend the randomisation budget: wide on friction, narrow on everything else.
A `test_model.py` check parses the XML and fails if upstream refits a servo.

---

## Do the physics behave?

Two drop tests, both on `groundcontact`, 5 s each.

**Limp** — actuator gains and biases zeroed so the robot is a ragdoll, dropped
from 25 cm. Note that commanding `ctrl = 0` does **not** do this: a MuJoCo
`position` actuator produces `gain·ctrl + bias₁·qpos + bias₂·qvel`, so zero ctrl
is a stiff hold at the zero pose. All three coefficients have to go.

It falls, lands, and comes to rest at trunk height 3.0 cm with 14 contacts and
max |qvel| 0.09 rad/s. No sinking, no jitter, no explosion.

![limp drop](../out/drop_groundcontact_limp.png)

**Hold** — actuators commanded to the STAND keyframe, which is where every
training episode will begin.

It holds for **0.79 s**, then topples, and settles face-down at 4.30 s.

![hold drop](../out/drop_groundcontact_hold.png)

That 0.79 s is the baseline number for step 3. The shipped PD controller at
kp = 0.55 does not hold the pose, so STAND is an unstable equilibrium and
standing is a real balancing problem rather than a pose hold. It also means the
PD baseline the learned policy has to beat is well defined and easy to state:
*falls over in 0.79 s.*

The same test on `walk` topples at the identical 0.79 s — the dynamics match
until the body reaches the floor — and then sinks to −10.5 cm, which is finding
1 again, visible as a number.

</details>

<details><summary><b>Step 2 — environment contract and known risks going into step 3</b></summary>

## Step 2 — the environment contract

### The observation is 48-dim. Step 1 said 61, and 61 was wrong

61 is everything the *simulator* knows about the robot. 48 is everything the
*robot* knows about itself. The difference is thirteen numbers that are free in
MuJoCo and do not exist on hardware:

| dropped | dims | why the real duck cannot produce it |
|---|---|---|
| `imu_lin_vel` | 3 | a velocimeter. There is no state estimator on the robot, so base linear velocity is not measurable |
| trunk position | 3 | world-frame xyz — same problem, and no external tracking rig in the loop |
| `orientation` (full quat) | 4 | yaw is not observable from a gyro and an accelerometer. `sensors.xml` declares no magnetometer, so heading can only be integrated, and drifts |
| `root_angmom` | 3 | subtree angular momentum: a MuJoCo computation over the body tree, not a sensor |

A policy that reads those learns to depend on them and then has nothing to run
on. Since the only claim this project can honestly make is about transfer, the
observation is cut down to sensors the robot carries *before* any training
happens. It costs nothing now and cannot be retrofitted later.

What is left, and where each part comes from on hardware:

| block | dims | source on the real robot |
|---|---|---|
| joint position | 14 | servo present-position |
| joint velocity | 14 | servo present-velocity — real, and noisy. Included because the servos report it, not because it is clean |
| previous action | 14 | the policy's own last output; it is in RAM |
| gyro | 3 | IMU rate gyro |
| projected gravity | 3 | world −Z in the trunk frame — the observable part of attitude, what an IMU with a complementary filter gives you |

The gyro is read from the `angular-velocity` sensor rather than its twin
`imu_ang_vel`. Both sit on the same site and read identically today, because
MuJoCo applies a sensor's declared `noise` only when `mjENBL_SENSORNOISE` is
set and it is not set here. But `angular-velocity` is the one upstream put
`noise="0.005"` on. Step 4 flips the flag and gets the noise magnitude the
robot's authors chose, instead of one invented to look reasonable.

`test_env.py` rebuilds the observation from those five sources and asserts the
environment's output matches bit-for-bit. That is the only way to prove nothing
sim-only leaked in — and it checks separately that the excluded velocimeter is
reading a live non-zero signal, so the exclusion is a real one rather than a
channel that happens to be zero.

### Actions, and a trap in the MJCF

14 outputs in [−1, 1], applied as residuals around the STAND pose:

```
target = STAND_pose + 0.35 * action        then clipped to the joint limits
```

A saturated action moves a joint 0.35 rad, about 22% of the median joint range,
in one 20 ms decision. That number is a hyperparameter, not a derived quantity;
step 3 reports what happens at 0.2 and 0.5.

The clip is not decoration. **`ctrlrange` on all 14 actuators is [−10, 10] rad,
while the tightest joint limit — hip roll — is ±0.384 rad.** Handing a position
actuator a 10 rad target raises nothing: it saturates against the joint stop and
spends the entire force range holding there. Nothing in the model prevents this
and nothing reports it.

### Episodes and pushes

250 steps at 50 Hz, five seconds, **fixed length with no early termination.**
The usual locomotion setup ends the episode the moment the robot falls. That is
right for walking and wrong here — recovery is half the task, and terminating
on a fall makes falling unrecoverable by construction. It also keeps returns
comparable: every episode is the same length, so a baseline that topples early
gets a low return rather than a short episode that looks cheap.

Three pushes per episode, drawn from the episode seed: magnitude uniform in
0.15–0.45 m/s applied to the trunk's linear velocity, direction uniform in
azimuth, timing uniform but held half a second clear of both ends. A push at
t=0 is an initial condition rather than a disturbance, and one at the buzzer is
never recovered from inside the episode.

### Reward

Six terms, all logged separately in `info` so step 3 can show which one is
doing the work rather than reporting one scalar and calling it tuned.

| term | weight | shape |
|---|---|---|
| upright | +1.0 | trunk z-axis vs world up, floored at 0 |
| height | +1.0 | Gaussian on trunk height about 0.12 m, σ = 3 cm |
| posture | −0.10 | mean squared joint deviation from STAND |
| action rate | −0.05 | mean squared change in action |
| joint velocity | −2e−4 | mean squared joint velocity |
| effort | −0.02 | mean squared actuator force |

A perfectly held stand scores 2.0 per step, so **500 is the episode ceiling.**

### The baseline the policy has to beat

The shipped PD controller commanded to hold STAND — which is what `zero_action`
emits — over 20 seeds of the full task, pushes and initial-state noise included:

| | value |
|---|---|
| return | **108.7 ± 2.9** of a 500 ceiling |
| fraction of the episode on the floor | **54%** |
| starts to tilt (upright cos < 0.9) | 0.65 s |
| trunk reaches the floor (height < 4 cm) | 2.28 s |

Those last two reconcile step 1's drop test with this one: 0.79 s was the
toppling threshold, 2.28 s is ground contact. Same event, measured at two
points on the way down.

`baseline.py` produces this table and writes `runs/baseline.json`. It exists
because the first version of these numbers — 108.9 ± 2.8, and a ground-contact
time of 2.54 s against a threshold that was never written down — came from an
ad-hoc script that was not kept, exactly like the 0% wrapper figure that turned
out to be 25%. The return survived the re-measurement to within the noise it
already reported. The contact time did not, and there is no way to tell now
whether that is the `mj_forward` fix or a different threshold, which is the
argument for the file existing.

### The vector env

`vec_env.py` forks N workers over pipes, one env each, capped at the 8-of-14
budget. Env *i* is seeded `seed + i`, and a test asserts that **N workers
reproduce N sequential envs bit-for-bit** — so a run is reproducible at any
worker count, and a result cannot quietly depend on how it was parallelised.

Measured single-process on `groundcontact`, the environment wrapper —
observation assembly, reward, push scheduling, episode bookkeeping, and the
`mj_forward` that keeps the observation on one timestamp — costs **25%** over
a bare `mj_step` loop doing the same substeps: 4,175 against 5,223 env-steps/s.
Roughly 7 points of that is the `mj_forward`; the physics is the rest.
`bench_wrapper.py` measures both halves back to back in one process.

An earlier version of this README reported that cost as 0%, from 2,771 against
2,776. That was measured while the machine was in the reduced-power state
described in step 1, where the physics was slow enough to hide a fixed Python
cost underneath it. Two lessons, both cheap: a ratio is not automatically safe
from a systematic slowdown, and a number with no run file behind it does not
get to survive a re-measurement it was never given.

### What the tests catch that would otherwise be silent

The last check runs the observation builder on `walk_backlash`, the held-out
model, and compares the correct strided index against the obvious shortcut:

| | result |
|---|---|
| `qpos[7:21]` on `walk_backlash` | wrong on **13 of 14** joints, by up to **0.938 rad** |
| actuator names and order | identical to `groundcontact` — a policy transfers with no remapping |

Reading a mixture of joint angles and backlash deflections produces entirely
plausible numbers and no error. That is exactly the failure that would make a
sim-to-sim transfer result meaningless while looking fine.

## Known risks going into step 3

Step 2 closed with the environment reviewed against the thing that is about to
consume it, rather than against its own tests. Five defects came out of that,
all of them silent, and three measured properties that are not defects but
decide whether step 3 learns anything.

### The five, all fixed, all with a test that fails without the fix

| defect | why nothing raised |
|---|---|
| `step()` returned an observation from two different instants: `mj_step` integrates `qpos`/`qvel` to t+1 and leaves `sensordata` and `xpos` at t, so the gyro was 2 ms older than the joint angles beside it | Every number was plausible. Measured, it was 0.054 rad/s on the gyro and 1.4 mm on trunk height against a 30 mm reward sigma. It attacks the one claim this project makes — that every observation channel is one real hardware could produce — and no IMU disagrees with its own encoders by a timestep |
| the reset clamp on the initial joint state never executed: `np.clip(qpos[idx], lo, hi, out=qpos[idx])` with an integer index array writes into a temporary copy | Latent at the default `init_noise=0.02`, because the tightest joint sits 0.297 rad clear of its limit. At 0.6, two joints of fourteen start 0.086 rad outside their range and MuJoCo applies a limit impulse at t=0. Step 4 is what raises `init_noise` |
| `done` carried no truncation flag, while every episode ends on the step limit and none on a terminal state | A stock GAE loop zeroes the bootstrap at `done`. At γ=0.99 that corrupts the value target about 100 steps back into a 250-step episode. The training curve still goes up |
| a worker that died gave the parent a bare `EOFError` naming neither the worker nor the cause, and a bad `env_kwargs` failed the same way out of the constructor | The child's traceback does reach stderr, but in a redirected training log it is nowhere near the failure |
| `step()` before `reset()` ran an episode with no pushes at all, and `VecEnv.__init__` raising validation errors emitted `AttributeError` from `__del__` on top of them | The push-free rollout is a valid-looking episode. One test in this repo was doing exactly that and discarding the result |

`step()` now calls `mj_forward` before reading anything, which costs 7% of
throughput and is already in the budget above. It is a correctness cost, not
overhead: do not optimise it away.

### The three that are decisions, not bugs

`baseline.py` measures all three and writes `runs/baseline.json`.

**Three of the four reward penalties are numerically dead.** Per-episode
contribution, 20 seeds, against the PD baseline and against random actions:

| term | weight | PD | random |
|---|---|---|---|
| upright | +1.0 | 70.0 | 67.9 |
| height | +1.0 | 38.8 | 40.8 |
| action_rate | −0.05 | 0.00 | −8.33 |
| posture | −0.10 | −0.15 | −0.22 |
| effort | −0.02 | −0.01 | −0.07 |
| joint_vel | −2e−4 | −0.00 | −0.04 |

`action_rate` is zero for the PD baseline only because a constant action has no
rate; it is live. The other three are under 0.25% of the return under both
policies. `joint_vel`'s −2e−4 was chosen for the ~20 rad/s of a fall, and
measured joint speed is under 1 rad/s — 400x smaller once squared. So this
README's claim that step 3 can report which penalty is doing the work would
report three zeros, and effort and velocity regularisation, which is what
usually governs whether a policy transfers, is absent in practice. **Reweighting
changes the baseline and is therefore a step 3 decision, not a step 2 edit.**

**The reward is informative about standing and nearly flat about getting up.**
Per-step reward while upright (cos > 0.9) is 1.92 ± 0.05; while down
(cos < 0.3) it is 0.12 ± 0.04. The level gap is 16x, so the *return* clearly
prefers standing and the task is not degenerate. But `upright` is floored at 0
past 90° and `height` is a 3 cm Gaussian worth ~1e−3 at floor level, so inside
the fallen region the reward barely says which way is up. Expect exploration,
not reward shape, to decide whether recovery is learned, and expect *fall
slowly and stay tilted* as the competing local optimum.

**`OBS_SCALE` is a guess and the measurement says it guessed wrong.** Group rms
under random actions: `proj_grav` 0.577, `prev_action` 0.575, `gyro` 0.211,
`joint_pos` 0.094, `joint_vel` 0.044. A 13x spread, with the 28 dims that
describe the body's configuration carrying the least variance of all — so an
unnormalised first layer attends mostly to the policy's own previous output.
Step 3 needs a running observation normaliser rather than a better fixed guess.

</details>

<details><summary><b>Step 3 — reward v2 decision and PPO results (both chunks)</b></summary>

## Step 3 — the reward decision

Step 2 closed with three measured facts about the reward and a note that
changing it was a step-3 decision, because it invalidates the 108.7 baseline.
Here is the decision, with one more measurement taken while making it.

The three facts, from `baseline.py` (20 seeds, PD and random actions):

1. **Three of four penalties are dead.** `posture`, `effort` and `joint_vel`
   are each under 0.25% of the return under both policies. `joint_vel`'s
   −2e−4 was set for the ~20 rad/s of a fall; measured joint speed is under
   1 rad/s, 400x smaller once squared.
2. **The fallen region is nearly flat.** 0.12 ± 0.04 per step while down
   against 1.92 ± 0.05 upright. The height term is a 3 cm Gaussian about
   0.12 m, worth ~1e−3 at floor level.
3. **`OBS_SCALE` guessed wrong.** A 13x rms spread across observation groups,
   with the 28 body-configuration dims carrying the least variance.

The fourth, measured for this decision (`test_reward.py`, 1,248 fallen steps
over 6 episodes): **the fallen duck lies with trunk cosine between 0.0 and
0.3 and trunk height between 3.1 and 6 cm; the cosine never went below
−0.06.** It lands on its front or side, trunk near horizontal. It does not
roll past 90°.

That last number changed the first draft of the decision. The obvious fix for
a floored `upright` term — `(1 + cos)/2`, so tilting past 90° still costs
something — would halve the slope of the one gradient the fallen region
already has, in the band the robot actually occupies, to buy a gradient in a
band it never enters. Rejected on the measurement.

**Reward v2**, selectable as `MicroduckEnv(reward="v2")`; v1 stays
byte-identical under `reward="v1"` (the default) so the 108.7 ± 2.9 baseline
remains reproducible, and `test_reward.py` pins two v1 episode returns to the
last decimal:

| term | v1 | v2 | why |
|---|---|---|---|
| upright | +1.0 · max(0, cos) | **unchanged** | slope 1 per unit cos where the duck actually lies; the floor never engages |
| height | +1.0 · exp(−((h−0.12)/0.03)²) | **+1.0 · clip(h / 0.12, 0, 1)** | the Gaussian is 1e−4..0.02 across the whole fallen height range; the ramp is 8.3 per metre everywhere below STAND. This is the term that makes lifting the trunk while tilted worth anything |
| posture | −0.10 | **dropped** | under 0.25% of the return |
| effort | −0.02 | **dropped** | under 0.25%, and actuator force is not something the real servos report |
| action rate | −0.05 | unchanged | the one penalty measured live |
| joint velocity | −2e−4 | **−4.2e−2** | set by measurement, not by hand. At the placeholder −2e−3 the term was 0.24% of the random-action return; `baseline.py --reward v2` asked for 21x to reach the ~5% target, and at −4.2e−2 it is 5.24% under random actions and 0.17% under the PD baseline, which does not move |

The ceiling stays 2.0 per step, 500 per episode. Measured on the same
trajectories under both rewards: within the fallen region the reward's slope
against trunk height is **−1.3 per metre under v1 and +6.6 under v2**
(the ramp's 8.3 less the other terms' correlation), and the v2 fallen mean is
0.87 against 2.0 for a held stand, so the return still prefers standing.

Fact 3 is handled in the training loop, not the reward: PPO carries a running
observation normaliser (Welford, saved in the checkpoint, folded into the
ONNX graph at export). `OBS_SCALE` stays as the fixed pre-scale it always was.

**The v2 PD baseline, 20 seeds (`python baseline.py --seeds 20 --reward v2` →
`runs/baseline_v2.json`): 175.2 ± 3.1 of 500.** The v1 number (108.7) does not
transfer, and the gap between them is the height ramp paying out on the way
down: same trajectories, 54% of the episode on the floor, 0.65 s to tilt,
2.28 s to ground contact. Term shares under v2: upright 40%, height 60%,
action rate 0% (a constant action has no rate), joint velocity 0.17%. Under
random actions: 43 / 67 / −5.3 / −5.2%. Reward while upright 1.90 ± 0.05 per
step, while down 0.42 ± 0.08: a 5x level gap where v1 had 16x, because the
ramp now pays something on the floor. That is the point of it.

Also found while wiring this up: **MuJoCo 3.12 no longer has the
`mjENBL_SENSORNOISE` flag** that step 2 planned to flip. The model still
carries the declared magnitudes (`model.sensor_noise`: 0.005 rad/s on the
gyro, 0.001 on the orientation quaternion), so `MicroduckEnv(sensor_noise=True)`
applies them itself — same numbers, applied by the environment instead of the
simulator. `test_reward.py` checks the gyro moves and nothing else does.

## Step 3 — PPO against the baseline (both chunks measured)

`ppo.py`. The loop from ppo-from-scratch — GAE, orthogonal init, clipped
surrogate, multi-epoch minibatches, lr anneal — with four things this
environment demands on top:

| | |
|---|---|
| vectorised rollouts | `VecEnv`, 8 forked workers, one observation batch per step |
| running normaliser | Welford mean/variance over every observation seen; part of the policy, saved and exported with it |
| truncation bootstrap | every episode ends on the step limit and none on a terminal state, so the bootstrap on `done` is V(terminal_obs), carried across by the vector env. Zeroing it corrupts the value target ~100 steps back at γ = 0.99. `test_ppo.py` shows the corruption on a hand-computed 3-step case |
| chunking | `--chunk-steps` per invocation, checkpoint every N updates, `--resume` restores model, optimiser, normaliser, RNG state and step counter. A killed run loses at most one checkpoint interval |

Gaussian policy, separate actor and critic MLPs (2 × 256, tanh), entropy
coefficient 0 (a Gaussian's differential entropy is unbounded below, so a
bonus pushes σ up without a floor). Throughput is logged every update and the
log says so when the rolling rate falls more than 20% below the first five
updates — on this machine that is the only visible sign of a thermal or power
limit, and it looks identical to contention, so the warning says to check
both. The box check refuses to start above a 1-minute load of 4.

What resume promises and what it does not: two resumes from the same
checkpoint are bit-identical (`test_ppo.py`). A split run is **not**
bit-identical to an uninterrupted one, because the workers' physics state is
not checkpointed and the resumed chunk starts fresh episodes. Stated rather
than papered over.

Metrics are defined once in `metrics.py` and used by the in-training
evaluation and by `eval_policy.py`, so the curve and the final table cannot
disagree:

| metric | definition |
|---|---|
| return | sum of per-step reward; 500 ceiling under either reward, the two not comparable to each other |
| survival | fraction of steps with the trunk above 4 cm |
| recovery | per push: upright (cos > 0.9) exactly 2 s after it. Pushes that land on an already-fallen robot and windows cut short by the episode end are excluded and counted separately, so they cannot hide a policy that lives on the floor |
| left / came back | windows in which the trunk left the upright band, and those in which it was upright again at a later step |

Budget at the measured ~13,300 env-steps/s: 50M steps = 1.0 h, two chunks.
The rate with a policy in the loop is itself unmeasured — see *What steps 1
and 2 do not prove* — and `ppo.py` prints it every update, so the first chunk
measures it.

### Step 3 results — chunk 1 (25M steps), measured 2026-09-23

```bash
OMP_NUM_THREADS=1 nice -n 10 python ppo.py --total-steps 50000000 --chunk-steps 25000000 --tag v2 --reward v2
python eval_policy.py runs/ppo_v2_chunk1.pt --variant groundcontact   # -> runs/eval_v2_groundcontact.json, kept as runs/eval_v2_chunk1_groundcontact.json
```

100 episodes × 5 seeds, deterministic (mean) actions, PD baseline on the
same seeds:

| policy | return (± over seeds) | survival | upright fraction (± over seeds) | upright 2 s after a push | left the band / came back | pushes on a fallen robot | window cut by the end |
|---|---|---|---|---|---|---|---|
| PPO v2, chunk 1 = 25M of 50M steps (`runs/ppo_v2_chunk1.pt`) | 332.6 ± 5.1 | 0.74 | 0.47 ± 0.02 | 105 of 683 (15 %) | 578 / 0 | 699 | 118 |
| PD hold-pose, reward v2 | 175.8 ± 0.2 | 0.47 | 0.13 ± 0.00 | 0 of 57 (0 %) | 57 / 0 | 1443 | 0 |

A push is held if the trunk is upright exactly 2 s after it. Only pushes that land
on an upright robot and have the full 2 s before the episode ends are counted. Of
683 such pushes the PPO robot held 105; after the other 578 it was
down at the 2 s mark, and in none of those windows did the trunk come back into the
upright band. PD held 0 of 57. 699 pushes landed on an already-fallen PPO robot against 1,443 for PD, so the learned policy is down less
than half as often. Neither policy gets up after a fall.

*Correction 2026-12-23.* These tables used to give a recovery of 1.00 (25M), 0.99 (50M)
and 0.88 (PD), and the text said the other pushes never moved the trunk out of the band.
The old rule counted a push if the robot was upright at any step from the push step on,
and at the push step it nearly always still is. `metrics.py` now looks at the end of the
window, `test_metrics.py` covers that case, and the evaluations were rerun on the same
checkpoints and episodes: return, survival and upright fraction came out identical. The
in-training evaluations inside `runs/ppo_*.json` keep the old `recovery_rate` (they have
no `recovery_def` field); nothing here quotes it.

Training rate with the policy in the loop: **3,875 env-steps/s over the first five updates, 3,139 over the last five** (`runs/ppo_v2_chunk1.json`, the chunk-1 copy; the chunk took 2.4 h). That is a quarter of the 13,300 the budget assumed; the main process, one Python thread doing eight pipe round trips and a batch-8 forward pass per step, sat at 76% of one core while each worker idled 80% of the time. The log's throughput warning fires when the last three updates average under 80% of the first five. It fired on 4,296 of the 12,208 updates: 9% of the first 2,000, then 84% of the last 4,000, as the mean rate fell from 3,407 to 3,024 env-steps/s. The box check at the start recorded a 1-minute load of 0.64 and nothing else ran for the whole chunk, so the decay is the package's power limit rather than contention, but WSL cannot read the die temperature, so that is read off the shape of the decay and not measured. The rule is also too tight for a 2.4-hour run: five warm updates are not a fair baseline for hour three, which is why the warning stops carrying information after the first thousand updates. The step size is the finding of this chunk. The clip fraction was 0.48 (median) over the first 5M steps and 0.73 over the last 5M; the approximate KL went from a median of 0.07 to 0.76 with spikes above 50; the policy's standard deviation shrank from 0.61 at the first update to 0.08 at the last. The return did not follow. The rolling 50-episode return peaked at 374 near 7.8M steps and averaged 337 / 342 / 332 / 332 / 328 over the five 5M-step blocks, and the in-loop evaluation averaged 354 with 0.83 survival over the first 5M steps against 330 with 0.69 over the last 5M (`runs/ppo_v2_chunk1.json`, `evals`). Read those as block means: a single evaluation is 20 episodes and the last seven of them span 346 down to 313, so no pair of individual rows is evidence of anything. After roughly 5M steps every update moved the policy further than the clipped objective is meant to allow, and the extra distance bought nothing. So chunk 2 did not resume with the same settings, which would have spent two more hours making the same mistake; it resumed with an approximate-KL stop on the epoch loop (0.02, the usual figure), measured below. Both exist as flags now, added after this chunk and off by default: `--target-kl 0.02` ends an update's epoch loop once the previous epoch's mean approximate KL exceeds the figure, `--lr 1e-4` lowers the step, and `--resume` honours both (everything else in the config still comes from the checkpoint). The anneal is on by default and is driven by the update counter, so a resume at update 12,208 of 24,414 starts at half of whatever `--lr` says and reaches zero at the last update; `--no-anneal-lr` is honoured on a resume as well, for a flat step. The action-scale question step 2 left open — 0.2 and 0.5 against the
0.35 default — is a `--action-scale` flag and two more runs; whether it is
answered or dropped is recorded in `docs/ISSUES.md`.

### Step 3 results — chunk 2 (25M to 50M steps, `--target-kl 0.02`), measured 2026-09-29

```bash
OMP_NUM_THREADS=1 nice -n 10 python ppo.py --resume runs/ppo_v2.ckpt.pt --tag v2 --target-kl 0.02 --chunk-steps 12500000   # run until 50M
python eval_policy.py runs/ppo_v2.pt --variant groundcontact       # -> runs/eval_v2_groundcontact.json
```

Same evaluation as chunk 1: 100 episodes × 5 seeds, the same five seeds, deterministic actions.

| policy | return (± over seeds) | survival | upright fraction (± over seeds) | upright 2 s after a push | left the band / came back | pushes on a fallen robot | window cut by the end |
|---|---|---|---|---|---|---|---|
| PPO v2, 50M steps (`runs/ppo_v2.pt`) | 344.8 ± 2.9 | 0.73 | 0.50 ± 0.01 | 124 of 713 (17 %) | 589 / 0 | 629 | 158 |
| PPO v2 seed 1, 50M steps (`runs/ppo_v2_s1.pt`) | 357.3 ± 7.6 | 1.00 | 0.50 ± 0.04 | 125 of 723 (17 %) | 598 / 0 | 613 | 164 |
| PPO v2 seed 2, 50M steps (`runs/ppo_v2_s2.pt`) | 342.2 ± 5.1 | 0.90 | 0.49 ± 0.02 | 106 of 704 (15 %) | 598 / 0 | 627 | 169 |
| PPO v2, chunk 1 = 25M steps | 332.6 ± 5.1 | 0.74 | 0.47 ± 0.02 | 105 of 683 (15 %) | 578 / 0 | 699 | 118 |
| PD hold-pose, reward v2 | 175.8 ± 0.2 | 0.47 | 0.13 ± 0.00 | 0 of 57 (0 %) | 57 / 0 | 1443 | 0 |

How much of the falling do the pushes cause? The same episodes were replayed with every
push set to zero speed. Until the first push both runs are in the same state, so the first
push of each episode is a direct comparison (a second push can still land inside its 2 s):

| policy | upright 2 s after the first push | same step, zero-speed pushes | upright fraction, pushed | upright fraction, zero-speed |
|---|---|---|---|---|
| PPO v2, seed 0 | 82 of 472 | 420 of 472 | 0.50 | 0.92 |
| PPO v2, seed 1 | 83 of 478 | 459 of 478 | 0.50 | 0.97 |
| PPO v2, seed 2 | 78 of 473 | 420 of 473 | 0.49 | 0.92 |
| PD hold-pose | 0 of 56 | 0 of 56 | 0.13 | 0.13 |

So the pushes cause most of the policy's falls: without them it stands for
92–97 % of the steps, with them for about half. PD falls either way.

The chunk-1 upright fraction is the nominal cell of the step-4 table, the same policy on the same seeds.

What chunk 2 bought: **+12.2 return on the same seeds, and every seed went up** (per-seed gains 10.4, 16.0, 11.3, 14.6 and 8.6, `per_seed_return` in the two eval files). Survival did not follow: 0.73 against 0.74, a difference of about 1.3 standard errors of the 500-episode mean. The upright fraction rose from 0.47 to 0.50 and the push count on a fallen robot fell from 699 to 629, so the gain is a little more time standing, not a new behaviour. The median trunk height is 5.9 cm, the same as chunk 1's 5.8 cm, and half the steps are still spent outside the upright band. Pushes held went from 105 of 683 to 124 of 713. Getting up after a fall is still not demonstrated: none of the 589 that left the band came back.

The KL stop did what it was put in for. Over chunk 1 the mean approximate KL per update was 0.53 and the mean clip fraction 0.66. Over chunk 2 they were 0.032 and 0.28, and the largest KL was 0.24 against 173. The clip fraction's median was 0.40 over the first 5M steps of chunk 2 and 0.16 over the last 5M, and σ stayed near 0.08 to 0.09 instead of collapsing further. The logged KL is the last epoch's, taken after the stop, which is why 76% of updates log above 0.02. The rolling 50-episode return averaged 331 / 332 / 337 / 344 / 347 over the five 5M-step blocks of chunk 2, against chunk 1's flat-to-falling 337 / 342 / 332 / 332 / 328. Chunk 2 has two confounds, and this run does not separate them. The learning rate anneals from half to zero over the same span, so the late steps are small for two reasons, not one. And there is no chunk 2 without the KL stop to compare against. The honest claim is that chunk 2 improved on chunk 1 with the stop in place, not that the stop caused all of it.

Wall-clock: chunk 2 ran as three invocations, which is why the `--chunk-steps 12500000` is there. The first ran 58 min on 2026-09-25 (25.0M to 37.6M, 4,344 env-steps/s mean). The second was stopped by hand after about 4 minutes, just after its checkpoint at 38.52M; three updates were lost and trained again. The third ran 60 min on 2026-09-29 (38.5M to 50.0M, 3,700 mean, 3,289 over the first five updates and 3,847 over the last five). The runner rests the machine for 30 minutes after each 2.5 h of work, and the chunks were under an hour each. The throughput warning fired on 86 of 12,207 updates, against 4,296 of 12,208 in the single 2.4-hour chunk 1. That is further evidence that chunk 1's decay was heat or power and not the code. `runs/ppo_v2.json` holds the whole 50M-step trace and eval history. The chunk-1 policy, its training record and its evaluation are kept as `runs/ppo_v2_chunk1.pt`, `runs/ppo_v2_chunk1.json` and `runs/eval_v2_chunk1_groundcontact.json`, byte-identical to what was committed at chunk 1. Steps 4 and 5 were measured on that file. `runs/gap.json` and `runs/onnx_v2.json` still name it `runs/ppo_v2.pt`, which was that file's name when they were written.

</details>

<details><summary><b>Steps 4 and 5 — domain randomisation gap table and ONNX export</b></summary>

## Step 4 — domain randomisation and the held-out physics (chunk 1 measured 2026-09-23)

**The plan changed, and the reason is finding 1 again.** Step 2 named
`walk_backlash` as the held-out model. It cannot be: `walk_backlash` is the
`walk` collision set with backlash joints added, so only its two feet can
touch the floor and a fallen robot sinks through the world exactly as on
`walk`. Upstream also ships `robot_groundcontact_backlash.xml`, the
ground-contact model with the same backlash joints (10 floor-collidable geoms,
nq 35), and `rollers` was always ground-contact based (12 geoms). Those two
are `common.HELDOUT_VARIANTS`. `walk_backlash` stays in the repo for the
strided-index test, which is what it was good for. `test_dr.py` asserts both
held-out variants rest on the floor and keep the 14-actuator order.

`dr.py`. The ranges come from the model, not from taste:

| factor | range | source |
|---|---|---|
| servo damping, frictionloss, armature, kp, force limit | uniform between the min and max of the four fitted `chosen_actuator*` classes, all 14 servos together | `joints_properties.xml`; frictionloss spans 6.7x, the rest under 1.5x |
| body mass and inertia | × 0.85 – 1.15, every body | — |
| floor sliding friction | × 0.6 – 1.2 | — |
| action latency | 0 – 2 control steps (0 – 40 ms) | applied in `step()`; `prev_action` in the observation stays the action just emitted, because that is what the policy actually knows |
| initial-state noise | 0.02 – 0.3 rad | this is what makes step 2's reset-clamp fix live |
| sensor noise | gyro 0.005 rad/s, quaternion 0.001 | `model.sensor_noise`, applied by the env (see step 3) |

Two limits of these draws, found in a review on 2026-12-31. Only the training
of the DR policy used them; every evaluation runs without randomisation.

- **Floor friction draws below 1.0 change nothing.** For a contact MuJoCo takes
  the larger sliding friction of the two geoms, and the feet stay at 1.0. The
  range that acts on the feet is therefore 1.0 – 1.2, not 0.6 – 1.2.
- **`mj_setConst` is not called after `apply`.** Values that MuJoCo derives from
  mass and armature when the model is loaded (for example `body_invweight0` and
  `dof_invweight0`, used for contact and joint softness) stay at the nominal
  robot. The effect on the trained policy is not known without a new run.

Nominal values are captured once; `apply` is always relative to the vendored
model and `restore` puts every array back bit for bit (`test_dr.py`).

### Step 4 results — chunk 1, measured 2026-09-23

```bash
OMP_NUM_THREADS=1 nice -n 10 python ppo.py --total-steps 50000000 --chunk-steps 25000000 --tag v2dr --reward v2 --dr
python eval_gap.py --nominal runs/ppo_v2_chunk1.pt --dr runs/ppo_v2dr.pt   # -> runs/gap.json
```

Both policies are chunk 1 of 2: 25M of 50M steps, one training seed, the same
config apart from `--dr`, with the learning rate annealed to half where the chunk
stops. The DR run uses `--total-steps 50000000 --chunk-steps 25000000` rather than
a single 25M run so that its anneal matches the nominal policy's. A 25M total would
anneal to zero and train a different schedule. It took 2.4 h at
3,341 env-steps/s on average. Evaluation is 100 episodes x 5 seeds per cell,
deterministic actions, the same seeds in every cell; ± is the sd of the five
per-seed means.

| trained | evaluated on | return | upright | survival | trunk height p50 | return gap | upright gap |
|---|---|---|---|---|---|---|---|
| nominal | `groundcontact` | 332.6 ± 5.1 | 0.47 ± 0.02 | 0.74 | 0.058 m | — | — |
| nominal | `groundcontact_backlash` | 317.4 ± 4.3 | 0.38 ± 0.02 | 0.56 | 0.039 m | −15.2 | −0.09 |
| nominal | `rollers` | 373.6 ± 11.6 | 0.73 ± 0.04 | 0.90 | 0.138 m | +41.1 | +0.26 |
| DR | `groundcontact` | 312.2 ± 5.7 | 0.28 ± 0.01 | 1.00 | 0.091 m | — | — |
| DR | `groundcontact_backlash` | 315.4 ± 4.5 | 0.24 ± 0.01 | 0.99 | 0.092 m | +3.2 | −0.04 |
| DR | `rollers` | 147.3 ± 2.3 | 0.13 ± 0.00 | 0.84 | 0.042 m | −164.9 | −0.15 |

*Upright* is the fraction of steps with trunk cos above 0.9 (within about 26°).
*Survival* is the fraction with the trunk above the 4 cm fall height. Trunk height
is the median of per-episode medians, with 0.12 m standing. Pushes held
(upright 2 s after a push that lands on an upright robot, corrected rule of 2026-12-23), nominal
policy: 105 of 683 (15 %) on `groundcontact`, 33 of 532 (6 %) on backlash, 453 of 848 (53 %) on
`rollers`. DR policy: 4 of 365 (1 %), 0 of 267 (0 %) and 0 of 58 (0 %). In every cell 268 to
1,442 of the 1,500 pushes land on a robot that is already not upright.

**Survival was the wrong metric to read this table by, and the first version of
`eval_gap.py` led with it.** At survival alone the DR policy looks like a clear
win: 1.00 against 0.74 on the training model and 0.99 against 0.56 on backlash.
But survival only asks whether the trunk is above 4 cm. The DR policy is upright
for 28% of steps against the nominal policy's 47%. Its trunk sits at a median of
9 cm, and its per-term return confirms it: 134 from the upright term against 183,
and 189 from height against 167 (`terms_mean` in `runs/gap.json`). **The DR policy learned to brace in
a low, tilted crouch that never counts as a fall, not to stand.** The nominal
policy stands more and falls more. Upright fraction and trunk height went into
`metrics.py` after this was found. The rerun reproduced every return to the
decimal, and those are the columns above.

What randomisation bought, read off the gaps:

- **Backlash:** the DR policy is insensitive to it (+3.2 return, −0.04 upright);
  the nominal policy loses 15.2 and 0.09, and its survival drops from 0.74 to
  0.56. That is the robustness randomisation is supposed to buy, and it did buy
  it, around a posture that is worse to begin with. The nominal policy on
  backlash still scores more upright time, 0.38, than the DR policy on the model
  it trained on, 0.28.
- **Rollers:** the DR policy collapses. Return falls by 165, and the median trunk
  sits at 4.2 cm, 2 mm above the fall line, with upright time at 0.13: it spends
  most episodes down on the passive roller geometry. The nominal policy does
  *better* on rollers than on its own model (+41 return, +0.26 upright), so for a
  policy that actually stands, `rollers` is not a harder physics model at all.
  Why the brace fails there is a hypothesis, not a measurement. Floor friction
  was randomised at 0.6–1.2x (in effect 1.0–1.2x at the feet, see the limits
  above), and a crouch held up by foot friction has nothing to push against on
  free-rolling contacts.
- **Net:** on this robot, under reward v2, at 25M steps and one seed, domain
  randomisation made the policy worse. It is more robust to backlash, much less
  robust to rollers, and less upright everywhere. That is the answer to the
  question step 4 was built to ask. It is not what the method is supposed to
  deliver, so it is reported as it came out.

What it does not settle. Both policies are half-trained, one seed each, and the
step-size problem from step 3 is present in both. The DR run's clip fraction went
from 0.52 to 0.63 (median, first 5M against last 5M steps), its approximate KL
from 0.10 to 0.32, and its policy sd from 0.61 to 0.14. That is milder than the
nominal run's 0.76 KL, and neither run had `--target-kl`. The likely reading is
that reward v2's height term is linear in height and independent of tilt. A crouch
at 9 cm and cos 0.4 earns about 1.2 per step every step, against 2.0 for a stand
that sometimes ends on the floor at about 0.5. That makes the crouch a safe local
optimum, and randomisation makes it easier to settle into. Randomised physics
makes standing harder to learn, and bracing is safe under every sample. Testing
that means a reward that pays height only when upright, or a stand-time term,
and that is a new reward version with its own baseline, not a tweak to this one.
Chunk 2 of the DR run and more seeds are the other open items; neither is
scheduled. The nominal run's chunk 2 did run, with `--target-kl 0.02` (step 3),
but this table stays on chunk 1 against chunk 1 so that both columns have had the same training.

## Step 5 — ONNX export and single-thread latency (measured on the chunk-1 policy)

`export_onnx.py`. One graph from the raw 48-dim observation to the 14-dim
mean action, with the normaliser folded in — a policy shipped without its
normaliser is a different policy. Verified before it is timed: 1,000
observations from the policy's own rollouts (not white noise, which the
normaliser has never seen) through both paths, max |torch − onnx| under 1e−5.
`test_export.py` proves the fold with a random actor: the graph disagrees with
the un-normalised actor and agrees with the training-time path.

### Step 5 results — on the chunk-1 policy, measured 2026-09-23

```bash
python export_onnx.py runs/ppo_v2_chunk1.pt   # -> runs/policy_v2.onnx, runs/onnx_v2.json
```

| | value |
|---|---|
| max \|torch − onnx\| over 1,000 rollout observations | 2.4e-06 |
| ONNX Runtime, 1 intra-op thread, batch 1, p50 / p99 | 0.010 / 0.033 ms |
| torch eager, 1 thread, batch 1, p50 / p99 | 0.026 / 0.128 ms |
| share of the 20 ms control period used at p99 | 0.2% |

### Step 5b — the same graph from C++ (added 2026-11-20)

`cpp/bench_ort.cpp` loads `runs/policy_v2.onnx` through the ONNX Runtime C++ API and runs the
same protocol as above: 1 intra-op thread, batch 1, 50 warm-up runs, 2,000 timed runs cycling
over 1,000 rollout observations of the chunk-1 policy. `cpp/dump_obs.py` writes those
observations and the Python ONNX Runtime outputs, and times Python on the same observations.
Both sides use ONNX Runtime 1.30.0 (same shared library), run alternately, 5 times each, on
battery power, so compare them with each other, not with the 0.010 / 0.033 ms above.

```bash
python cpp/dump_obs.py runs/ppo_v2_chunk1.pt runs/policy_v2.onnx   # -> cpp/obs.bin, cpp/ref.bin
ORT_INCLUDE=... ORT_LIB=... cpp/build.sh                            # see the header of build.sh
# or all of it, as CI runs it (downloads the pinned headers, needs zstd and fetched assets):
# pip install onnxruntime==1.30.0 && cpp/ci.sh
cpp/bench_ort runs/policy_v2.onnx cpp/obs.bin cpp/ref.bin 2000      # exit 1 if outputs differ
```

| 5 runs each | Python | C++ |
|---|---|---|
| max \|C++ − Python\| over 1,000 observations | | 0 (bit-identical) |
| p50, range over runs | 0.0088 ms | 0.0063–0.0064 ms |
| p99, range over runs | 0.019–0.051 ms | 0.014–0.023 ms |

C++ removes about 2.4 µs (28%) of the median call, the Python binding overhead. Against a
20 ms control period both are under 0.3% at p99, so for this policy the language does not
decide the latency budget; the p99 tail is noisy on battery and the ranges overlap.

</details>

## Reproducing

From a fresh clone. Steps 1-2 need only `mujoco` and `numpy`; steps 3-5 add
CPU `torch`, `onnx` and `onnxruntime`.

```bash
git clone <this repo URL>
cd microduck-rl
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

./fetch_assets.sh        # pinned upstream commit, ~24 MB, gitignored
./verify.sh              # tiers 1-8 are cheap; tier 9 prints the runs that load the box
```

Or in a container, which runs the asset-free checks by default:

```bash
docker build -t microduck-rl . && docker run --rm microduck-rl
docker run --rm microduck-rl bash -c './fetch_assets.sh && ./verify.sh'
```

Image built on 2026-09-23 and its default command passed inside it (22 checks across the PPO and export test files), image size 1.87 GB.

`runs/ppo_v2.pt` (the 50M-step policy) and `runs/ppo_v2_chunk1.pt` (the chunk-1 policy steps 4 and 5 used), 648 KB each, `runs/policy_v2.onnx` (329 KB) and every
`runs/*.json` the tables quote are tracked, so the evaluation and export lines above run
from a clone without training. The resume checkpoint and the training log are not.

The benchmark is the only part that needs the machine to itself:

```bash
nice -n 10 python3 bench.py --seconds 20 --ref-seconds 10 --tag main
nice -n 10 python3 bench.py --sustained 8 --seconds 20 --windows 12 --tag sustained
nice -n 10 python3 bench_wrapper.py --seconds 12        # 1 core, no load
```

Everything else is cheap and single-core:

```bash
python3 test_model.py     # the MJCF contract: variants, actuator order, classes
python3 test_env.py       # 27 environment contract checks
python3 test_reward.py    # v1 pinned to the last decimal; v2 does what the decision says
python3 test_dr.py        # measured ranges, exact apply/restore, held-out variants
python3 test_ppo.py       # GAE by hand, normaliser vs numpy, deterministic resume
python3 test_export.py    # normaliser is inside the ONNX graph
python3 baseline.py       # the PD baseline and the three step-3 risks
python3 baseline.py --reward v2
```

The training, evaluation and export commands are in the step 3-5 sections
above and at the end of `verify.sh`. Open items are in `docs/ISSUES.md`.

Use the interpreter the virtual environment above provides. A bare `python` is
not a command on every system, and `nice` reports a missing interpreter as
`No such file or directory`, which reads like a missing script. `verify.sh`
prints the resolved interpreter for this reason.

`bench.py` brackets every configuration with a single-process reference window
and refuses to certify the table if that reference drifts more than 10%. It also
refuses to run more than 8 processes without an explicit flag: the thread budget
on this machine is 8 of 14 cores, and every number in this README was measured
inside it.

Rendering — only the drop-test filmstrips need it — goes through whatever
`MUJOCO_GL` names. If it fails, set it to `glfw`, `egl` or `osmesa`, whichever
your machine actually has.

### Measured environment

Intel Core Ultra 5 225H, 14 cores, no hyperthreading, 21 GB available to WSL2.
Windows 11 + WSL2 (kernel 6.18.33.2), Ubuntu 22.04, Python 3.10, MuJoCo 3.12,
torch 2.14 CPU, onnxruntime 1.23,
`MUJOCO_GL=glfw` through WSLg (llvmpipe software rendering — `egl` and `osmesa`
both fail on this box). No CUDA anywhere.
