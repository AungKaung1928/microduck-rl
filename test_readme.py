"""README numbers against the committed result files (no simulation, stdlib only).

Checks the step-3 chunk-2 results table, the "per-seed gains" sentence, and the
v1 / v2 PD baselines and joint-velocity term shares quoted in the reward decision,
and the step-1 scaling and sustained-throughput tables.
A README edit or a rerun that changes a JSON without the other fails here.

Run:  python test_readme.py
"""
import ast
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def load(name):
    with open(os.path.join(HERE, "runs", name)) as f:
        return json.load(f)


# docs/DETAILS.md holds every table; the short README.md repeats a few of its rows
with open(os.path.join(HERE, "docs", "DETAILS.md"), encoding="utf-8") as f:
    README = f.read()
with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
    SHORT = f.read()


def row(prefix):
    """Cells of the first README table row starting with `| prefix |`, label dropped."""
    for line in README.splitlines():
        if line.startswith(f"| {prefix} |"):
            return [c.strip() for c in line.strip().strip("|").split("|")][1:]
    raise AssertionError(f"README row not found: {prefix}")


def pm(m, s, nd=1):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


ev = load("eval_v2_groundcontact.json")
ev1 = load("eval_v2_chunk1_groundcontact.json")
L, L1, PD = ev["learned"], ev1["learned"], ev["pd"]

print("short README rows are copies of DETAILS rows")
details_rows = set(README.splitlines())
for line in SHORT.splitlines():
    if line.startswith("| ") and not line.startswith("| method |"):
        check(f"short row {line.split('|')[1].strip()}", line in details_rows, line)
for n in ("344.8 ± 2.9", "175.8 ± 0.2", "147.3 against 373.6", "0.79 s"):
    check(f"short README number {n}", n in SHORT and n in README, n)
# the same numbers sit on several lines: pin the headline line itself to the eval JSON
head = [line for line in SHORT.splitlines() if line.startswith("PPO balance policy")]
check("short README headline", len(head) == 1 and f"return {pm(L['return_mean'], L['seed_std_return'])} against the PD "
      f"baseline's {pm(PD['return_mean'], PD['seed_std_return'])} of 500" in head[0], head)

print("PD drop-test baseline (runs/drop_groundcontact_hold.json, from drop_test.py --json)")
dt = load("drop_groundcontact_hold.json")
fall, settle = f"{dt['fell_at_s']:.2f} s", f"{dt['settled_at_s']:.2f} s"
check("short README fall time", f"topples after {fall}." in SHORT, fall)
check("DETAILS fall + settle times", f"it holds for {fall}, topples, and settles face-down at {settle}." in README
      and f"It holds for **{fall}**, then topples, and settles face-down at {settle}." in README, (fall, settle))

print("step 3 tables: PPO at 25M and 50M, seeds 1 and 2, PD (corrected push metric)")
ES1, ES2 = load("eval_v2_s1_groundcontact.json"), load("eval_v2_s2_groundcontact.json")


def held(x):
    return f"{x['pushes_recovered']} of {x['pushes_valid']}"


def pct(x):
    return f"{100 * x['recovery_rate']:.0f} %"


def table_row(name, x):
    return (f"| {name} | {pm(x['return_mean'], x['seed_std_return'])} | {x['survival_mean']:.2f} | "
            f"{pm(x['upright_mean'], x['seed_std_upright'], 2)} | {held(x)} ({pct(x)}) | "
            f"{x['pushes_left']} / {x['pushes_came_back']} | {x['pushes_unrecoverable']} | {x['pushes_cut']} |")


for name, x, n in (("PPO v2, 50M steps (`runs/ppo_v2.pt`)", L, 1),
                   ("PPO v2 seed 1, 50M steps (`runs/ppo_v2_s1.pt`)", ES1["learned"], 1),
                   ("PPO v2 seed 2, 50M steps (`runs/ppo_v2_s2.pt`)", ES2["learned"], 1),
                   ("PPO v2, chunk 1 = 25M steps", L1, 1),
                   ("PPO v2, chunk 1 = 25M of 50M steps (`runs/ppo_v2_chunk1.pt`)", L1, 1),
                   ("PD hold-pose, reward v2", PD, 2)):
    want = table_row(name, x)
    check(f"table row {name}", README.splitlines().count(want) == n, want)

print("push metric: definition, counts, control")
gap = load("gap.json")["cells"]
sides = [e[k] for e in (ev, ev1, ES1, ES2) for k in ("learned", "pd", "learned_zero_push", "pd_zero_push")] + list(gap.values())
check("every eval and gap cell uses the end-of-window rule",
      all(x["recovery_def"] == "upright at the end of a full 2 s window" for x in sides))
check("held + fallen-robot + cut pushes add up to 1,500 per cell",
      all(x["pushes_valid"] + x["pushes_unrecoverable"] + x["pushes_cut"] == 1500 for x in sides))
check("no policy came back in any window", all(x["pushes_came_back"] == 0 for x in sides))
P3 = [L, ES1["learned"], ES2["learned"]]
want = (f"| Upright 2 s after a push, PPO seeds 0 / 1 / 2 | pushes held | {' / '.join(pct(x) for x in P3)} | "
        f"{' / '.join(held(x) for x in P3)}; PD {held(PD)}; none came back after leaving the upright band |")
check("push row, README and DETAILS", want in SHORT.splitlines() and want in README.splitlines(), want)
for name, e, k in (("PPO v2, seed 0", ev, "learned"), ("PPO v2, seed 1", ES1, "learned"),
                   ("PPO v2, seed 2", ES2, "learned"), ("PD hold-pose", ev, "pd")):
    x, z = e[k], e[k + "_zero_push"]
    want = (f"| {name} | {x['pushes_first_recovered']} of {x['pushes_first_valid']} | "
            f"{z['pushes_first_recovered']} of {z['pushes_first_valid']} | {x['upright_mean']:.2f} | {z['upright_mean']:.2f} |")
    check(f"zero-push row {name}", want in README.splitlines() and x["pushes_first_valid"] == z["pushes_first_valid"], want)
want = f"still upright 2 s after {held(L)} pushes that hit it standing ({pct(L)}; PD {held(PD)}); after {L['pushes_left']} it left the upright band"
check("key point", want in README, want)
flat = " ".join(README.split())
r = lambda c: f"{held(gap[c])} ({pct(gap[c])})"
want = (f"policy: {r('nominal/groundcontact')} on `groundcontact`, {r('nominal/groundcontact_backlash')} on backlash, "
        f"{r('nominal/rollers')} on `rollers`. DR policy: {r('dr/groundcontact')}, {r('dr/groundcontact_backlash')} and {r('dr/rollers')}.")
check("pushes held per gap cell", want in flat, want)

print("per-seed gains sentence")
gains = [a - b for a, b in zip(L["per_seed_return"], L1["per_seed_return"])]
text = ", ".join(f"{g:.1f}" for g in gains[:-1]) + f" and {gains[-1]:.1f}"
check("per-seed gains", f"per-seed gains {text}" in README, text)
check("mean gain +12.2", f"+{L['return_mean'] - L1['return_mean']:.1f} return on the same seeds" in README)
check("every seed went up", all(g > 0 for g in gains))

print("seeds 1, 2 (trained via mujoco-vecenv-cpp) and the 3-seed mean")
S = [L] + [load(f"eval_v2_s{i}_groundcontact.json")["learned"] for i in (1, 2)]
rets, surv = [x["return_mean"] for x in S], [x["survival_mean"] for x in S]
three = f"3-seed mean {pm(statistics.mean(rets), statistics.stdev(rets))}, survival {pm(statistics.mean(surv), statistics.stdev(surv), 2)}"
want = [f"{pm(S[1]['return_mean'], S[1]['seed_std_return'])} / {pm(S[2]['return_mean'], S[2]['seed_std_return'])}",
        f"same protocol; {three}"]
check("seeds 1, 2 summary row", row("PPO v2 seeds 1, 2 (via mujoco-vecenv-cpp)")[1:] == want, " | ".join(want))
text = " ".join(README.split())
want = (f"They score {pm(S[1]['return_mean'], S[1]['seed_std_return'])} and {pm(S[2]['return_mean'], S[2]['seed_std_return'])}"
        f" with survival {surv[1]:.3f} and {surv[2]:.3f}, so the {surv[0]:.2f} survival above is the low draw of three"
        f" (mean {pm(statistics.mean(rets), statistics.stdev(rets))}, survival {pm(statistics.mean(surv), statistics.stdev(surv), 2)})")
check("seeds 1, 2 sentence", want in text and surv[0] == min(surv), want)

print("reward decision: baselines and term shares")
b1, b2 = load("baseline.json"), load("baseline_v2.json")
check("v1 PD baseline 108.7 ± 2.9", f"**{pm(b1['return_mean'], b1['return_std'])}**" in README)
check("v1 PD baseline, limits of steps 1 and 2",
      f"The {pm(b1['return_mean'], b1['return_std'])} return is the distributional version" in " ".join(README.split()))
check("v2 PD baseline 175.2 ± 3.1", f"{pm(b2['return_mean'], b2['return_std'])} of 500" in README)
jv_rand = -b2["term_sums_random"]["joint_vel"] / b2["random_return"] * 100
jv_pd = -b2["term_sums"]["joint_vel"] / b2["return_mean"] * 100
check("v2 joint_vel 5.24% random / 0.17% PD", f"{jv_rand:.2f}% under random actions and {jv_pd:.2f}% under the PD" in README,
      f"{jv_rand:.2f} / {jv_pd:.2f}")
for k in ("posture", "effort", "joint_vel"):
    for pol, sums, ret in (("PD", b1["term_sums"], b1["return_mean"]), ("random", b1["term_sums_random"], b1["random_return"])):
        check(f"v1 {k} under 0.25% ({pol})", abs(sums[k] / ret) < 0.0025, f"{abs(sums[k] / ret) * 100:.3f}%")

print("step 3, KL stop: chunk 1 vs chunk 2 from the training trace")
tr = load("ppo_v2.json")["trace"]
n1 = load("ppo_v2_chunk1.json")["updates"]
c1, c2 = [r for r in tr if r["update"] <= n1], [r for r in tr if r["update"] > n1]
kl1, kl2 = (statistics.mean(r["approx_kl"] for r in c) for c in (c1, c2))
cf1, cf2 = (statistics.mean(r["clipfrac"] for r in c) for c in (c1, c2))
want = (f"Over chunk 1 the mean approximate KL per update was {kl1:.2f} and the mean clip fraction {cf1:.2f}. "
        f"Over chunk 2 they were {kl2:.3f} and {cf2:.2f}, and the largest KL was "
        f"{max(r['approx_kl'] for r in c2):.2f} against {max(r['approx_kl'] for r in c1):.0f}.")
flat = " ".join(README.split())
check("KL stop sentence", want in flat, want)
want = f"from {kl1:.2f} to {kl2:.3f} and the clip fraction from {cf1:.2f} to {cf2:.2f}"
check("KL stop key point", want in flat, want)
share = sum(r["approx_kl"] > 0.02 for r in c2) / len(c2)
check("share of chunk-2 updates logging KL > 0.02", f"{share:.0%} of updates log above 0.02" in flat, f"{share:.0%}")

print("training throughput and wall-clock from the run records")
r1, r2, rd = load("ppo_v2_chunk1.json"), load("ppo_v2.json"), load("ppo_v2dr.json")
want = (f"**{r1['rate_first5']:,.0f} env-steps/s over the first five updates, {r1['rate_last5']:,.0f} over the last five**"
        f" (`runs/ppo_v2_chunk1.json`, the chunk-1 copy; the chunk took {r1['chunk_wall_s'] / 3600:.1f} h)")
check("chunk-1 rate sentence", want in flat, want)
check("chunk-1 summary row", f"{r1['rate_first5']:,.0f} → {r1['rate_last5']:,.0f} (chunk 1)" in flat)
want = (f"to {r2['global_step'] / 1e6:.1f}M, {r2['rate_mean']:,.0f} mean, "
        f"{r2['rate_first5']:,.0f} over the first five updates and {r2['rate_last5']:,.0f} over the last five)")
check("chunk-2 third invocation", want in flat and round(r2["chunk_wall_s"] / 60) == 60, want)
want = f"It took {rd['chunk_wall_s'] / 3600:.1f} h at {rd['rate_mean']:,.0f} env-steps/s on average."
check("DR run wall-clock and rate", want in flat, want)

print("step 4, DR gap table")
gap = load("gap.json")["cells"]
for line in README.splitlines():
    if not (line.startswith("| nominal | `") or line.startswith("| DR | `")):
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    trained, variant = ("nominal" if cells[0] == "nominal" else "dr"), cells[1].strip("`")
    c = gap[f"{trained}/{variant}"]
    want = [pm(c["return_mean"], c["seed_std_return"]), pm(c["upright_mean"], c["seed_std_upright"], 2),
            f"{c['survival_mean']:.2f}", f"{c['height_p50']:.3f} m"]
    ref = gap[f"{trained}/groundcontact"]
    if variant != "groundcontact":
        want += [f"{c['return_mean'] - ref['return_mean']:+.1f}".replace("-", "−"),
                 f"{c['upright_mean'] - ref['upright_mean']:+.2f}".replace("-", "−")]
    check(f"gap {trained}/{variant}", cells[2:2 + len(want)] == want, f"README {cells[2:2 + len(want)]} vs JSON {want}")

print("step 5, ONNX latency row")
ox = load("onnx_v2.json")
l = next(x for x in README.splitlines() if x.startswith("| ONNX Runtime | p50 / p99 latency |"))
want = (f"{ox['onnx_ms_p50']:.3f} / {ox['onnx_ms_p99']:.3f} ms",
        f"torch eager {ox['torch_ms_p50']:.3f} / {ox['torch_ms_p99']:.3f} ms")
check("ONNX p50/p99 and torch eager", all(w in l for w in want), " | ".join(want))
l = next(x for x in README.splitlines() if x.startswith("| ONNX vs torch | max abs difference |"))
want = (f"| {ox['max_diff_torch_onnx']:.1e} |", f"{ox['n_check']:,} rollout observations")
check("ONNX vs torch max diff", all(w in l for w in want) and ox["verified"], " | ".join(want))

print("step 1, scaling and sustained-throughput tables")
bm = load("bench_main.json")
for r in bm["rows"]:
    want = [f"{r['env_steps_per_s']:,.0f}", f"{r['per_proc']:,.0f}", f"{r['speedup']:.2f}x", f"{r['efficiency']:.0%}"]
    check(f"scaling row, {r['procs']} processes", row(str(r["procs"])) == want, " | ".join(want))
print("step 1, groundcontact vs walk scaling table and the wrapper cost")
gc = {r["procs"]: r for r in load("bench_gc.json")["rows"]}
wk = {r["procs"]: r for r in bm["rows"]}
gc_table = README.split("| processes | `groundcontact` | efficiency | `walk` | efficiency |")[1].splitlines()[2:]
seen = 0
for line in gc_table:
    if not line.startswith("|"):
        break
    cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
    n = int(cells[0])
    want = [f"{gc[n]['env_steps_per_s']:,.0f}", f"{gc[n]['efficiency']:.0%}", f"{wk[n]['env_steps_per_s']:,.0f}", f"{wk[n]['efficiency']:.0%}"]
    check(f"groundcontact/walk row, {n} processes", cells[1:] == want, " | ".join(want))
    seen += 1
check("groundcontact/walk table has every bench_gc row", seen == len(gc))
bw = load("bench_wrapper.json")["rows"]
for v in ("walk", "groundcontact"):
    want = [f"{bw[v]['bare']:,.0f}", f"{bw[v]['wrapped']:,.0f}", f"{bw[v]['overhead']:.0%}"]
    check(f"wrapper row {v}", [c.strip("*") for c in row(f"`{v}`")] == want, " | ".join(want))
g = bw["groundcontact"]
check("wrapper sentence", f"{g['wrapped']:,.0f} against {g['bare']:,.0f} env-steps/s" in " ".join(README.split()))
print("step 1, repeat sweep and the CPU-pinning test")
m2 = {r["procs"]: r for r in load("bench_main2.json")["rows"]}
a, b = m2[8]["env_steps_per_s"], wk[8]["env_steps_per_s"]
check("repeat sweep 8-process rows", f"{a:,.0f} and {b:,.0f} — {abs(a / b - 1):.1%} apart" in flat, f"{a:,.0f} / {b:,.0f}")
pins = {}
for name, label in (("bench_pin_low.json", "CPUs 0-3"), ("bench_pin_high.json", "CPUs 10-13")):
    d = load(name)
    pins[label] = d
    want = [f"{d['rows'][0]['per_proc']:,.0f}", f"{d['ref_before']:,.0f}"]
    check(f"pinned row {label}", row(label) == want, " | ".join(want))
lo, hi = pins["CPUs 0-3"], pins["CPUs 10-13"]
want = (f"A {lo['rows'][0]['per_proc'] / hi['rows'][0]['per_proc'] - 1:.0%} difference under load, "
        f"{lo['ref_before'] / hi['ref_before'] - 1:.0%} single-threaded")
check("pinning sentence", want in flat, want)
tables = README.split("| elapsed | env-steps/s | vs peak |")[1:]
check("two sustained tables", len(tables) == 2)
for name, table in zip(("bench_sustained.json", "bench_gc_sustained.json"), tables):
    su = load(name)
    for line in table.splitlines()[2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip().split(" ←")[0] for c in line.strip().strip("|").split("|")]
        i = int(cells[0].removesuffix(" s")) // int(su["window_s"]) - 1      # window that ends at this time
        rate = su["rates"][i]
        vs = "—" if i == 0 else f"{rate / su['peak'] - 1:+.0%}".replace("-", "−")
        check(f"{name} row, {cells[0]}", cells[1:] == [f"{rate:,.0f}", vs], f"{rate:,.0f} | {vs}")

print("eval JSONs: every mean ± seed sd the docs quote equals its own per-seed list")
for name in ("eval_v2_groundcontact.json", "eval_v2_chunk1_groundcontact.json",
             "eval_v2_s1_groundcontact.json", "eval_v2_s2_groundcontact.json"):
    ev_ = load(name)
    for side in ("learned", "pd"):
        r = ev_[side]
        ok = abs(statistics.mean(r["per_seed_return"]) - r["return_mean"]) < 1e-9
        for k in ("return", "recovery", "upright"):
            if f"per_seed_{k}" in r:       # the chunk-1 eval has no per-seed upright
                ok = ok and abs(statistics.stdev(r[f"per_seed_{k}"]) - r[f"seed_std_{k}"]) < 1e-12
        check(f"{name} {side} per-seed consistency", ok)

print("short README 'How it works' env line vs env.py / common.py constants (read by ast: no mujoco import)")


def consts(fname):
    tree = ast.parse(open(os.path.join(HERE, fname), encoding="utf-8").read())
    out = {a.targets[0].id: a.value.value for a in tree.body if isinstance(a, ast.Assign)
           and isinstance(a.targets[0], ast.Name) and isinstance(a.value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            args = node.args.args[-len(node.args.defaults):]
            out.update({a.arg: d.value for a, d in zip(args, node.args.defaults) if isinstance(d, ast.Constant)})
    return out


E, C = consts("env.py"), consts("common.py")
env_line = f"{E['OBS_DIM']}-dim observation (sensors the robot has), {C['N_ACT']}-dim position action, " \
           f"{C['CONTROL_HZ']} Hz, {E['episode_steps']}-step episodes"
check("short README env line", env_line in SHORT, env_line)

print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all passed'}")
raise SystemExit(1 if FAILED else 0)
