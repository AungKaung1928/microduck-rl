"""Evaluate a trained policy the way the README reports it: 100 episodes x 5
seeds, deterministic (mean) actions, against the PD baseline on the same
seeds, on any model variant.

    python eval_policy.py runs/ppo_v2.pt --variant groundcontact
    python eval_policy.py runs/ppo_v2.pt --variant groundcontact_backlash

Episode j of seed s is reset with seed s*100_000 + j, so any row can be
replayed by hand. Metric definitions are metrics.py's; the same module feeds
the in-training evaluation, so the curve and this table cannot disagree.
Each side also runs with zero-speed pushes on the same schedule, the control for how
much of the falling the pushes cause.
Writes runs/eval_<tag>_<variant>.json and prints one markdown row per run.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse            # noqa: E402
import datetime as dt      # noqa: E402
import json                # noqa: E402
import time                # noqa: E402

import numpy as np         # noqa: E402

import env as _env         # noqa: E402
import metrics             # noqa: E402
from ppo import Policy     # noqa: E402

SEEDS = (0, 1, 2, 3, 4)


def run(policy_fn_factory, variant, reward, episodes, seeds, action_scale, zero_push=False):
    per_seed, eps_all = [], []
    for s in seeds:
        e = _env.MicroduckEnv(variant=variant, seed=s, reward=reward, action_scale=action_scale)
        pol = policy_fn_factory(e)
        eps = [metrics.run_episode(e, pol, seed=s * 100_000 + j, zero_push=zero_push)
               for j in range(episodes)]
        per_seed.append(metrics.aggregate(eps))
        eps_all.extend(eps)
    agg = metrics.aggregate(eps_all)
    agg["per_seed_return"] = [p["return_mean"] for p in per_seed]
    agg["per_seed_recovery"] = [p["recovery_rate"] for p in per_seed]
    agg["per_seed_upright"] = [p["upright_mean"] for p in per_seed]
    agg["seed_std_upright"] = float(np.std(agg["per_seed_upright"], ddof=1)) if len(seeds) > 1 else 0.0
    agg["seed_std_return"] = float(np.std(agg["per_seed_return"], ddof=1)) if len(seeds) > 1 else 0.0
    agg["seed_std_recovery"] = float(np.nanstd(agg["per_seed_recovery"], ddof=1)) if len(seeds) > 1 else 0.0
    return agg


def row(name, a):
    return (f"| {name} | {a['return_mean']:.1f} +- {a['seed_std_return']:.1f} | "
            f"{a['survival_mean']:.2f} | {a['upright_mean']:.2f} | {a['pushes_recovered']} of {a['pushes_valid']} "
            f"({a['recovery_rate']:.2f}) | {a['pushes_left']} | {a['pushes_came_back']} | "
            f"{a['pushes_first_recovered']} of {a['pushes_first_valid']} | "
            f"{a['pushes_unrecoverable']} | {a['pushes_cut']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="runs/ppo_<tag>.pt")
    ap.add_argument("--variant", default="groundcontact")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    pol = Policy.load(a.policy)
    cfg = pol.cfg
    tag = a.tag or cfg.tag
    t0 = time.perf_counter()
    args = (a.variant, cfg.reward, a.episodes, a.seeds, cfg.action_scale)
    learned = run(lambda e: pol, *args)
    pd = run(metrics.pd_policy, *args)
    learned0 = run(lambda e: pol, *args, zero_push=True)
    pd0 = run(metrics.pd_policy, *args, zero_push=True)

    print(f"\n{a.episodes} episodes x {len(a.seeds)} seeds, variant {a.variant}, reward {cfg.reward}")
    print("| policy | return (+- over seeds) | survival | upright | upright 2 s after a push | left the band | "
          "came back | same, first push only | pushes on a fallen robot | window cut by the end |")
    print("|---" * 10 + "|")
    for name, r in ((f"PPO {tag}", learned), ("PD hold-pose", pd),
                    (f"PPO {tag}, zero-speed pushes", learned0), ("PD hold-pose, zero-speed pushes", pd0)):
        print(row(name, r))

    out = a.out or f"runs/eval_{tag}_{a.variant}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"policy": a.policy, "variant": a.variant, "reward": cfg.reward,
                   "trained_on": cfg.variant, "dr": cfg.dr, "episodes": a.episodes,
                   "seeds": a.seeds, "learned": learned, "pd": pd,
                   "learned_zero_push": learned0, "pd_zero_push": pd0,
                   "wall_s": time.perf_counter() - t0,
                   "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}, f, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
