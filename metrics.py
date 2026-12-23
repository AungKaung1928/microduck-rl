"""Episode metrics, defined once and used by training and evaluation alike.

Three numbers describe a stand-and-recover episode:

    return        the sum of per-step rewards (ceiling 500 under both reward
                  versions; the two versions are not comparable to each other)
    survival      fraction of steps with the trunk above FALL_HEIGHT. Height
                  only: a robot braced on its side at 5 cm counts as surviving,
                  which is why upright_frac and trunk height are reported too
    upright_frac  fraction of steps with cos > UPRIGHT_COS (about 26 degrees)
    recovery      per push: is the robot upright (cos > UPRIGHT_COS) exactly
                  RECOVER_WINDOW seconds after the push. Being upright at the
                  push step itself proves nothing: it was upright a step
                  earlier. Only pushes that land on an upright robot and have
                  the full window before the episode ends are counted. Pushes
                  on a robot that is already down and windows cut short by the
                  end are left out and reported as counts, so neither can hide
                  a policy that spends the episode on the floor.

Two more counts per push with a full window: `left` = the trunk left the upright
band at some step of the window, `came_back` = it was upright again at a later
step of the same window. The first push of an episode is also counted on its own,
because a replay with zero-speed pushes (run_episode(zero_push=True)) is in the
same state until then.

Until 2026-12-23 `recovery` counted a push if the robot was upright at ANY step
from the push step on, which is true for a robot that falls right after the push.
`recovery_def` marks results of the current rule; the in-training evaluations in
runs/ppo_*.json predate it and do not have the field.
"""
import numpy as np

import common
import env as _env

UPRIGHT_COS = 0.9
RECOVER_WINDOW = 2.0            # s
RECOVERY_DEF = "upright at the end of a full 2 s window"


def run_episode(e, policy, seed=None, zero_push=False):
    """Roll one episode. `policy(obs) -> action`. Returns a metrics dict.
    zero_push keeps the reset and the push schedule but gives every push zero speed."""
    obs = e.reset(seed=seed)
    if zero_push:
        e._push_vel = np.zeros_like(e._push_vel)
    rewards, fallen, upright, pushed, heights, terms = [], [], [], [], [], {}
    while True:
        obs, r, done, info = e.step(policy(obs))
        rewards.append(r)
        heights.append(info["trunk_height"])
        for k, v in info["terms"].items():
            terms[k] = terms.get(k, 0.0) + v
        fallen.append(info["fallen"])
        upright.append(info["upright_cos"] > UPRIGHT_COS)
        pushed.append(info["pushed"])
        if done:
            break
    out = summarise(np.array(rewards), np.array(fallen), np.array(upright), np.array(pushed))
    out["height_p50"] = float(np.median(heights))
    out["terms"] = {k: float(v) for k, v in terms.items()}
    return out


def summarise(rewards, fallen, upright, pushed):
    window = int(RECOVER_WINDOW * common.CONTROL_HZ)
    push_steps = np.flatnonzero(pushed)
    unrecoverable, cut, left, came_back = 0, 0, 0, 0
    held = []                               # (first push of the episode, upright at the window end)
    for i, p in enumerate(push_steps):
        if not upright[max(p - 1, 0)]:
            unrecoverable += 1
            continue
        if p + window >= len(upright):
            cut += 1
            continue
        seg = upright[p:p + window + 1]
        down = np.flatnonzero(~seg)
        if down.size:
            left += 1
            came_back += bool(seg[down[0]:].any())
        held.append((i == 0, bool(seg[-1])))
    n_valid = len(held)
    recovered = sum(h for _, h in held)
    return {
        "return": float(rewards.sum()),
        "survival": float(1.0 - fallen.mean()),
        "upright_frac": float(upright.mean()),
        "pushes": int(push_steps.size),
        "pushes_valid": n_valid,
        "pushes_unrecoverable": int(unrecoverable),
        "pushes_cut": int(cut),
        "left": int(left),
        "came_back": int(came_back),
        "first_valid": sum(f for f, _ in held),
        "first_recovered": sum(h for f, h in held if f),
        "recovered": int(recovered),
        "recovery": float(recovered / n_valid) if n_valid else float("nan"),
    }


def aggregate(episodes):
    """Mean +- sd over episodes, recovery pooled over pushes."""
    ret = np.array([e["return"] for e in episodes])
    surv = np.array([e["survival"] for e in episodes])
    valid = sum(e["pushes_valid"] for e in episodes)
    rec = sum(e["recovered"] for e in episodes)
    return {
        "n_episodes": len(episodes),
        "return_mean": float(ret.mean()), "return_std": float(ret.std(ddof=1)) if ret.size > 1 else 0.0,
        "survival_mean": float(surv.mean()), "survival_std": float(surv.std(ddof=1)) if surv.size > 1 else 0.0,
        "upright_mean": float(np.mean([e["upright_frac"] for e in episodes])),
        "height_p50": float(np.median([e["height_p50"] for e in episodes if "height_p50" in e]))
        if any("height_p50" in e for e in episodes) else None,
        "terms_mean": {k: float(np.mean([e["terms"][k] for e in episodes]))
                       for k in (episodes[0].get("terms") or {})} if episodes else {},
        "pushes_valid": int(valid),
        "pushes_unrecoverable": int(sum(e["pushes_unrecoverable"] for e in episodes)),
        **{f"pushes_{k}": int(sum(e[k] for e in episodes))
           for k in ("recovered", "left", "came_back", "first_valid", "first_recovered")},
        "pushes_cut": int(sum(e["pushes_cut"] for e in episodes)),
        "recovery_rate": float(rec / valid) if valid else float("nan"),
        "recovery_def": RECOVERY_DEF,
    }


def pd_policy(e):
    zero = e.zero_action()
    return lambda obs: zero
