"""Push-recovery bookkeeping in metrics.summarise / aggregate, on hand-built
step arrays (no simulation).

Run:  python test_metrics.py
"""
import numpy as np

import vec_env            # noqa: F401  sets OMP_NUM_THREADS before mujoco
import env
import metrics as M

FAILED = []
W = int(M.RECOVER_WINDOW * 50)      # 2 s at 50 Hz = 100 steps


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def episode(n, down, pushes, fallen_at=()):
    up = np.ones(n, bool)
    for lo, hi in down:
        up[lo:hi] = False
    p = np.zeros(n, bool)
    p[list(pushes)] = True
    f = np.zeros(n, bool)
    f[list(fallen_at)] = True
    return M.summarise(np.ones(n), f, up, p)


print("\n--- summarise ---")
check("window is 100 steps at the 50 Hz control rate", W == 100 and env.CONTROL_DT == 0.02)
KEYS = ("pushes", "pushes_unrecoverable", "pushes_cut", "pushes_valid", "left", "came_back", "recovered")


def counts(s):
    return tuple(s[k] for k in KEYS)


# push 10: down 10..14, upright again and still upright at 110 -> recovered
# push 150: already down at step 149 -> out of the count
# push 200: down from 200 to the end of its window -> not recovered
s = episode(400, [(10, 15), (145, 160), (200, 200 + W + 1)], [10, 150, 200], fallen_at=range(40, 60))
check("mixed episode counts", counts(s) == (3, 1, 0, 2, 2, 1, 1), s)
check("recovery = 1 / 2", s["recovery"] == 0.5)
check("survival 1 - 20/400, return = steps", s["survival"] == 0.95 and s["return"] == 400.0)
s = episode(300, [], [20])
check("never left the band", counts(s) == (1, 0, 0, 1, 0, 0, 1), s)
s = episode(300, [(30, 60)], [20])
check("left and came back", counts(s) == (1, 0, 0, 1, 1, 1, 1), s)
s = episode(300, [(20, 300)], [20])
check("left at the push and stayed down", counts(s) == (1, 0, 0, 1, 1, 0, 0) and s["recovery"] == 0.0, s)
s = episode(300, [(21, 300)], [20])
check("upright only at the push step is not a recovery", counts(s) == (1, 0, 0, 1, 1, 0, 0), s)
s = episode(300, [(30, 60), (100, 300)], [20])
check("came back but down again at the window end", counts(s) == (1, 0, 0, 1, 1, 1, 0), s)
s = episode(300, [(20, 20 + W)], [20])
check("upright at push + W counts", s["recovered"] == 1)
s = episode(300, [(20, 20 + W + 1)], [20])
check("upright at push + W + 1 does not", s["recovered"] == 0)
s = episode(20 + W, [], [20])
check("window one step short is cut, not counted", counts(s) == (1, 0, 1, 0, 0, 0, 0) and np.isnan(s["recovery"]), s)
s = episode(20 + W + 1, [], [20])
check("window that ends on the last step is counted", counts(s) == (1, 0, 0, 1, 0, 0, 1), s)
s = episode(400, [(210, 400)], [20, 200])
check("first push counted on its own", (s["first_valid"], s["first_recovered"], s["recovered"]) == (1, 1, 1), s)
s = episode(100, [], [])
check("no pushes -> recovery NaN, not 0 or 1", np.isnan(s["recovery"]))

print("\n--- aggregate ---")
a = episode(400, [(10, 15)], [10])                                                     # 1 of 1
b = episode(400, [(10, 10 + W + 1), (140, 160), (200, 200 + W + 1)], [10, 150, 200])   # 0 of 2, 1 while down
c = episode(400, [], [350])                                                            # cut
g = M.aggregate([a, b, c])
check("recovery pooled over pushes, not averaged over episodes",
      (g["pushes_valid"], g["pushes_unrecoverable"], g["pushes_cut"]) == (3, 1, 1)
      and np.isclose(g["recovery_rate"], 1 / 3), f'{g["recovery_rate"]} (per-episode mean would be 0.5)')
check("left / came back / first push pooled", (g["pushes_left"], g["pushes_came_back"], g["pushes_first_valid"],
      g["pushes_first_recovered"]) == (3, 1, 2, 1), g)

print("\n--- run_episode(zero_push=True) ---")


class FakeEnv:
    """Three steps, one push at step 1; the speed the env would apply is what the reward reports."""
    def reset(self, seed=None):
        self.t, self._push_vel = 0, np.array([[0.3, 0.4]])
        return 0

    def step(self, action):
        self.t += 1
        pushed = self.t == 2
        r = float(np.hypot(*self._push_vel[0])) if pushed else 0.0
        return 0, r, self.t == 3, {"trunk_height": 0.1, "terms": {}, "fallen": False, "upright_cos": 1.0, "pushed": pushed}


on, off = (M.run_episode(FakeEnv(), lambda o: 0, zero_push=z) for z in (False, True))
check("same schedule, zero speed", np.isclose(on["return"], 0.5) and off["return"] == 0.0 and on["pushes"] == off["pushes"] == 1)

print()
if FAILED:
    print(f"{len(FAILED)} FAILED: " + ", ".join(FAILED))
    raise SystemExit(1)
print("all metrics checks passed")
