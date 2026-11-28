"""
test_core.py - smoke test of the alert logic on a SIMULATED scene (no models, no data needed).

Scene (30 s, 10 fps, user walking at 1.2 m/s toward the scene):
  A  person straight ahead, starts 18 m away                -> should become critical, once
  B  car in the right lane (4 m to the side), passing        -> should never be critical
  C  person 1.0 m to the left, starts 12 m away              -> in/near the walking corridor
Box heights get 5% random noise, as a real detector would produce.

This is a sanity check of the logic, NOT evidence of performance. Run:  python test_core.py
"""
import random
from assist_core import Baseline, Config, Det, Pipeline

random.seed(1)
cfg = Config()
FPS, T_END = 10, 30.0
OBJ = [  # name, class, true_height, width/height, X (m), Z0 (m), closing speed (m/s)
    ("A", "person", 1.72, 0.40, 0.0, 18.0, 1.2),
    ("B", "car", 1.50, 1.20, 4.0, 30.0, 3.0),
    ("C", "person", 1.72, 0.40, -1.0, 12.0, 1.2),
]


def detections(t):
    out = []
    for name, cls, H, wr, X, Z0, v in OBJ:
        Z = Z0 - v * t
        if Z < 1.0:
            continue
        h = cfg.fy * H / Z * (1 + random.gauss(0, 0.05))
        bottom = cfg.cy + cfg.fy * 1.65 / Z
        top = bottom - h
        u = cfg.cx + X * cfg.fx / Z
        box = (u - wr * h / 2, max(0.0, top), u + wr * h / 2, min(float(cfg.height), bottom))
        if box[3] - box[1] > 5:
            out.append(Det(cls, box, 0.9))
    return out


pipe, base = Pipeline(cfg), Baseline(cfg)
prop, bas, crit_first = [], [], {}
for i in range(int(T_END * FPS)):
    t = i / FPS
    dets = detections(t)
    res = pipe.step(t, dets)
    bmsg, mentions, _ = base.step(t, dets)
    if res.message:
        prop.append((t, res.alert_level, res.message))
    if bmsg:
        bas.append((t, mentions, bmsg))

print("PROPOSED alerts")
for t, lvl, m in prop:
    print(f"  t={t:5.1f}s  [{lvl:8}] {m}")
print(f"\nBASELINE: {len(bas)} announcements, {sum(m for _, m, _ in bas)} object mentions; first 3:")
for t, n, m in bas[:3]:
    print(f"  t={t:5.1f}s  {m}")

print(f"\nSUMMARY (30 s): proposed {len(prop)} alerts ({len(prop) * 2}/min), "
      f"baseline {len(bas)} announcements ({len(bas) * 2}/min)")
print("NOTE: this toy scene has only 3 objects, so alert COUNTS say nothing about the real advantage;")
print("      the comparison that matters is on real sequences (cluttered scenes), not here.")

crit = [(t, m) for t, l, m in prop if l == "critical"]
print("critical alerts:", len(crit))

# logic checks (properties of the design, not performance claims)
assert crit, "approaching person in path should trigger a critical alert"
assert not any("Car" in m and l == "critical" for _, l, m in prop), "car in side lane should not be critical"
first_crit_dist = float(crit[0][1].split("about ")[-1].split(" ")[0]) if "about" in crit[0][1] else None
assert first_crit_dist is None or first_crit_dist >= 2.0, "first critical alert should come before the person is very close"
times = [t for t, _, _ in prop]
assert all(b - a >= 0.5 - 1e-9 for a, b in zip(times, times[1:])), "alerts closer than 0.5 s apart"
print("checks passed")