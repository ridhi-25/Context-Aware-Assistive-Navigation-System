"""
test_regression.py - regression tests for two defects found in the demo log of KITTI sequence 0019.

Defect 1: a critical hazard (person ~2.5 m ahead, TTC 1.4 s) was never announced because a medium alert
          about a DIFFERENT person had been spoken 0.3 s earlier and the speaking gap blocked it.
Defect 2: the IoU tracker created ~230 track IDs in 20 s, restarting track age and delaying alerts.

Run:  python test_regression.py        (no models or data needed)
"""
import math
import random

from assist_core import Config, Det, Pipeline, SimpleTracker

cfg = Config()


def person_box(X, Z, H=1.72, wr=0.40):
    h = cfg.fy * H / Z
    bottom = cfg.cy + cfg.fy * 1.65 / Z
    u = cfg.cx + X * cfg.fx / Z
    return (u - wr * h / 2, max(0.0, bottom - h), u + wr * h / 2, min(float(cfg.height), bottom))


# ------------------------------------------------------------------ defect 1
def test_critical_not_blocked_by_recent_alert():
    pipe = Pipeline(cfg)
    alerts = []
    for i in range(40):
        t = i / 10
        dets = []
        if t >= 1.0:
            dets.append(Det("person", person_box(-1.0, 5.5), 0.9))        # P1: appears at 1.0 s, medium alert ~1.2 s
        if t >= 1.3:
            dets.append(Det("person", person_box(0.0, 2.5), 0.9))         # P2: appears 0.3 s later, close, in the path
        res = pipe.step(t, dets)
        if res.message:
            alerts.append((t, res.alert_level, res.message))
    print("alerts:", alerts)
    p1 = [a for a in alerts if a[1] == "medium"]
    crit = [a for a in alerts if a[1] == "critical" and "ahead" in a[2]]
    assert p1, "expected a medium alert about the steady person"
    assert crit, "expected a critical alert about the person who appeared in the path"
    assert crit[0][0] - 1.3 <= 0.35, f"critical alert came too late: {crit[0][0] - 1.3:.1f} s after appearance"
    print("defect 1 test passed: critical alert", round(crit[0][0] - 1.3, 1), "s after the hazard appeared")


# ------------------------------------------------------------------ defect 2
def count_ids(box_sequence, cls="person"):
    tr = SimpleTracker()
    ids = set()
    for boxes in box_sequence:
        dets = [Det(cls, b, 0.9) for b in boxes]
        ids.update(tid for tid, _ in tr.update(dets))
    return len(ids)


def test_fast_growing_box_keeps_one_id():
    seq, Z = [], 9.0
    for _ in range(9):                 # ~22% distance drop per frame: box height grows ~28% per frame
        seq.append([person_box(0.3, Z)])
        Z *= 0.78
    n = count_ids(seq)
    assert n == 1, f"fast-growing box produced {n} IDs"
    print("fast approach: 1 ID (ok)")


def test_jittery_small_box_keeps_few_ids():
    random.seed(0)
    seq = []
    for i in range(60):
        x0, y0, x1, y1 = person_box(1.0, 30.0)                              # tiny far person (~40 px tall)
        dx, dy = random.gauss(0, 5), random.gauss(0, 4)
        scale = 1 + random.gauss(0, 0.08)
        w, h = (x1 - x0) * scale, (y1 - y0) * scale
        cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        seq.append([] if i in (20, 21, 40) else [box])                      # a few missed detections
    n = count_ids(seq)
    assert n <= 2, f"jittery small box produced {n} IDs"
    print(f"jittery far person: {n} ID(s) (ok)")


def test_two_people_not_merged():
    seq = []
    for i in range(30):
        seq.append([person_box(-2.0 + 0.05 * i, 12.0), person_box(2.0 - 0.05 * i, 8.0)])
    n = count_ids(seq)
    assert n == 2, f"two separate people produced {n} IDs"
    print("two people: 2 IDs (ok)")


if __name__ == "__main__":
    test_critical_not_blocked_by_recent_alert()
    test_fast_growing_box_keeps_one_id()
    test_jittery_small_box_keeps_few_ids()
    test_two_people_not_merged()
    print("all regression tests passed")