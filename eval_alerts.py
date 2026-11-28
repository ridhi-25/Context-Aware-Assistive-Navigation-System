"""
eval_alerts.py  -  alert quality on KITTI: does the system warn about real hazards, and how noisily?

WHAT IT DOES
  1. Detections: YOLO is run ONCE per sequence and cached (results\\cache), so every later run is fast.
  2. Ground-truth HAZARD EVENTS are built from the KITTI labels (distance = nearest visible face):
       Definition A (position only):  |x| <= 1.2 m and face distance <= H (8 m; also 6 m and 10 m) for >= 5 consecutive frames
       Definition B (position + closing speed): |x| <= 1.2 m and (face distance <= 3 m, or time-to-contact <= 3 s with
                    closing speed > 0.3 m/s and distance <= 15 m) for >= 3 consecutive frames
     Note: KITTI is filmed from a moving car, so closing speeds are those of a car, not a walker.
  3. Systems are run on the SAME detections and their alerts are linked to ground-truth objects (IoU >= 0.5):
       baseline_all      announce every detection within 10 m once a second (Paper-8 style)
       baseline_nearest  announce only the nearest detection within 8 m every 2 s (a simple stronger baseline)
       proposed          the full pipeline in assist_core.py (parameters FIXED in advance)
       abl_*             proposed minus one component (no smoothing / no ranking / no cooldown / no TTC / distance only)
  4. Metrics per system and definition, with 95% confidence intervals bootstrapped over SEQUENCES:
       recall            hazard events that received an alert from 5 s before the event until its end
       timely recall     ... whose first alert came before the object reached 3 m (or before the event ended)
       close timely      same, only for events where the object came within 3 m (the imminent hazards)
       median lead (s)   time between first alert and that critical moment (negative = too late)
       alerts/min        spoken object mentions per minute;  false/min = mentions about a real object with no hazard
                         within the next 5 s;  unmatched/min = mentions about detections no GT object corresponds to
                         (KITTI does not label everything, so these are not all errors)
       redundant         share of mentions about an object that was already mentioned in the previous 5 s
       words/min         speech load

PARAMETERS ARE NOT TUNED HERE. Use --split tune (even sequences) for --sensitivity and --sweep, then run the
frozen defaults ONCE with --split test (odd sequences).

USAGE (from C:\\datasets, next to the other scripts)
    python eval_alerts.py --split test --out results_alerts_test
    python eval_alerts.py --split tune --sensitivity --out results_alerts_tune
    python eval_alerts.py --split tune --sweep --out results_alerts_tune
    python eval_alerts.py --detector gt-noisy --root <fake data>        (self-test, no YOLO)
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
from collections import defaultdict
from types import SimpleNamespace

from assist_core import HEIGHT_PRIOR, LABELS, Baseline, Config, Det, Pipeline
from eval_cues import gt_distance
from eval_detector import build_detector, match
from kitti_prepare import DEFAULT_ROOT, get_paths, list_frames, read_calib, read_labels

GT_CLASSES = ("Pedestrian", "Cyclist", "Car", "Van", "Truck")
DT = 0.1
CORRIDOR = 1.2          # m, lateral half-width used for GT hazards (wider than the 0.9 m system corridor on purpose)
PRE_WINDOW = 5.0        # s before an event starts in which an alert still counts as a warning
DEFS = {                # name -> (kind, distance H, minimum run length in frames)
    "A8": ("A", 8.0, 5), "A6": ("A", 6.0, 5), "A10": ("A", 10.0, 5), "B": ("B", None, 3),
}
SYSTEMS = {
    "baseline_all": ("baseline", {}),
    "baseline_nearest": ("nearest", {}),
    "proposed": ("pipeline", {}),
    "proposed_calibrated": ("pipeline", {"car_height_calibration": True}),
    "abl_width_1_2": ("pipeline", {"path_half_width": 1.2}),
    "abl_width_1_5": ("pipeline", {"path_half_width": 1.5}),
    "abl_width_1_8": ("pipeline", {"path_half_width": 1.8}),
    "abl_no_smooth": ("pipeline", {"smooth": False}),
    "abl_no_rank": ("pipeline", {"rank_alerts": False}),
    "abl_no_cooldown": ("pipeline", {"cooldown": 0.0, "critical_repeat": 0.0, "global_gap": 0.0}),
    "abl_no_ttc": ("pipeline", {"risk_mode": "no_ttc"}),
    "abl_distance_only": ("pipeline", {"risk_mode": "distance_only"}),
}
SENSITIVITY = {"d_far": [10.0, 20.0], "ttc_max": [4.0, 8.0], "critical_dist": [2.0, 4.0],
               "path_half_width": [0.7, 1.2], "cooldown": [2.0, 8.0]}
SWEEP = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]      # medium threshold; critical = medium + 0.25


# ---------------------------------------------------------------------------- baseline #2
class NearestBaseline:
    """Announce only the nearest detection within range, every `interval` seconds (raw, unsmoothed distance)."""

    def __init__(self, cfg, interval=2.0, rng=8.0):
        self.cfg, self.interval, self.rng = cfg, interval, rng
        self.last, self.mentioned = -1e9, []

    def step(self, t, dets):
        c = self.cfg
        self.mentioned = []
        if t - self.last < self.interval - 1e-9:
            return None
        best = None
        for d in dets:
            if d.cls not in HEIGHT_PRIOR:
                continue
            h = d.box[3] - d.box[1]
            if h < c.min_box_px:
                continue
            z = c.fy * HEIGHT_PRIOR[d.cls] / h
            if z <= self.rng and (best is None or z < best[0]):
                best = (z, d)
        if best is None:
            return None
        self.last = t
        z, d = best
        self.mentioned = [(d.cls, d.box)]
        return f"{LABELS[d.cls]} {round(z)} {'meter' if round(z) == 1 else 'meters'}"


# ---------------------------------------------------------------------------- data loading
def load_sequence(P, seq, a):
    objs = [o for o in read_labels(os.path.join(P["lab"], seq + ".txt")) if o["cls"] in GT_CLASSES]
    by_frame, tracks = defaultdict(list), defaultdict(dict)
    for o in objs:
        by_frame[o["frame"]].append(o)
        tracks[o["track_id"]][o["frame"]] = o
    cal = read_calib(os.path.join(P["cal"], seq + ".txt"))
    files = list_frames(P["img"], seq)
    nframes = len(files) if files else (max(by_frame) + 1 if by_frame else 0)
    if a.max_frames:
        nframes = min(nframes, a.max_frames)
    size = (1242, 375)
    if files:
        import cv2
        im = cv2.imread(files[0])
        size = (im.shape[1], im.shape[0])
    return {"seq": seq, "by_frame": by_frame, "tracks": tracks, "cal": cal, "files": files,
            "nframes": nframes, "size": size}


def get_detections(S, a):
    """Cached detections: {frame: [(cls, box, conf)]}. YOLO runs only if the cache file is missing."""
    tag = f"{a.detector}_{os.path.basename(a.weights)}_{a.imgsz}_{a.conf}" + (f"_n{a.noise}" if a.detector == "gt-noisy" else "")
    os.makedirs(a.cache_dir, exist_ok=True)
    path = os.path.join(a.cache_dir, f"dets_{S['seq']}_{tag}.json")
    if os.path.isfile(path):
        with open(path) as f:
            raw = json.load(f)
        return {int(k): [(c, tuple(b), s) for c, b, s in v] for k, v in raw.items()}
    ns = SimpleNamespace(detector=a.detector, weights=a.weights, conf=a.conf, imgsz=a.imgsz, noise=a.noise)
    detector = build_detector(ns)
    need_img = a.detector == "yolo"
    import cv2
    out = {}
    print(f"  running detector on sequence {S['seq']} ({S['nframes']} frames) ...", flush=True)
    for f in range(S["nframes"]):
        img = cv2.imread(S["files"][f]) if need_img else None
        out[f] = [(c, tuple(float(v) for v in b), float(s)) for c, b, s in detector(img, S["by_frame"].get(f, []))]
        if need_img and f % 200 == 199:
            print(f"    frame {f + 1}/{S['nframes']}", flush=True)
    with open(path, "w") as fh:
        json.dump({str(k): [[c, list(b), s] for c, b, s in v] for k, v in out.items()}, fh)
    return out


# ---------------------------------------------------------------------------- ground-truth hazard events
def hazard_events(S, name):
    kind, H, min_len = DEFS[name]
    events = []
    for gid, frames in S["tracks"].items():
        d = {f: gt_distance(o, "face") for f, o in frames.items()}
        flag = {}
        for f, o in frames.items():
            ok = abs(o["x"]) <= CORRIDOR and o["depth"] > 0 and d[f] >= 0.5
            if ok and kind == "A":
                ok = d[f] <= H
            elif ok:
                v = -(d[f] - d[f - 5]) / (5 * DT) if (f - 5) in d else None
                ok = d[f] <= 3.0 or (v is not None and v > 0.3 and d[f] <= 15.0 and d[f] / v <= 3.0)
            flag[f] = ok
        run = []
        for f in sorted(frames) + [None]:
            if f is not None and flag.get(f) and (not run or f == run[-1] + 1):
                run.append(f)
                continue
            if len(run) >= min_len:
                close = [g for g in run if d[g] <= 3.0]
                ftc = close[0] if close else run[-1]
                events.append({"gid": gid, "cls": frames[run[0]]["cls"], "t0": run[0] * DT, "t1": run[-1] * DT,
                               "tc": ftc * DT, "reaches3": bool(close)})
            run = [f] if (f is not None and flag.get(f)) else []
    return events


# ---------------------------------------------------------------------------- running systems
def link(gts, items):
    """Map detection index -> GT track id for a list of (cls, box) items."""
    if not gts or not items:
        return {}
    pairs = match(gts, [(c, b, 1.0) for c, b in items], 0.5)
    return {bi: o["track_id"] for o, bi in pairs if bi is not None}


def run_system(kind, overrides, S, dets_by_frame):
    cal, (w, h) = S["cal"], S["size"]
    cfg = Config(fx=cal["fx"], fy=cal["fy"], cx=cal["cx"], cy=cal["cy"], width=w, height=h, dt=DT)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    pipe = Pipeline(cfg) if kind == "pipeline" else None
    base = Baseline(cfg) if kind == "baseline" else NearestBaseline(cfg) if kind == "nearest" else None
    mentions, utter = [], []                   # (t, gid or None, level) ; (t, words)
    for f in range(S["nframes"]):
        t = f * DT
        dets = [Det(c, b, s) for c, b, s in dets_by_frame.get(f, [])]
        gts = S["by_frame"].get(f, [])
        if pipe:
            res = pipe.step(t, dets)
            if res.alerts:
                items = [(o.cls, o.box) for o in res.objs]
                lk = link(gts, items)

                for alert in res.alerts:
                    idx = next(
                        (i for i, o in enumerate(res.objs) if o.tid == alert["tid"]),
                        None
                    )

                    mentions.append((
                        t,
                        lk.get(idx) if idx is not None else None,
                        alert["level"]
                    ))

                    utter.append((t, len(alert["message"].split())))

            elif res.message:
                items = [(o.cls, o.box) for o in res.objs]
                lk = link(gts, items)
                idx = [i for i, o in enumerate(res.objs) if o.tid == res.alert_tid]
                mentions.append((t, lk.get(idx[0]) if idx else None, res.alert_level))
                utter.append((t, len(res.message.split())))
        else:
            msg = base.step(t, dets)
            if kind == "baseline":
                msg = msg[0]
            if msg:
                lk = link(gts, base.mentioned)
                for i in range(len(base.mentioned)):
                    mentions.append((t, lk.get(i), "mention"))
                utter.append((t, len(msg.split())))
    return {"mentions": mentions, "utter": utter, "minutes": S["nframes"] * DT / 60.0}


# ---------------------------------------------------------------------------- scoring
def score(run, events):
    by_gid = defaultdict(list)
    for t, gid, _ in run["mentions"]:
        if gid is not None:
            by_gid[gid].append(t)
    st = {"events": len(events), "warned": 0, "timely": 0, "close_events": 0, "close_timely": 0, "leads": []}
    for e in events:
        cand = [t for t in by_gid.get(e["gid"], []) if e["t0"] - PRE_WINDOW <= t <= e["t1"]]
        first = min(cand) if cand else None
        timely = first is not None and first <= e["tc"] + 1e-9
        st["warned"] += first is not None
        st["timely"] += timely
        if e["reaches3"]:
            st["close_events"] += 1
            st["close_timely"] += timely
        if first is not None:
            st["leads"].append(e["tc"] - first)
    by_gid_events = defaultdict(list)
    for e in events:
        by_gid_events[e["gid"]].append(e)
    false = unmatched = matched = redundant = 0
    last_t = {}
    for t, gid, _ in sorted(run["mentions"], key=lambda m: m[0]):
        if gid is None:
            unmatched += 1
            continue
        matched += 1
        if gid in last_t and t - last_t[gid] <= PRE_WINDOW:
            redundant += 1
        last_t[gid] = t
        if not any(e["t0"] - PRE_WINDOW <= t <= e["t1"] for e in by_gid_events.get(gid, [])):
            false += 1
    st.update({"mentions": len(run["mentions"]), "false": false, "unmatched": unmatched, "matched": matched,
               "redundant": redundant, "utter": len(run["utter"]), "words": sum(w for _, w in run["utter"]),
               "minutes": run["minutes"]})
    return st


def metrics(stats):
    S = lambda k: sum(s[k] for s in stats)
    ev, mins = S("events"), S("minutes")
    nan = float("nan")
    leads = [x for s in stats for x in s["leads"]]
    return {"events": ev,
            "recall": S("warned") / ev if ev else nan,
            "timely_recall": S("timely") / ev if ev else nan,
            "close_events": S("close_events"),
            "close_timely_recall": S("close_timely") / S("close_events") if S("close_events") else nan,
            "median_lead_s": statistics.median(leads) if leads else nan,
            "alerts_per_min": S("mentions") / mins if mins else nan,
            "false_per_min": S("false") / mins if mins else nan,
            "unmatched_per_min": S("unmatched") / mins if mins else nan,
            "redundant_frac": S("redundant") / S("matched") if S("matched") else nan,
            "utterances_per_min": S("utter") / mins if mins else nan,
            "words_per_min": S("words") / mins if mins else nan}


def bootstrap(stats, n=1000, seed=0):
    rng = random.Random(seed)
    keys = list(metrics(stats))
    draws = {k: [] for k in keys}
    for _ in range(n):
        m = metrics([stats[rng.randrange(len(stats))] for _ in stats])
        for k in keys:
            if not math.isnan(m[k]):
                draws[k].append(m[k])
    ci = {}
    for k, v in draws.items():
        v.sort()
        ci[k] = (v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]) if len(v) > 20 else (float("nan"), float("nan"))
    return ci


# ---------------------------------------------------------------------------- reporting
def fmt(x, ci=None, pct=False, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:.{nd}f}")
    return f(x) + (f" [{f(ci[0])}-{f(ci[1])}]" if ci and not math.isnan(ci[0]) else "")


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'system':<19}{'recall':>17}{'timely':>17}{'close timely (n)':>20}{'lead s':>8}"
          f"{'alerts/min':>17}{'false/min':>16}{'unmatched/min':>14}{'redund.':>9}{'words/min':>11}")
    for name, m, ci in rows:
        print(f"{name:<19}{fmt(m['recall'], ci['recall'], True):>17}{fmt(m['timely_recall'], ci['timely_recall'], True):>17}"
              f"{fmt(m['close_timely_recall'], None, True) + ' (' + str(m['close_events']) + ')':>20}"
              f"{fmt(m['median_lead_s'], None, False, 1):>8}{fmt(m['alerts_per_min'], ci['alerts_per_min'], False, 1):>17}"
              f"{fmt(m['false_per_min'], ci['false_per_min'], False, 1):>16}{fmt(m['unmatched_per_min'], None, False, 1):>14}"
              f"{fmt(m['redundant_frac'], None, True):>9}{fmt(m['words_per_min'], None, False, 0):>11}")


# ---------------------------------------------------------------------------- main
def evaluate(seqdata, dets, systems, defs, bs=True):
    """Return {(system, def): (metrics, ci, n_events)} for the given systems and definitions."""
    events = {(S["seq"], d): hazard_events(S, d) for S in seqdata for d in defs}
    out = {}
    for name, (kind, ov) in systems.items():
        runs = [run_system(kind, ov, S, dets[S["seq"]]) for S in seqdata]
        for d in defs:
            stats = [score(r, events[(S["seq"], d)]) for r, S in zip(runs, seqdata)]
            m = metrics(stats)
            ci = bootstrap(stats) if bs else {k: (float("nan"), float("nan")) for k in m}
            out[(name, d)] = (m, ci)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--split", choices=["all", "tune", "test"], default="test")
    ap.add_argument("--seq", nargs="*", help="only these sequences (overrides --split)")
    ap.add_argument("--max-frames", type=int, default=0, help="limit frames per sequence (0 = all)")
    ap.add_argument("--detector", choices=["yolo", "gt-noisy"], default="yolo")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--cache-dir", default=os.path.join("results", "cache"))
    ap.add_argument("--out", default="results_alerts")
    ap.add_argument("--sensitivity", action="store_true", help="vary one alert parameter at a time (use --split tune)")
    ap.add_argument("--sweep", action="store_true", help="trade-off curve over the medium threshold (use --split tune)")
    ap.add_argument("--no-ablations", action="store_true")
    a = ap.parse_args(argv)

    P = get_paths(a.root)
    all_seqs = sorted(f[:-4] for f in os.listdir(P["lab"]) if f.endswith(".txt"))
    if a.seq:
        seqs = a.seq
    elif a.split == "tune":
        seqs = [s for s in all_seqs if int(s) % 2 == 0]
    elif a.split == "test":
        seqs = [s for s in all_seqs if int(s) % 2 == 1]
    else:
        seqs = all_seqs
    print(f"split={a.split} sequences={len(seqs)} detector={a.detector} weights={a.weights}@{a.imgsz} conf={a.conf}")
    print("Hazard definitions (fixed in advance): A = |x|<=1.2 m and face distance <= H (8 m; 6 and 10 m as sensitivity) "
          "for >=5 frames; B = |x|<=1.2 m and (distance <= 3 m or time-to-contact <= 3 s) for >=3 frames.")
    print(f"Warning window: from {PRE_WINDOW:.0f} s before an event starts until it ends. Distances = nearest visible face.\n")

    seqdata = [load_sequence(P, s, a) for s in seqs]
    dets = {S["seq"]: get_detections(S, a) for S in seqdata}
    total_min = sum(S["nframes"] for S in seqdata) * DT / 60
    print(f"evaluated {sum(S['nframes'] for S in seqdata)} frames = {total_min:.1f} minutes of video\n")

    rows_csv = []

    def dump(out, tag=""):
        for (sysname, d), (m, ci) in out.items():
            for k, v in m.items():
                lo, hi = ci.get(k, (float("nan"), float("nan")))
                rows_csv.append({"experiment": tag or "main", "system": sysname, "definition": d,
                                 "metric": k, "value": v, "ci_lo": lo, "ci_hi": hi})

    # ---- main comparison
    systems = {k: v for k, v in SYSTEMS.items() if not (a.no_ablations and k.startswith("abl_"))}
    out = evaluate(seqdata, dets, systems, list(DEFS))
    dump(out)
    for d in DEFS:
        print_table(f"=== Hazard definition {d} ===", [(n, *out[(n, d)]) for n in systems])

    # ---- sensitivity of the proposed system (parameters changed ONE at a time)
    if a.sensitivity:
        print("\n=== SENSITIVITY of the proposed system (one parameter changed at a time) - for analysis, NOT for choosing parameters on test data ===")
        sens_out = {}
        base_ov = {}
        sens_systems = {"proposed(default)": ("pipeline", {})}
        for key, vals in SENSITIVITY.items():
            for v in vals:
                sens_systems[f"{key}={v}"] = ("pipeline", {key: v})
        sens_out = evaluate(seqdata, dets, sens_systems, ["A8", "B"], bs=False)
        dump(sens_out, "sensitivity")
        for d in ("A8", "B"):
            print_table(f"--- definition {d} ---", [(n, *sens_out[(n, d)]) for n in sens_systems])

    # ---- trade-off curve
    if a.sweep:
        print("\n=== TRADE-OFF CURVE: proposed system over the medium-risk threshold (critical = medium + 0.25). Default = 0.30 ===")
        sweep_systems = {f"medium_thr={v:.2f}": ("pipeline", {"medium_thr": v, "critical_thr": v + 0.25}) for v in SWEEP}
        sw = evaluate(seqdata, dets, sweep_systems, ["A8", "B"], bs=False)
        dump(sw, "sweep")
        for d in ("A8", "B"):
            print_table(f"--- definition {d} (baselines for reference are in the main table) ---",
                        [(n, *sw[(n, d)]) for n in sweep_systems])

    csv_path = a.out + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "system", "definition", "metric", "value", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(rows_csv)
    print(f"\nSaved {csv_path}")
    print("Remember: report both definitions, say which sequences were used, and do not tune on the test split.")
    return out


if __name__ == "__main__":
    main()