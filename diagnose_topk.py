"""
diagnose_topk.py — Top-K alert-selection diagnostic for KITTI sequence 0019.

Investigates whether the top_k=2 restriction in assist_core.py contributes to
missed hazard warnings, by comparing four strategies:
  - top_k=2  (current production setting)
  - top_k=3
  - top_k=5
  - no_top_k (unlimited; rank_alerts=False)

This is a COUNTERFACTUAL diagnostic only.  It does NOT modify any existing
source file, and its results are NOT a new held-out test score.

Outputs:
  topk_frame_diagnostic.csv    — per-frame, per-object breakdown (frames 330-375)
  topk_event_comparison.csv    — per GT hazard event, per strategy
  topk_strategy_summary.csv    — aggregate table across the four strategies
"""

import copy
import csv
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
sys.path.insert(0, r"C:\urop_project")

from assist_core import Config, Det, FrameResult, Pipeline, RANK, HEIGHT_PRIOR, TrackState
from eval_alerts import (
    DT, GT_CLASSES, PRE_WINDOW, CORRIDOR, DEFS,
    hazard_events, link, score,
)
from eval_cues import gt_distance
from eval_detector import COMPAT, match
from kitti_prepare import get_paths, read_calib, read_labels

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ROOT      = r"C:\datasets\kitti_tracking"
SEQ       = "0019"
CACHE     = r"C:\urop_project\results\cache\dets_0019_yolo_yolov8s.pt_640_0.25.json"
FOCUS_FRAMES = range(330, 376)
GT_PEDS   = {34, 37, 39, 41}

STRATEGIES = [
    ("top_k=2",  {"rank_alerts": True,  "top_k": 2}),
    ("top_k=3",  {"rank_alerts": True,  "top_k": 3}),
    ("top_k=5",  {"rank_alerts": True,  "top_k": 5}),
    ("no_top_k", {"rank_alerts": False}),
]

DEFS_TO_USE = ["A8", "B"]

OUT_FRAME  = r"C:\urop_project\topk_frame_diagnostic.csv"
OUT_EVENT  = r"C:\urop_project\topk_event_comparison.csv"
OUT_SUMM   = r"C:\urop_project\topk_strategy_summary.csv"

# ---------------------------------------------------------------------------
# 1.  Load GT labels and calib
# ---------------------------------------------------------------------------
print("Loading GT labels and calib …")
P        = get_paths(ROOT)
all_objs = read_labels(os.path.join(P["lab"], SEQ + ".txt"))
cal      = read_calib(os.path.join(P["cal"], SEQ + ".txt"))

by_frame = defaultdict(list)
tracks   = defaultdict(dict)
for o in all_objs:
    by_frame[o["frame"]].append(o)
    if o["cls"] in GT_CLASSES:
        tracks[o["track_id"]][o["frame"]] = o

NFRAMES = max(by_frame.keys()) + 1
W, H    = 1242, 375
print(f"  GT frames: {NFRAMES}, unique tracks with GT class: {len(tracks)}")

S = {
    "seq":      SEQ,
    "by_frame": by_frame,
    "tracks":   tracks,
    "cal":      cal,
    "files":    [],
    "nframes":  NFRAMES,
    "size":     (W, H),
}

# ---------------------------------------------------------------------------
# 2.  Compute hazard events for definitions A8 and B
# ---------------------------------------------------------------------------
print("Computing GT hazard events …")
all_events = {d: hazard_events(S, d) for d in DEFS_TO_USE}
for d, evs in all_events.items():
    print(f"  Definition {d}: {len(evs)} events")
    for e in evs:
        print(f"    gid={e['gid']} cls={e['cls']} t0={e['t0']:.1f} t1={e['t1']:.1f} "
              f"tc={e['tc']:.1f} reaches3={e['reaches3']}")

# ---------------------------------------------------------------------------
# 3.  Load cached detections
# ---------------------------------------------------------------------------
print("Loading cached detections …")
with open(CACHE) as fh:
    raw = json.load(fh)
dets_by_frame = {int(k): [(c, tuple(b), s) for c, b, s in v] for k, v in raw.items()}
print(f"  Cache entries: {len(dets_by_frame)} frames")

# ---------------------------------------------------------------------------
# 4.  Helper: build Config from calib
# ---------------------------------------------------------------------------
def make_cfg(overrides: dict) -> Config:
    cfg = Config(fx=cal["fx"], fy=cal["fy"], cx=cal["cx"], cy=cal["cy"],
                 width=W, height=H, dt=DT)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg

# ---------------------------------------------------------------------------
# 5.  Instrumented pipeline run
#     Returns per-frame detail dicts (all frames) + standard mentions/utter
#     for scoring.
# ---------------------------------------------------------------------------
def run_instrumented(label, overrides):
    """
    Run the pipeline for all frames 0..NFRAMES-1 with the given config
    overrides.  Returns:
      frame_rows   — list of dicts for topk_frame_diagnostic.csv (focus frames only)
      run_dict     — {'mentions': [...], 'utter': [...], 'minutes': float}
                     compatible with eval_alerts.score()
    """
    cfg  = make_cfg(overrides)
    pipe = Pipeline(cfg)

    frame_rows = []
    mentions   = []
    utter      = []

    for f in range(NFRAMES):
        t    = f * DT
        dets = [Det(c, b, s) for c, b, s in dets_by_frame.get(f, [])]
        gts  = by_frame.get(f, [])

        # --- run the pipeline ---
        res = pipe.step(t, dets)

        # --- collect mentions / utter (same logic as run_system in eval_alerts) ---
        if res.alerts:
            items = [(o.cls, o.box) for o in res.objs]
            lk    = link(gts, items)
            for alert in res.alerts:
                idx = next((i for i, o in enumerate(res.objs)
                            if o.tid == alert["tid"]), None)
                mentions.append((t,
                                 lk.get(idx) if idx is not None else None,
                                 alert["level"]))
                utter.append((t, len(alert["message"].split())))
        elif res.message:
            items = [(o.cls, o.box) for o in res.objs]
            lk    = link(gts, items)
            idx   = [i for i, o in enumerate(res.objs) if o.tid == res.alert_tid]
            mentions.append((t, lk.get(idx[0]) if idx else None, res.alert_level))
            utter.append((t, len(res.message.split())))

        # --- per-object diagnostic rows (focus frames only) ---
        if f not in FOCUS_FRAMES:
            continue

        # GT objects in this frame, keyed by detection box for linking
        gt_items = [(o["cls"], (o["bbox"][0], o["bbox"][1], o["bbox"][2], o["bbox"][3]))
                    for o in gts]

        # Build a lookup: pipeline obj -> GT track_id via box IoU
        # We use link() just as eval_alerts does, but applied per-object.
        # link() takes gts (list of GT dicts) and items [(cls, box)].
        pipeline_items  = [(o.cls, o.box) for o in res.objs]
        pipeline_gt_map = link(gts, pipeline_items)   # {obj_index: gt_track_id}

        # risk_sorted is res.objs (already sorted by -risk in Pipeline.step)
        risk_sorted = res.objs

        # Determine which tids generated accepted alerts this frame
        accepted_tids = {a["tid"] for a in res.alerts}

        # For every tracked object, determine its rejection reason
        for rank_idx, o in enumerate(risk_sorted):
            st            = pipe.states.get(o.tid)
            in_top_k      = True  # default for no_top_k strategy
            top_k_val     = overrides.get("top_k", None)
            rank_alerts   = overrides.get("rank_alerts", True)

            if rank_alerts and top_k_val is not None:
                in_top_k = rank_idx < top_k_val
            elif not rank_alerts:
                in_top_k = True   # unlimited

            # --- Rejection reason (following Pipeline.step() order) ---
            rejection = _rejection_reason(o, st, t, pipe, cfg,
                                          rank_idx, top_k_val, rank_alerts,
                                          pipe.last_spoken)  # last_spoken is AFTER this frame
            # Note: pipe.last_spoken was updated inside pipe.step(); we use it
            # to represent the global gap state *before* this frame by
            # re-running that check inside _rejection_reason with the
            # pre-frame value.  Since we can't rewind, we report
            # accepted_tids directly for accepted objects.
            if o.tid in accepted_tids:
                rejection = "ALERT_ACCEPTED"

            gt_tid = pipeline_gt_map.get(
                next((i for i, ob in enumerate(risk_sorted) if ob.tid == o.tid), None)
            )

            frame_rows.append({
                "frame":          f,
                "t":              round(t, 2),
                "strategy":       label,
                "pipeline_tid":   o.tid,
                "gt_track_id":    gt_tid if gt_tid is not None else "",
                "cls":            o.cls,
                "Z":              round(o.Z, 3),
                "X":              round(o.X, 3),
                "ttc":            round(o.ttc, 2) if o.ttc is not None else "",
                "risk":           round(o.risk, 4),
                "level":          o.level,
                "track_age":      st.age if st else 0,
                "risk_rank":      rank_idx + 1,
                "in_top_k":       in_top_k,
                "rejection_reason": rejection,
                "alert_accepted": o.tid in accepted_tids,
            })

    run_dict = {
        "mentions": mentions,
        "utter":    utter,
        "minutes":  NFRAMES * DT / 60.0,
    }
    return frame_rows, run_dict


def _rejection_reason(o, st, t, pipe, cfg,
                       rank_idx, top_k_val, rank_alerts, last_spoken_global):
    """
    Reproduce the Pipeline.step() gating logic to assign a rejection label,
    following the actual execution order in Pipeline.step():
      1. Top-K candidate pool gating (happens before any per-object check).
      2. Low-risk / level check (RANK[level] < 1).
      3. Track-age check.
      4. Per-track cooldown (_alertable).
      5. Global gap.
    'last_spoken_global' should be the value of pipe.last_spoken *before*
    any alert is accepted in this frame; since we're post-step we approximate
    by checking accepted_tids at the call site.
    """
    # 1. Excluded by top-K — the candidate pool is built BEFORE any per-object
    #    evaluation, so this gate fires first regardless of risk level.
    if rank_alerts and top_k_val is not None and rank_idx >= top_k_val:
        return "EXCLUDED_BY_TOP_K"

    # 2. Low risk (below medium threshold)
    if RANK[o.level] < 1:
        return "LOW_RISK"

    # 3. Track too young
    need_age = cfg.min_age_critical if o.level == "critical" else cfg.min_updates
    if st is None or st.age < need_age:
        return "TRACK_TOO_YOUNG"

    # 4. Alertable (cooldown / escalation)
    if not pipe._alertable(o, st, t):
        return "BLOCKED_BY_ALERT_COOLDOWN"

    # 5. Global gap — we can only approximate because pipe.last_spoken is
    #    already updated.  We label remaining candidates conservatively.
    new_or_escalated = (st.last_alert_t < -1e8 or RANK[o.level] > st.last_alert_rank)
    gap = ((0.0 if new_or_escalated else 0.5)
           if o.level == "critical" else cfg.global_gap)
    # Use last_spoken_global as the best available pre-frame approximation.
    if t - last_spoken_global < gap:
        return "BLOCKED_BY_GLOBAL_GAP"

    return "ALERT_ACCEPTED"

# ---------------------------------------------------------------------------
# 6.  Run all strategies
# ---------------------------------------------------------------------------
all_frame_rows = []
all_run_dicts  = {}

for label, overrides in STRATEGIES:
    print(f"Running strategy: {label} …")
    frame_rows, run_dict = run_instrumented(label, overrides)
    all_frame_rows.extend(frame_rows)
    all_run_dicts[label] = run_dict
    n_acc = sum(1 for m in run_dict["mentions"])
    print(f"  Accepted alert mentions: {n_acc}  |  "
          f"utterances: {len(run_dict['utter'])}")

# ---------------------------------------------------------------------------
# 7.  Compute scores per strategy × definition
# ---------------------------------------------------------------------------
print("Scoring strategies …")
scored = {}   # (label, defn) -> score dict
for label, _ in STRATEGIES:
    for defn in DEFS_TO_USE:
        sc = score(all_run_dicts[label], all_events[defn])
        scored[(label, defn)] = sc

# ---------------------------------------------------------------------------
# 8.  Build topk_event_comparison.csv
# ---------------------------------------------------------------------------
print("Building topk_event_comparison.csv …")

# For each strategy, build: gt_track_id -> [alert_t, ...]
def build_by_gid(run_dict):
    bg = defaultdict(list)
    for t, gid, _ in run_dict["mentions"]:
        if gid is not None:
            bg[gid].append(t)
    return bg

event_rows = []
for label, _ in STRATEGIES:
    by_gid = build_by_gid(all_run_dicts[label])
    for defn in DEFS_TO_USE:
        for e in all_events[defn]:
            cand  = [t for t in by_gid.get(e["gid"], [])
                     if e["t0"] - PRE_WINDOW <= t <= e["t1"]]
            first = min(cand) if cand else None
            timely = first is not None and first <= e["tc"] + 1e-9
            event_rows.append({
                "strategy":     label,
                "definition":   defn,
                "gt_track_id":  e["gid"],
                "cls":          e["cls"],
                "event_t0":     round(e["t0"], 2),
                "event_t1":     round(e["t1"], 2),
                "event_tc":     round(e["tc"], 2),
                "reaches3":     e["reaches3"],
                "warned":       first is not None,
                "first_alert_t": round(first, 2) if first is not None else "",
                "timely":       timely,
                "lead_s":       round(e["tc"] - first, 2) if first is not None else "",
            })

event_fieldnames = ["strategy", "definition", "gt_track_id", "cls",
                    "event_t0", "event_t1", "event_tc", "reaches3",
                    "warned", "first_alert_t", "timely", "lead_s"]
with open(OUT_EVENT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=event_fieldnames)
    w.writeheader()
    w.writerows(event_rows)
print(f"  Written: {OUT_EVENT}  ({len(event_rows)} rows)")

# ---------------------------------------------------------------------------
# 9.  Build topk_strategy_summary.csv
# ---------------------------------------------------------------------------
print("Building topk_strategy_summary.csv …")

# baseline (top_k=2) alert counts per definition for delta columns
base_sc = {defn: scored[("top_k=2", defn)] for defn in DEFS_TO_USE}

summary_rows = []
for label, _ in STRATEGIES:
    for defn in DEFS_TO_USE:
        sc  = scored[(label, defn)]
        b   = base_sc[defn]
        n_ev  = sc["events"]
        n_warn = sc["warned"]
        n_tim  = sc["timely"]
        n_clo  = sc["close_events"]
        n_ctim = sc["close_timely"]
        leads  = sc["leads"]
        mins   = sc["minutes"]
        alerts_per_min  = round(sc["mentions"] / mins, 3) if mins else 0
        false_per_min   = round(sc["false"]    / mins, 3) if mins else 0
        words_per_min   = round(sc["words"]    / mins, 1) if mins else 0
        median_lead     = round(sorted(leads)[len(leads) // 2], 2) if leads else ""
        delta_alerts    = sc["mentions"] - b["mentions"]
        delta_false     = sc["false"]    - b["false"]

        summary_rows.append({
            "strategy":               label,
            "definition":             defn,
            "events":                 n_ev,
            "warned":                 n_warn,
            "recall":                 round(n_warn / n_ev, 3) if n_ev else 0,
            "timely":                 n_tim,
            "timely_recall":          round(n_tim / n_ev, 3) if n_ev else 0,
            "close_events":           n_clo,
            "close_timely":           n_ctim,
            "close_timely_recall":    round(n_ctim / n_clo, 3) if n_clo else "",
            "median_lead_s":          median_lead,
            "total_mentions":         sc["mentions"],
            "alerts_per_min":         alerts_per_min,
            "false":                  sc["false"],
            "false_per_min":          false_per_min,
            "words_per_min":          words_per_min,
            "additional_alerts_vs_k2": delta_alerts,
            "additional_false_vs_k2":  delta_false,
        })

summary_fieldnames = [
    "strategy", "definition", "events",
    "warned", "recall", "timely", "timely_recall",
    "close_events", "close_timely", "close_timely_recall",
    "median_lead_s", "total_mentions", "alerts_per_min",
    "false", "false_per_min", "words_per_min",
    "additional_alerts_vs_k2", "additional_false_vs_k2",
]
with open(OUT_SUMM, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=summary_fieldnames)
    w.writeheader()
    w.writerows(summary_rows)
print(f"  Written: {OUT_SUMM}  ({len(summary_rows)} rows)")

# ---------------------------------------------------------------------------
# 10. Build topk_frame_diagnostic.csv
# ---------------------------------------------------------------------------
print("Building topk_frame_diagnostic.csv …")
frame_fieldnames = [
    "frame", "t", "strategy",
    "pipeline_tid", "gt_track_id", "cls",
    "Z", "X", "ttc", "risk", "level",
    "track_age", "risk_rank", "in_top_k",
    "rejection_reason", "alert_accepted",
]
with open(OUT_FRAME, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=frame_fieldnames)
    w.writeheader()
    w.writerows(all_frame_rows)
print(f"  Written: {OUT_FRAME}  ({len(all_frame_rows)} rows)")

# ---------------------------------------------------------------------------
# 11. Console summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STRATEGY × DEFINITION SUMMARY")
print("=" * 70)
hdr = f"{'Strategy':<12} {'Def':<4} {'Ev':>3} {'Wrn':>4} {'Rec':>5} "
hdr += f"{'Tim':>4} {'TRec':>5} {'Leads(med)':>10} {'Alrt/m':>7} {'Fals/m':>7} {'ΔAlrt':>6} {'ΔFals':>6}"
print(hdr)
print("-" * 70)
for r in summary_rows:
    lead_s = str(r["median_lead_s"]) if r["median_lead_s"] != "" else "   n/a"
    print(f"{r['strategy']:<12} {r['definition']:<4} "
          f"{r['events']:>3} {r['warned']:>4} {r['recall']:>5.3f} "
          f"{r['timely']:>4} {r['timely_recall']:>5.3f} "
          f"{lead_s:>10} "
          f"{r['alerts_per_min']:>7.3f} {r['false_per_min']:>7.3f} "
          f"{r['additional_alerts_vs_k2']:>+6} {r['additional_false_vs_k2']:>+6}")

print("\nFocus-frame (330–375) rows per strategy:", end="  ")
for label, _ in STRATEGIES:
    n = sum(1 for r in all_frame_rows if r["strategy"] == label)
    print(f"{label}={n}", end="  ")
print()

# Rejection reason breakdown for top_k=2, focus frames only
print("\nRejection reasons for top_k=2 (frames 330–375):")
rr = defaultdict(int)
for r in all_frame_rows:
    if r["strategy"] == "top_k=2":
        rr[r["rejection_reason"]] += 1
for reason, cnt in sorted(rr.items(), key=lambda x: -x[1]):
    print(f"  {reason:<35} {cnt:>4}")

# How many EXCLUDED_BY_TOP_K objects in focus frames match GT pedestrian IDs?
print(f"\nExcluded objects in frames 330–375 (top_k=2) that matched GT ped IDs {GT_PEDS}:")
found_any = False
for r in all_frame_rows:
    if (r["strategy"] == "top_k=2"
            and r["rejection_reason"] == "EXCLUDED_BY_TOP_K"
            and r["gt_track_id"] != ""
            and int(r["gt_track_id"]) in GT_PEDS):
        print(f"  frame={r['frame']} t={r['t']} gt_tid={r['gt_track_id']} "
              f"cls={r['cls']} Z={r['Z']} risk={r['risk']} level={r['level']} "
              f"track_age={r['track_age']}")
        found_any = True
if not found_any:
    print("  (none)")

print("\nDone.")

