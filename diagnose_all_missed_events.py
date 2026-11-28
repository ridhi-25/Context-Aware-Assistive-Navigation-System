"""
diagnose_all_missed_events.py
─────────────────────────────
Per-frame, per-object diagnostic for every missed hazard event in the
held-out KITTI test set (sequences 0001, 0003, 0005, 0007, 0009, 0011,
0013, 0015, 0017, 0019).

Source of missed-event records: test_event_analysis.csv  (status == 'missed',
system == 'proposed').

SAFETY: this script does NOT modify assist_core.py, eval_alerts.py,
app.py, assist_run.py, results_alerts_test_final.csv, or any cached file.
It uses cached YOLO detections only (no YOLO re-run).

Outputs (new files, distinct names):
  all_missed_event_diagnostic.csv  — one row per event × frame × object
  all_missed_event_summary.csv     — one row per missed event record
"""

import csv, json, math, os, sys
from collections import defaultdict

sys.path.insert(0, r"C:\urop_project")

from assist_core import Config, Det, Pipeline, RANK, HEIGHT_PRIOR
from eval_alerts   import (DT, GT_CLASSES, PRE_WINDOW, CORRIDOR,
                            DEFS, hazard_events, link)
from eval_cues     import gt_distance
from eval_detector import COMPAT, iou, match
from kitti_prepare import get_paths, read_calib, read_labels, list_frames

# ─── constants ──────────────────────────────────────────────────────────────
ROOT         = r"C:\datasets\kitti_tracking"
CACHE_DIR    = r"C:\urop_project\results\cache"
EVENT_CSV    = r"C:\urop_project\test_event_analysis.csv"
OUT_FRAME    = r"C:\urop_project\all_missed_event_diagnostic.csv"
OUT_SUMMARY  = r"C:\urop_project\all_missed_event_summary.csv"

# Sequences with odd index = held-out test split
TEST_SEQS    = ["0001","0003","0005","0007","0009",
                "0011","0013","0015","0017","0019"]

CACHE_PAT    = "dets_{seq}_yolo_yolov8s.pt_640_0.25.json"
W, H         = 1242, 375       # default frame size; overridden if images exist
IOU_THR      = 0.5             # GT↔detection association threshold
PRE_S        = 5.0             # seconds before event_start to inspect

# ─── load missed events (proposed system only, deduplicated by seq/def/gid) ─
print("Loading missed events …")
with open(EVENT_CSV, newline="", encoding="utf-8-sig") as fh:
    all_rows = list(csv.DictReader(fh))

# Keep only 'proposed' + 'missed', deduplicated to 17 unique records
seen, missed_events = set(), []
for r in all_rows:
    if r["system"] != "proposed" or r["status"] != "missed":
        continue
    key = (r["sequence"], r["definition"], r["ground_truth_track_id"])
    if key in seen:
        continue
    seen.add(key)
    missed_events.append({
        "seq":  r["sequence"],
        "defn": r["definition"],
        "gid":  int(r["ground_truth_track_id"]),
        "cls":  r["class"],
        "t0":   float(r["event_start_s"]),
        "t1":   float(r["event_end_s"]),
        "tc":   float(r["critical_time_s"]),
    })
print(f"  Unique missed event records: {len(missed_events)}")

# ─── load GT labels and calib per sequence (lazy, cached) ───────────────────
P = get_paths(ROOT)

_seq_cache = {}   # seq -> dict

def load_seq(seq):
    if seq in _seq_cache:
        return _seq_cache[seq]
    objs = read_labels(os.path.join(P["lab"], seq + ".txt"))
    by_frame  = defaultdict(list)
    tracks    = defaultdict(dict)
    for o in objs:
        if o["cls"] in GT_CLASSES:
            by_frame[o["frame"]].append(o)
            tracks[o["track_id"]][o["frame"]] = o
    cal    = read_calib(os.path.join(P["cal"], seq + ".txt"))
    files  = list_frames(P["img"], seq)
    nf     = len(files) if files else (max(by_frame) + 1 if by_frame else 0)
    # Actual image size
    sz = (W, H)
    if files:
        try:
            import cv2
            im = cv2.imread(files[0])
            if im is not None:
                sz = (im.shape[1], im.shape[0])
        except Exception:
            pass
    S = {"seq": seq, "by_frame": by_frame, "tracks": tracks,
         "cal": cal, "files": files, "nframes": nf, "size": sz}
    _seq_cache[seq] = S
    return S

# ─── load cached detections per sequence (lazy) ─────────────────────────────
_det_cache = {}

def load_dets(seq):
    if seq in _det_cache:
        return _det_cache[seq]
    path = os.path.join(CACHE_DIR, CACHE_PAT.format(seq=seq))
    with open(path) as fh:
        raw = json.load(fh)
    d = {int(k): [(c, tuple(b), s) for c, b, s in v] for k, v in raw.items()}
    _det_cache[seq] = d
    return d

# ─── run full pipeline for one sequence, return per-frame results ────────────
def run_pipeline(seq):
    S    = load_seq(seq)
    dets = load_dets(seq)
    cal  = S["cal"]
    w, h = S["size"]
    cfg  = Config(fx=cal["fx"], fy=cal["fy"], cx=cal["cx"], cy=cal["cy"],
                  width=w, height=h, dt=DT)
    pipe = Pipeline(cfg)
    results = {}       # frame_int -> (res, pipe_snapshot)
    for f in range(S["nframes"]):
        t   = f * DT
        ds  = [Det(c, b, s) for c, b, s in dets.get(f, [])]
        res = pipe.step(t, ds)
        # snapshot the per-track state ages (pipe.states is live; copy what we need)
        state_snap = {tid: (st.age, st.last_alert_t, st.last_alert_rank, st.last_alert_Z)
                      for tid, st in pipe.states.items()}
        results[f] = (res, state_snap, dict(pipe.states), pipe.last_spoken)
    return results, pipe, cfg

_pipeline_cache = {}   # seq -> (results, pipe, cfg)

def get_pipeline(seq):
    if seq not in _pipeline_cache:
        print(f"  Running pipeline for seq {seq} …")
        _pipeline_cache[seq] = run_pipeline(seq)
    return _pipeline_cache[seq]

# ─── rejection reason (pipeline gate order from assist_core.py) ─────────────
def rejection_reason(o, st_snap, t, last_spoken_before, cfg, rank_idx, accepted_tids):
    """
    Gate order matches Pipeline.step():
      1. EXCLUDED_BY_TOP_K  (candidate pool built before per-object loop)
      2. LOW_RISK            (RANK[level] < 1)
      3. TRACK_TOO_YOUNG     (age < need_age)
      4. BLOCKED_BY_ALERT_COOLDOWN  (_alertable logic)
      5. BLOCKED_BY_GLOBAL_GAP
      6. ALERT_ACCEPTED
    st_snap: (age, last_alert_t, last_alert_rank, last_alert_Z)
    """
    if o.tid in accepted_tids:
        return "ALERT_ACCEPTED"

    top_k = cfg.top_k
    if cfg.rank_alerts and rank_idx >= top_k:
        return "EXCLUDED_BY_TOP_K"

    if RANK[o.level] < 1:
        return "LOW_RISK"

    age, last_alert_t, last_alert_rank, last_alert_Z = st_snap
    need_age = cfg.min_age_critical if o.level == "critical" else cfg.min_updates
    if age < need_age:
        return "TRACK_TOO_YOUNG"

    # _alertable logic (reproduced from assist_core.py)
    if last_alert_t < -1e8:
        alertable = True
    else:
        since = t - last_alert_t
        if RANK[o.level] > last_alert_rank:
            alertable = True
        elif last_alert_Z and o.Z < (1 - cfg.escalate_drop) * last_alert_Z:
            alertable = True
        elif o.level == "critical" and since >= cfg.critical_repeat:
            alertable = True
        else:
            alertable = since >= cfg.cooldown and abs(o.X) <= cfg.path_half_width + 0.5
    if not alertable:
        return "BLOCKED_BY_ALERT_COOLDOWN"

    new_or_escalated = (last_alert_t < -1e8 or RANK[o.level] > last_alert_rank)
    gap = ((0.0 if new_or_escalated else 0.5)
           if o.level == "critical" else cfg.global_gap)
    if t - last_spoken_before < gap:
        return "BLOCKED_BY_GLOBAL_GAP"

    return "ALERT_ACCEPTED"

# ─── compute best GT→detection IoU for a given GT object ────────────────────
def best_det_iou(gt_obj, frame_dets):
    """Return (best_iou, best_conf, matched_det_cls) over compatible detections."""
    best_iou, best_conf, best_cls = 0.0, None, None
    gt_cls = gt_obj["cls"]
    for det_cls, det_box, det_conf in frame_dets:
        if gt_cls not in COMPAT.get(det_cls, set()):
            continue
        v = iou(gt_obj["bbox"], det_box)
        if v > best_iou:
            best_iou, best_conf, best_cls = v, det_conf, det_cls
    return best_iou, best_conf, best_cls

# ─── main diagnostic loop ───────────────────────────────────────────────────
frame_rows   = []
summary_rows = []

print(f"\nDiagnosing {len(missed_events)} missed event records …\n")

for ev in missed_events:
    seq  = ev["seq"]
    defn = ev["defn"]
    gid  = ev["gid"]
    cls  = ev["cls"]
    t0   = ev["t0"]
    t1   = ev["t1"]
    tc   = ev["tc"]

    print(f"[seq={seq} def={defn} gid={gid} cls={cls}] t0={t0} tc={tc}")

    S    = load_seq(seq)
    dets = load_dets(seq)
    res_by_frame, pipe_final, cfg = get_pipeline(seq)

    # Frame range: PRE_S before t0 through t1 (inclusive)
    f_start = max(0, int(round((t0 - PRE_S) / DT)))
    f_end   = min(S["nframes"] - 1, int(round(t1 / DT)))

    # Collect GT frames for this track
    gt_frames = S["tracks"].get(gid, {})

    # Collect pipeline-accepted alert times (mentions of this GT track)
    # For the full sequence
    accepted_for_track = []   # (t, pipeline_tid)
    for f in range(S["nframes"]):
        if f not in res_by_frame:
            continue
        res, state_snap, states_at_f, last_spoken = res_by_frame[f]
        t_f  = f * DT
        gts  = S["by_frame"].get(f, [])
        items = [(o.cls, o.box) for o in res.objs]
        lk    = link(gts, items)
        for alert in res.alerts:
            idx = next((i for i, o in enumerate(res.objs)
                        if o.tid == alert["tid"]), None)
            if idx is not None and lk.get(idx) == gid:
                accepted_for_track.append((t_f, alert["tid"]))

    # Per-frame rows for the inspection window
    ev_frame_rows = []
    for f in range(f_start, f_end + 1):
        t_f = f * DT
        if f not in res_by_frame:
            continue
        res, state_snap_all, states_at_f, last_spoken_before = res_by_frame[f]
        frame_dets = dets.get(f, [])
        gts        = S["by_frame"].get(f, [])
        gt_obj     = gt_frames.get(f)        # GT annotation for this track/frame

        # GT info
        if gt_obj is not None:
            gt_box   = gt_obj["bbox"]
            gt_x_m   = gt_obj.get("x", float("nan"))
            gt_depth = gt_obj.get("depth", float("nan"))
            gt_face  = gt_distance(gt_obj, "face")
            gt_in_corridor = abs(gt_x_m) <= CORRIDOR
        else:
            gt_box = gt_x_m = gt_depth = gt_face = None
            gt_in_corridor = None

        # Detection association for this GT track
        det_iou, det_conf, det_match_cls = (None, None, None)
        if gt_obj is not None:
            det_iou, det_conf, det_match_cls = best_det_iou(gt_obj, frame_dets)
            if det_iou == 0.0:
                det_iou = None   # no compatible detection overlapping

        # Find this GT track in the pipeline output via link()
        items     = [(o.cls, o.box) for o in res.objs]
        lk        = link(gts, items)          # {obj_index: gt_track_id}
        # reverse: gt_track_id -> obj_index list
        gt_to_idx = defaultdict(list)
        for oi, gtid in lk.items():
            gt_to_idx[gtid].append(oi)

        matched_obj_indices = gt_to_idx.get(gid, [])

        accepted_tids = {a["tid"] for a in res.alerts}

        if matched_obj_indices:
            for oi in matched_obj_indices:
                o  = res.objs[oi]
                st = state_snap_all.get(o.tid)   # (age, last_alert_t, ...)
                rr = rejection_reason(o, st if st else (0, -1e9, 0, None),
                                      t_f, last_spoken_before, cfg,
                                      oi, accepted_tids)
                ev_frame_rows.append({
                    "seq": seq, "defn": defn, "gid": gid,
                    "frame": f, "t": round(t_f, 2),
                    "in_event": t0 <= t_f <= t1,
                    "pre_event": t_f < t0,
                    "gt_present": gt_obj is not None,
                    "gt_x_m": round(gt_x_m, 3) if gt_x_m is not None else "",
                    "gt_face_dist_m": round(gt_face, 3) if gt_face is not None else "",
                    "gt_in_corridor": gt_in_corridor,
                    "det_iou": round(det_iou, 3) if det_iou is not None else "",
                    "det_conf": round(det_conf, 3) if det_conf is not None else "",
                    "det_match_cls": det_match_cls or "",
                    "pipeline_tid": o.tid,
                    "pipeline_cls": o.cls,
                    "Z": round(o.Z, 3),
                    "X": round(o.X, 3),
                    "ttc": round(o.ttc, 2) if o.ttc is not None else "",
                    "risk": round(o.risk, 4),
                    "level": o.level,
                    "track_age": st[0] if st else 0,
                    "risk_rank": oi + 1,
                    "in_top_k": oi < cfg.top_k if cfg.rank_alerts else True,
                    "alert_accepted": o.tid in accepted_tids,
                    "rejection_reason": rr,
                    "last_spoken_before": round(last_spoken_before, 2),
                    "n_pipeline_objs": len(res.objs),
                })
        else:
            # GT track not associated with any pipeline object this frame
            ev_frame_rows.append({
                "seq": seq, "defn": defn, "gid": gid,
                "frame": f, "t": round(t_f, 2),
                "in_event": t0 <= t_f <= t1,
                "pre_event": t_f < t0,
                "gt_present": gt_obj is not None,
                "gt_x_m": round(gt_x_m, 3) if gt_x_m is not None else "",
                "gt_face_dist_m": round(gt_face, 3) if gt_face is not None else "",
                "gt_in_corridor": gt_in_corridor,
                "det_iou": round(det_iou, 3) if det_iou is not None else "",
                "det_conf": round(det_conf, 3) if det_conf is not None else "",
                "det_match_cls": det_match_cls or "",
                "pipeline_tid": "",
                "pipeline_cls": "",
                "Z": "", "X": "", "ttc": "", "risk": "", "level": "",
                "track_age": "",
                "risk_rank": "",
                "in_top_k": "",
                "alert_accepted": False,
                "rejection_reason": "NO_PIPELINE_MATCH",
                "last_spoken_before": round(last_spoken_before, 2),
                "n_pipeline_objs": len(res.objs),
            })

    frame_rows.extend(ev_frame_rows)

    # ── classify root cause ────────────────────────────────────────────────
    event_frames     = [r for r in ev_frame_rows if r["in_event"]]
    all_inspect      = ev_frame_rows

    # Counts inside the event window
    n_gt_present     = sum(1 for r in event_frames if r["gt_present"])
    n_frames_ev      = len(event_frames)
    n_no_det         = sum(1 for r in event_frames
                           if r["gt_present"] and (r["det_iou"] == "" or r["det_iou"] == 0.0))
    n_no_match       = sum(1 for r in event_frames
                           if r["rejection_reason"] == "NO_PIPELINE_MATCH")
    n_low_risk       = sum(1 for r in event_frames
                           if r["rejection_reason"] == "LOW_RISK")
    n_excl_topk      = sum(1 for r in event_frames
                           if r["rejection_reason"] == "EXCLUDED_BY_TOP_K")
    n_cooldown       = sum(1 for r in event_frames
                           if r["rejection_reason"] in
                           ("BLOCKED_BY_ALERT_COOLDOWN", "BLOCKED_BY_GLOBAL_GAP"))
    n_too_young      = sum(1 for r in event_frames
                           if r["rejection_reason"] == "TRACK_TOO_YOUNG")
    n_accepted       = sum(1 for r in event_frames if r["alert_accepted"])

    # Lateral corridor check: how many event frames where GT is in corridor?
    n_in_corr_ev     = sum(1 for r in event_frames
                           if r["gt_in_corridor"] is True)
    # pipeline-matched frames with risk level
    low_risk_rows    = [r for r in event_frames if r["level"] == "low" and r["pipeline_tid"] != ""]
    med_risk_rows    = [r for r in event_frames if r["level"] == "medium" and r["pipeline_tid"] != ""]
    crit_risk_rows   = [r for r in event_frames if r["level"] == "critical" and r["pipeline_tid"] != ""]

    # Dominant gate for unwarned frames (priority: no_det > no_match > excl_topk > low_risk > young > cooldown)
    root_causes = []
    evidence_parts = []

    if n_gt_present == 0:
        root_causes.append("gt_not_in_frame")
        evidence_parts.append(f"GT track absent from all {n_frames_ev} event frames")

    if n_no_det > 0:
        root_causes.append("detection_missing_or_intermittent")
        evidence_parts.append(
            f"GT present but no compatible detection (IoU<0.5) in {n_no_det}/{n_gt_present} event frames")

    if n_no_match > n_no_det:
        # Pipeline didn't associate even though a detection may exist
        root_causes.append("gt_pipeline_association_failure")
        evidence_parts.append(
            f"GT not linked to any pipeline track in {n_no_match} event frames")

    if n_excl_topk > 0:
        root_causes.append("excluded_by_top_k")
        evidence_parts.append(f"EXCLUDED_BY_TOP_K in {n_excl_topk} event frames")

    if n_low_risk > 0:
        # Distinguish lateral vs. distance
        lateral_low = sum(1 for r in event_frames
                          if r["rejection_reason"] == "LOW_RISK"
                          and r["gt_in_corridor"] is False)
        inside_low  = sum(1 for r in event_frames
                          if r["rejection_reason"] == "LOW_RISK"
                          and r["gt_in_corridor"] is True)
        if lateral_low > 0:
            root_causes.append("low_risk_lateral_outside_corridor")
            evidence_parts.append(
                f"LOW_RISK (gt outside corridor) in {lateral_low} event frames")
        if inside_low > 0:
            root_causes.append("low_risk_other")
            evidence_parts.append(
                f"LOW_RISK (gt inside corridor) in {inside_low} event frames")

    if n_too_young > 0:
        root_causes.append("track_too_young")
        evidence_parts.append(f"TRACK_TOO_YOUNG in {n_too_young} event frames")

    if n_cooldown > 0:
        root_causes.append("cooldown_or_global_gap")
        evidence_parts.append(f"BLOCKED_BY_COOLDOWN/GAP in {n_cooldown} event frames")

    if not root_causes:
        root_causes.append("unknown")
        evidence_parts.append("No clear gate identified from available data")

    # Representative risk and Z values
    risk_vals = [float(r["risk"]) for r in event_frames if r["risk"] != ""]
    z_vals    = [float(r["Z"])    for r in event_frames if r["Z"]    != ""]
    x_vals    = [float(r["X"])    for r in event_frames if r["X"]    != ""]
    gx_vals   = [float(r["gt_x_m"]) for r in event_frames if r["gt_x_m"] != ""]
    gf_vals   = [float(r["gt_face_dist_m"]) for r in event_frames if r["gt_face_dist_m"] != ""]

    def _fmt(lst, fn=max):
        return round(fn(lst), 3) if lst else ""

    summary_rows.append({
        "seq":              seq,
        "defn":             defn,
        "gid":              gid,
        "cls":              cls,
        "event_t0":         t0,
        "event_t1":         t1,
        "event_tc":         tc,
        "n_event_frames":   n_frames_ev,
        "n_gt_present":     n_gt_present,
        "n_no_detection":   n_no_det,
        "n_no_pipeline_match": n_no_match,
        "n_excl_top_k":     n_excl_topk,
        "n_low_risk":       n_low_risk,
        "n_track_too_young": n_too_young,
        "n_cooldown_gap":   n_cooldown,
        "n_in_corridor_ev": n_in_corr_ev,
        "max_risk":         _fmt(risk_vals, max),
        "max_Z_m":          _fmt(z_vals,    max),
        "min_X_m":          _fmt(x_vals,    min),
        "gt_min_face_dist_m": _fmt(gf_vals, min),
        "gt_min_abs_x_m":   round(min(abs(v) for v in gx_vals), 3) if gx_vals else "",
        "primary_root_cause": "; ".join(root_causes),
        "evidence":          "; ".join(evidence_parts),
        "alerts_in_window":  len(accepted_for_track),
    })

    rc_str = "; ".join(root_causes)
    print(f"  → {rc_str}")

# ─── write outputs ──────────────────────────────────────────────────────────
frame_fields = [
    "seq","defn","gid","frame","t","in_event","pre_event",
    "gt_present","gt_x_m","gt_face_dist_m","gt_in_corridor",
    "det_iou","det_conf","det_match_cls",
    "pipeline_tid","pipeline_cls","Z","X","ttc","risk","level",
    "track_age","risk_rank","in_top_k","alert_accepted","rejection_reason",
    "last_spoken_before","n_pipeline_objs",
]
with open(OUT_FRAME, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=frame_fields)
    w.writeheader(); w.writerows(frame_rows)
print(f"\nWritten: {OUT_FRAME}  ({len(frame_rows)} rows)")

summary_fields = [
    "seq","defn","gid","cls","event_t0","event_t1","event_tc",
    "n_event_frames","n_gt_present","n_no_detection","n_no_pipeline_match",
    "n_excl_top_k","n_low_risk","n_track_too_young","n_cooldown_gap",
    "n_in_corridor_ev","max_risk","max_Z_m","min_X_m",
    "gt_min_face_dist_m","gt_min_abs_x_m",
    "primary_root_cause","evidence","alerts_in_window",
]
with open(OUT_SUMMARY, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=summary_fields)
    w.writeheader(); w.writerows(summary_rows)
print(f"Written: {OUT_SUMMARY}  ({len(summary_rows)} rows)")

# ─── console summary ────────────────────────────────────────────────────────
from collections import Counter

print("\n" + "="*72)
print("ROOT-CAUSE SUMMARY  (sequence-0001/0009/0015/0019 case study)")
print("="*72)
all_causes = []
for r in summary_rows:
    for c in r["primary_root_cause"].split("; "):
        all_causes.append(c.strip())
cnt = Counter(all_causes)
for cause, n in cnt.most_common():
    print(f"  {cause:<45} {n:>3}")

print("\nPer-event breakdown:")
hdr = f"{'seq':>5} {'def':>4} {'gid':>5} {'cls':>12}  {'primary_root_cause'}"
print(hdr)
print("-"*72)
for r in summary_rows:
    print(f"  {r['seq']:>4} {r['defn']:>4} {r['gid']:>5} {r['cls']:>12}  "
          f"{r['primary_root_cause']}")

print("\nDone.")

