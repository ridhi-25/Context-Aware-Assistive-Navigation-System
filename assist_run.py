"""
assist_run.py  -  frame sources, YOLO wrapper, drawing and the processing loop for the demo.

No Streamlit in here, so everything can be tested from a script (see test_run.py).
"""
import glob
import math
import os
import time

import cv2
import numpy as np

from assist_core import LABELS, Baseline, Config, Det, Pipeline

COCO = {0: "person", 2: "car", 5: "bus", 7: "truck"}
COLORS = {"low": (80, 200, 80), "medium": (0, 165, 255), "critical": (0, 0, 255)}   # BGR
DISPLAY_WIDTH = 960
LABEL_MAX_LOW = 10.0     # metres: low-risk objects farther than this are drawn without a text label


# ------------------------------------------------------------------ detector
class YoloDetector:
    def __init__(self, weights="yolov8s.pt", conf=0.25, imgsz=640):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("ultralytics is not installed. Run: python -m pip install ultralytics")
        self.model, self.conf, self.imgsz = YOLO(weights, task="detect"), conf, imgsz

        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(2):
            self.model.predict(
                dummy,
                conf=self.conf,
                classes=list(COCO),
                imgsz=self.imgsz,
                verbose=False
            )

    def __call__(self, img):
        res = self.model.predict(img, conf=self.conf, classes=list(COCO), imgsz=self.imgsz, verbose=False)[0]
        return [Det(COCO[int(b.cls)], tuple(float(v) for v in b.xyxy[0].tolist()), float(b.conf))
                for b in res.boxes]


# ------------------------------------------------------------------ sources
def kitti_sequences(root):
    d = os.path.join(root, "data_tracking_image_2", "training", "image_02")
    return sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []


def kitti_source(root, seq):
    img_dir = os.path.join(root, "data_tracking_image_2", "training", "image_02", seq)
    cal = os.path.join(root, "data_tracking_calib", "training", "calib", seq + ".txt")
    files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    if not files:
        raise FileNotFoundError(f"No frames in {img_dir}")
    p2 = None
    with open(cal) as f:
        for line in f:
            if line.startswith("P2:"):
                p2 = [float(v) for v in line.split()[1:]]
    first = cv2.imread(files[0])
    h, w = first.shape[:2]
    cfg = Config(fx=p2[0], fy=p2[5], cx=p2[2], cy=p2[6], width=w, height=h, dt=0.1)

    def gen():
        for i, fp in enumerate(files):
            yield i * 0.1, cv2.imread(fp)
    return cfg, gen()


def video_source(path, hfov_deg=70.0, target_fps=10.0):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(fps / target_fps))
    ok, first = cap.read()
    if not ok:
        raise ValueError("Video has no frames")
    h, w = first.shape[:2]
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    cfg = Config(fx=f, fy=f, cx=w / 2, cy=h / 2, width=w, height=h, dt=stride / fps)

    def gen():
        idx, frame = 0, first
        while True:
            if idx % stride == 0:
                yield idx / fps, frame
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
        cap.release()
    return cfg, gen()


# ------------------------------------------------------------------ drawing
def _label(img, text, x, y, color, scale):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + bl - 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _banner(img, text, scale):
    if not text:
        return
    h, w = img.shape[:2]
    bar = int(34 * scale * 2)
    cv2.rectangle(img, (0, h - bar), (w, h), (30, 30, 30), -1)
    cv2.putText(img, text[:110], (8, h - bar // 3), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1,
                (255, 255, 255), 1, cv2.LINE_AA)


# Per-alert colour tints for the banner prefix tag (BGR).
_BANNER_COLORS = {"critical": (60, 60, 220), "medium": (30, 130, 220), "low": (60, 160, 60)}


def _multi_banner(img, alerts, fallback, scale):
    """Draw one banner line per alert in res.alerts.

    Falls back to a single-line _banner() when no structured alert list is
    available (older FrameResult objects whose .alerts field is empty).
    Each line is prefixed with a coloured level tag so severity is immediately
    visible.  Every alert is rendered — no cap on the number of lines.
    Compact line height and font scale are used so that many alerts remain
    readable without covering the entire frame.
    """
    lines = []
    for a in (alerts or []):
        msg = a.get("message", "") if isinstance(a, dict) else ""
        lvl = a.get("level", "medium") if isinstance(a, dict) else "medium"
        if msg:
            lines.append((lvl, msg))
    if not lines:
        # Legacy path: use the plain first-alert string exactly as before.
        _banner(img, fallback, scale)
        return

    n = len(lines)                               # all alerts — no cap
    h, w = img.shape[:2]
    # Compact sizing: smaller line height and font so more lines fit legibly.
    # At KITTI display scale (~0.505) each line is ~26 px; five alerts = ~130 px
    # out of ~290 px display height, leaving the upper image content visible.
    line_h = int(26 * scale * 2)
    bar = line_h * n
    # Dark background bar
    cv2.rectangle(img, (0, h - bar), (w, h), (30, 30, 30), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = scale * 0.9                             # compact font scale
    (_, th), _ = cv2.getTextSize("A", font, fs, 1)
    for i, (lvl, msg) in enumerate(lines):
        # Vertical centre of this line's slot (slot 0 = topmost in the bar)
        slot_top   = h - bar + i * line_h
        baseline_y = slot_top + (line_h + th) // 2
        # Coloured level prefix tag: "[CRITICAL] " etc.
        tag = f"[{lvl.upper()}] "
        tc  = _BANNER_COLORS.get(lvl, (200, 200, 200))
        (tw, _), _ = cv2.getTextSize(tag, font, fs * 0.85, 1)
        cv2.putText(img, tag, (8, baseline_y), font, fs * 0.85, tc, 1, cv2.LINE_AA)
        # Message in white; limit to 180 chars — well beyond the longest
        # _message() output (~80 chars) so no meaningful content is cut.
        rest = msg[:180]
        cv2.putText(img, rest, (8 + tw, baseline_y), font, fs, (255, 255, 255), 1, cv2.LINE_AA)


def draw_proposed(img, res):
    out = img.copy()
    scale = max(0.45, out.shape[1] / 1900)
    for o in reversed(res.objs):          # highest risk drawn last, so its label stays on top
        l, t, r, b = (int(v) for v in o.box)
        c = COLORS[o.level]
        cv2.rectangle(out, (l, t), (r, b), c, 2 if o.level == "low" else 3)
        if o.level == "low" and o.Z > LABEL_MAX_LOW:
            continue                    # far, low-risk objects keep their plain box but get no text label
        txt = f"{LABELS.get(o.cls, o.cls)} {'~' if o.cue != 'height' else ''}{o.Z:.1f}m"
        if o.cue == "height":
            txt += f" +/-{o.sigma:.1f}"
        if o.ttc is not None and o.ttc < 10:
            txt += f" TTC {o.ttc:.1f}s"
        _label(out, txt, l, t - 2, c, scale)
    # Use structured alert list when available; fall back to res.message for
    # older FrameResult objects where res.alerts is empty.
    _multi_banner(out, getattr(res, "alerts", []), res.message, scale)
    return out


def draw_baseline(img, drawn, message):
    out = img.copy()
    scale = max(0.45, out.shape[1] / 1900)
    for box, txt in drawn:
        l, t, r, b = (int(v) for v in box)
        cv2.rectangle(out, (l, t), (r, b), (200, 200, 200), 2)
        _label(out, txt, l, t - 2, (110, 110, 110), scale)
    _banner(out, message, scale)
    return out


def _jpeg(img):
    h, w = img.shape[:2]
    if w > DISPLAY_WIDTH:
        img = cv2.resize(img, (DISPLAY_WIDTH, int(h * DISPLAY_WIDTH / w)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()


# ------------------------------------------------------------------ processing loop
def run(source_iter, detector, cfg, max_frames=None, progress=None, on_frame=None):
    """Process frames with the proposed pipeline and the baseline on the same detections."""
    pipe, base = Pipeline(cfg), Baseline(cfg)
    records, imgs_prop, imgs_base = [], [], []
    for n, (t, img) in enumerate(source_iter):
        if max_frames is not None and n >= max_frames:
            break
        t0 = time.perf_counter()
        dets = detector(img)
        t1 = time.perf_counter()
        p0 = time.perf_counter()
        res = pipe.step(t, dets)
        p1 = time.perf_counter()

        bmsg, mentions, drawn = base.step(t, dets)
        t2 = time.perf_counter()
        imgs_prop.append(_jpeg(draw_proposed(img, res)))
        imgs_base.append(_jpeg(draw_baseline(img, drawn, bmsg)))
        top = res.objs[0] if res.objs else None
        top_state = pipe.states.get(top.tid) if top else None
        top_age = top_state.age if top_state else None            # frames this track has existed
        top_fn = top_state.filt.n if top_state else None          # Kalman updates since last cue switch
        records.append({
            "frame": n, "t": round(t, 2), "n_dets": len(dets),
            "proposed_msg": res.message or "",
            "proposed_level": res.alert_level or "",
            "proposed_alerts": res.alerts,
            "baseline_msg": bmsg or "", "baseline_mentions": mentions,
            "top_risk": round(top.risk, 3) if top else 0.0,
            "top_level": top.level if top else "",
            "top_dist_m": round(top.Z, 2) if top else None,
            "top_ttc_s": round(top.ttc, 2) if (top and top.ttc is not None) else None,
            "top_track_id": top.tid if top else None,
            "top_track_age": top_age,
            "top_filter_updates": top_fn,
            "top_cue": top.cue if top else "",
            "alert_track_id": res.alert_tid,
            "detector_ms": round(1000 * (t1 - t0), 1),
            "proposed_logic_ms": round(1000 * (p1 - p0), 2),
            "logic_ms": round(1000 * (t2 - t1), 2),
        })
        if progress:
            progress(n + 1)
        if on_frame:
            on_frame(n, records[-1], imgs_prop[-1], imgs_base[-1])
    run.tracks_created = pipe.tracker.next_id - 1     # for the summary: track fragmentation check
    return records, imgs_prop, imgs_base


def summarize(records, dt):
    if not records:
        return {}
    n = len(records)
    duration = records[-1]["t"] - records[0]["t"] + dt
    prop = [r for r in records if r["proposed_msg"]]
    bas = [r for r in records if r["baseline_msg"]]
    proposed_alert_count = sum(
        len(r.get("proposed_alerts", [])) if "proposed_alerts" in r
        else int(bool(r["proposed_msg"]))
        for r in records
    )
    proposed_critical_count = sum(
        sum(a["level"] == "critical" for a in r.get("proposed_alerts", []))
        if "proposed_alerts" in r
        else int(r["proposed_level"] == "critical")
        for r in records
    )
    per_min = lambda k: round(60.0 * k / duration, 1) if duration > 0 else 0.0
    det_ms = sum(r["detector_ms"] for r in records) / n
    proposed_ms = sum(r["proposed_logic_ms"] for r in records) / n
    logic_ms = sum(r["logic_ms"] for r in records) / n
    return {
        "frames processed": n,
        "video duration (s)": round(duration, 1),
        "proposed alerts": proposed_alert_count,
        "proposed alerts / min": per_min(proposed_alert_count),
        "proposed critical alerts": proposed_critical_count,
        "baseline announcements": len(bas),
        "baseline announcements / min": per_min(len(bas)),
        "baseline object mentions": sum(r["baseline_mentions"] for r in records),
        "track IDs created": getattr(run, "tracks_created", None),
        "detector (ms/frame)": round(det_ms, 1),
        "proposed pipeline (ms/frame)": round(proposed_ms, 2),
        "combined alert logic (ms/frame)": round(logic_ms, 2),
        "end-to-end FPS": round(1000.0 / (det_ms + logic_ms), 1) if det_ms + logic_ms > 0 else 0.0,
    }