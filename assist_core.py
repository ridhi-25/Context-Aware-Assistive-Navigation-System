"""
assist_core.py  -  distance filtering, risk scoring and alert logic for the assistive-navigation demo.

No UI and no neural network in this file, so it can be tested on simulated detections.

Pipeline per processed frame:
    detections -> IoU tracker -> known-size distance (calibrated class heights)
               -> per-track Kalman filter (distance, closing speed, uncertainty)
               -> time-to-collision, lateral offset
               -> risk score and level (low / medium / critical)
               -> alert manager (top-K, cooldowns, escalation) -> short spoken message

Baseline (for comparison): announce every detection within range at a fixed interval,
no tracking, no smoothing, no prioritisation.

NEAR FIELD: when an object's feet leave the frame, box height stops shrinking, so the height cue saturates
(about 5.5 m for the KITTI camera). The pipeline then switches to a width-based cue. That fallback is
UNVALIDATED: test it on your own chest-height recordings before claiming anything about it.

IMPORTANT: the risk weights and alert thresholds below are DESIGN PARAMETERS chosen up front,
not values tuned on test data. Ablate them (see test_core.py for the scenario harness).
The class heights come from calibration on KITTI (even-numbered sequences, YOLOv8s boxes):
person 1.69 m, car 1.49 m. Refit them for your own camera and detector.
"""
import math
from dataclasses import dataclass, field

LABELS = {"person": "Person", "car": "Car", "truck": "Truck", "bus": "Bus"}
HEIGHT_PRIOR = {"person": 1.69, "car": 1.49, "truck": 3.2, "bus": 3.2}
# Width priors are NOT calibrated or validated (unlike the height priors): they are only used for the
# near field, when the object's feet are outside the frame and the height cue saturates.
WIDTH_PRIOR = {"person": 0.55, "car": 1.8, "truck": 2.5, "bus": 2.5}
SEVERITY = {"person": 1.0, "car": 0.9, "truck": 1.0, "bus": 1.0}
RANK = {"low": 0, "medium": 1, "critical": 2}


@dataclass
class Config:
    # camera (pixels) and image size
    fx: float = 721.5377
    fy: float = 721.5377
    cx: float = 609.5593
    cy: float = 172.854
    width: int = 1242
    height: int = 375
    dt: float = 0.1                  # seconds between processed frames
    # distance filter
    sigma_rel: float = 0.07          # relative measurement error of the known-size cue
    car_height_calibration: bool = False
    car_height_factor: float = 1.0910
    accel_sigma: float = 1.5         # m/s^2, process noise
    min_box_px: float = 12.0
    min_updates: int = 3             # frames a track must exist before a MEDIUM alert
    min_age_critical: int = 2        # frames a track must exist before a CRITICAL alert
    min_closing: float = 0.3         # m/s, below this the object is not "approaching"
    # near field: when the box is cut at the top/bottom edge the height cue saturates, so the
    # (unvalidated) width cue is used instead, with larger assumed error
    width_sigma_rel: float = 0.25
    near_field_dist: float = 3.0     # cap on distance when the box is cut on the sides too
    # risk
    path_half_width: float = 0.9     # m, corridor the user will walk through
    d_near: float = 1.5
    d_far: float = 15.0
    ttc_max: float = 6.0
    ttc_critical: float = 2.5
    critical_dist: float = 3.0       # in the walking path and closer than this => critical
    medium_thr: float = 0.30
    critical_thr: float = 0.55
    smooth: bool = True
    risk_mode: str = "full"
    rank_alerts: bool = True 
    # alert manager
    top_k: int = 2
    cooldown: float = 4.0
    critical_repeat: float = 2.0
    global_gap: float = 1.0
    escalate_drop: float = 0.35
    # baseline
    baseline_interval: float = 1.0
    baseline_range: float = 10.0


@dataclass
class Det:
    cls: str
    box: tuple          # (left, top, right, bottom) pixels
    conf: float = 1.0


@dataclass
class ObjState:
    tid: int
    cls: str
    box: tuple
    Z: float
    sigma: float
    v: float
    ttc: object
    X: float
    zone: str
    truncated: bool
    raw_Z: float
    cue: str = "height"
    risk: float = 0.0
    level: str = "low"


@dataclass
class FrameResult:
    t: float
    objs: list
    message: object = None
    alert_tid: object = None
    alert_level: object = None
    alerts: list = field(default_factory=list)


# ---------------------------------------------------------------- helpers
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class SimpleTracker:
    """Greedy tracker with class gating, box-motion prediction and a centre-distance fallback.

    Why not plain IoU: in the demo log, objects close to the camera grow and move fast between frames
    and small far boxes jitter, so plain IoU kept creating new IDs (track IDs reached 232 in 20 s).
    A new ID restarts the track's age, which delays or blocks alerts. Still a simple tracker, not ByteTrack.
    """

    def __init__(self, iou_thr=0.2, max_age=8, gate=0.45):
        self.iou_thr, self.max_age, self.gate = iou_thr, max_age, gate
        self.tracks, self.next_id = {}, 1

    @staticmethod
    def _cwh(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], 1e-6), max(b[3] - b[1], 1e-6))

    def _predict(self, tr):
        """Extrapolate the box by its smoothed motion. Damped, clamped and only used after 3 observations,
        because extrapolating noise on small boxes is worse than not extrapolating."""
        if tr["hits"] < 3:
            return tr["box"]
        k = tr["missed"] + 1
        cx, cy, w, h = self._cwh(tr["box"])
        vx, vy, vw, vh = tr["vel"]
        damp = sum(0.7 ** j for j in range(1, k + 1))            # decaying sum instead of k * v
        vx, vy = clamp(vx, -0.25 * h, 0.25 * h), clamp(vy, -0.25 * h, 0.25 * h)
        w *= math.exp(clamp(vw * damp, -0.5, 0.5))
        h *= math.exp(clamp(vh * damp, -0.5, 0.5))
        cx, cy = cx + vx * damp, cy + vy * damp
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def update(self, dets):
        cand = []
        for ti, tr in self.tracks.items():
            gate = self.gate + 0.08 * tr["missed"]                # more tolerant after missed detections
            for ref in (self._predict(tr), tr["box"]):            # predicted box AND last seen box
                p = self._cwh(ref)
                for di, d in enumerate(dets):
                    if d.cls != tr["cls"]:
                        continue
                    v = iou(ref, d.box)
                    if v >= self.iou_thr:
                        cand.append((1.0 + v, ti, di))            # overlap matches outrank fallback matches
                        continue
                    q = self._cwh(d.box)
                    ratio = q[3] / p[3]
                    dist = math.hypot(q[0] - p[0], q[1] - p[1]) / max(p[3], q[3])
                    if 0.6 <= ratio <= 1.67 and dist <= gate:
                        cand.append((1.0 - dist, ti, di))
        cand.sort(reverse=True)
        used_t, assign = set(), {}
        for _, ti, di in cand:
            if ti in used_t or di in assign:
                continue
            used_t.add(ti)
            assign[di] = ti
        out, seen = [], set()
        for di, d in enumerate(dets):
            q = self._cwh(d.box)
            if di in assign:
                ti = assign[di]
                tr = self.tracks[ti]
                k = tr["missed"] + 1
                p = self._cwh(tr["box"])
                obs = ((q[0] - p[0]) / k, (q[1] - p[1]) / k,
                       math.log(q[2] / p[2]) / k, math.log(q[3] / p[3]) / k)
                tr["vel"] = tuple(0.7 * a + 0.3 * b for a, b in zip(tr["vel"], obs))
                tr["box"], tr["missed"] = d.box, 0
                tr["hits"] += 1
            else:
                ti = self.next_id
                self.next_id += 1
                self.tracks[ti] = {"box": d.box, "cls": d.cls, "missed": 0, "hits": 1, "vel": (0.0, 0.0, 0.0, 0.0)}
            seen.add(ti)
            out.append((ti, d))
        for ti in list(self.tracks):
            if ti not in seen:
                self.tracks[ti]["missed"] += 1
                if self.tracks[ti]["missed"] > self.max_age:
                    del self.tracks[ti]
        return out


class DistanceFilter:
    """Constant-velocity Kalman filter on distance. State = [Z, dZ/dt]."""

    def __init__(self, z, sigma_rel, accel_sigma):
        r = (sigma_rel * z) ** 2
        self.x0, self.x1 = z, 0.0
        self.p00, self.p01, self.p11 = r, 0.0, 4.0
        self.q = accel_sigma ** 2
        self.sigma_rel = sigma_rel
        self.n = 1

    def update(self, z, dt, noise_scale=1.0):
        dt = max(dt, 1e-3)
        x0 = self.x0 + self.x1 * dt
        x1 = self.x1
        p00 = self.p00 + 2 * dt * self.p01 + dt * dt * self.p11 + self.q * dt ** 4 / 4
        p01 = self.p01 + dt * self.p11 + self.q * dt ** 3 / 2
        p11 = self.p11 + self.q * dt * dt
        r = (self.sigma_rel * z * noise_scale) ** 2
        s = p00 + r
        k0, k1 = p00 / s, p01 / s
        y = z - x0
        self.x0, self.x1 = x0 + k0 * y, x1 + k1 * y
        self.p00, self.p01, self.p11 = (1 - k0) * p00, (1 - k0) * p01, p11 - k1 * p01
        self.n += 1

    @property
    def sigma(self):
        return math.sqrt(max(self.p00, 0.0))


@dataclass
class TrackState:
    filt: DistanceFilter
    last_t: float
    cue: str = "height"
    age: int = 1                     # frames this track has existed (NOT reset when the distance cue changes)
    last_alert_t: float = -1e9
    last_alert_rank: int = 0
    last_alert_Z: object = None


def zone_of(X):
    a = abs(X)
    if a <= 0.5:
        return "ahead"
    side = "left" if X < 0 else "right"
    return f"slightly {side}" if a <= 1.5 else side


# ---------------------------------------------------------------- proposed pipeline
class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracker = SimpleTracker()
        self.states = {}
        self.last_spoken = -1e9

    # --- risk -------------------------------------------------------
    def _risk(self, o):
        c = self.cfg

        if c.risk_mode not in ("full", "no_ttc", "distance_only"):
            raise ValueError(f"Invalid risk_mode: {c.risk_mode}")

        prox = clamp(
            (c.d_far - o.Z) / (c.d_far - c.d_near),
            0.0,
            1.0
        )

        ttc_term = 0.0
        if c.risk_mode == "full" and o.ttc is not None:
            ttc_term = clamp(
                (c.ttc_max - o.ttc) / c.ttc_max,
                0.0,
                1.0
            )

        ax = abs(o.X)

        if c.risk_mode == "distance_only":
            path = 1.0
        else:
            path = (
                1.0 if ax <= c.path_half_width
                else max(0.15, math.exp(-(ax - c.path_half_width) / 1.5))
            )

        risk = SEVERITY.get(o.cls, 1.0) * path * (
            0.6 * prox + 0.4 * ttc_term
        )

        in_path = ax <= c.path_half_width

        if c.risk_mode == "distance_only":
            distance_critical = o.Z < c.critical_dist
        else:
            distance_critical = in_path and o.Z < c.critical_dist

        ttc_critical = (
            c.risk_mode == "full"
            and o.ttc is not None
            and o.ttc < c.ttc_critical
            and in_path
            and o.Z < 8.0
        )

        if risk >= c.critical_thr or distance_critical or ttc_critical:
            level = "critical"
        elif risk >= c.medium_thr:
            level = "medium"
        else:
            level = "low"

        return risk, level

    # --- alert decision ------------------------------------------------
    def _alertable(self, o, st, t):
        c = self.cfg
        if st.last_alert_t < -1e8:
            return True
        since = t - st.last_alert_t
        if RANK[o.level] > st.last_alert_rank:
            return True
        if st.last_alert_Z and o.Z < (1 - c.escalate_drop) * st.last_alert_Z:
            return True
        if o.level == "critical" and since >= c.critical_repeat:
            return True
        return since >= c.cooldown and abs(o.X) <= c.path_half_width + 0.5

    def _suggest(self, o, objs):
        """Heuristic: is the lane to the left or right of the user free within 8 m?"""
        def clearance(center):
            ds = [other.Z for other in objs
                  if other.tid != o.tid and other.Z < 8.0 and abs(other.X - center) < 1.1]
            return min(ds) if ds else 99.0
        left, right = clearance(-1.4), clearance(1.4)
        if max(left, right) < 5.0:
            return "Stop"
        return "Move left" if left > right else "Move right"

    def _message(self, o, suggestion):
        d = max(0.5, round(o.Z * 2) / 2)
        unit = "meter" if d == 1 else "meters"
        dist = f"{d:g} {unit}" if o.cue == "height" else f"about {d:g} {unit}"
        base = f"{LABELS.get(o.cls, o.cls)}, {dist}, {o.zone}"
        if o.level == "critical":
            return f"Stop. {base}. {suggestion}" if suggestion and suggestion != "Stop" else f"Stop. {base}"
        return base

    # --- main step -----------------------------------------------------
    def step(self, t, dets):
        c = self.cfg
        pairs = self.tracker.update(dets)
        objs = []
        for tid, d in pairs:
            l, tp, r, b = d.box
            h = b - tp
            if h < c.min_box_px or d.cls not in HEIGHT_PRIOR:
                continue
            w = max(r - l, 1.0)
            cut_v = b >= c.height - 3 or tp <= 2          # feet or head outside the frame
            cut_h = l <= 2 or r >= c.width - 2            # cut at the sides
            trunc = cut_v or cut_h
            if not cut_v:
                z_raw, cue, noise = c.fy * HEIGHT_PRIOR[d.cls] / h, "height", 1.0
            else:
                z_w = c.fx * WIDTH_PRIOR[d.cls] / w
                z_raw = min(z_w, c.near_field_dist) if cut_h else z_w
                cue, noise = ("near-field" if cut_h else "width"), c.width_sigma_rel / c.sigma_rel
            z_measurement = z_raw
            if c.car_height_calibration and d.cls == "car" and cue == "height":
                z_measurement = z_raw * c.car_height_factor
            st = self.states.get(tid)
            if st is None:
                st = TrackState(DistanceFilter(z_measurement, c.sigma_rel, c.accel_sigma), t, cue)
                self.states[tid] = st
            else:
                if cue != st.cue:
                    # the measurement changes meaning (height -> width), so the old speed is not
                    # trustworthy: restart the speed estimate instead of reading the step as motion
                    f0 = st.filt
                    f0.x0, f0.x1, f0.p00, f0.p01, f0.p11, f0.n = z_measurement, 0.0, (c.sigma_rel * z_measurement * noise) ** 2, 0.0, 4.0, 1
                    st.cue = cue
                elif c.smooth:
                    st.filt.update(z_measurement, t - st.last_t, noise)
                st.last_t = t
                st.age += 1
            f = st.filt
            if c.smooth:
                Z = f.x0
                velocity = f.x1
                sigma = f.sigma
                updates = f.n
            else:
                Z = z_measurement
                velocity = 0.0
                sigma = c.sigma_rel * z_measurement * noise
                updates = st.age

            ttc = (
                Z / (-velocity)
                if c.smooth and updates >= c.min_updates and velocity < -c.min_closing
                else None
            )
            X = ((l + r) / 2 - c.cx) * Z / c.fx
            o = ObjState(tid, d.cls, d.box, Z, sigma, velocity, ttc, X, zone_of(X), trunc, z_raw, cue)
            o.risk, o.level = self._risk(o)
            objs.append(o)
        for tid in list(self.states):
            if tid not in self.tracker.tracks:
                del self.states[tid]

        risk_sorted = sorted(objs, key=lambda o: -o.risk)
        res = FrameResult(t, risk_sorted)

        if c.rank_alerts:
            alert_candidates = sorted(
                risk_sorted[:c.top_k],
                key=lambda o: (-RANK[o.level], -o.risk)
            )
        else:
            alert_candidates = list(objs)

        last_spoken_before_frame = self.last_spoken

        for o in alert_candidates:
            st = self.states[o.tid]
            need_age = c.min_age_critical if o.level == "critical" else c.min_updates

            if RANK[o.level] < 1 or st.age < need_age:
                continue

            if not self._alertable(o, st, t):
                continue

            new_or_escalated = (
                st.last_alert_t < -1e8
                or RANK[o.level] > st.last_alert_rank
            )

            gap = (
                (0.0 if new_or_escalated else 0.5)
                if o.level == "critical"
                else c.global_gap
            )

            if t - last_spoken_before_frame < gap:
                continue

            suggestion = (
                self._suggest(o, objs)
                if o.level == "critical"
                and abs(o.X) <= c.path_half_width
                else None
            )

            message = self._message(o, suggestion)

            res.alerts.append({
                "tid": o.tid,
                "level": o.level,
                "message": message,
                "class": o.cls,
                "distance_m": round(o.Z, 2),
                "direction": o.zone,
                "risk": round(o.risk, 3)
            })

            if res.message is None:
                res.message = message
                res.alert_tid = o.tid
                res.alert_level = o.level

            st.last_alert_t = t
            st.last_alert_rank = RANK[o.level]
            st.last_alert_Z = o.Z

        if res.alerts:
            self.last_spoken = t

        return res
# ---------------------------------------------------------------- baseline
class Baseline:
    """Announce every detection within range at a fixed interval (no tracking, smoothing or ranking)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.last = -1e9
        self.mentioned = []

    def step(self, t, dets):
        c = self.cfg
        drawn, items = [], []
        self.mentioned = []

        for d in dets:
            if d.cls not in HEIGHT_PRIOR:
                continue

            h = d.box[3] - d.box[1]
            if h < c.min_box_px:
                continue

            z = c.fy * HEIGHT_PRIOR[d.cls] / h
            drawn.append((d.box, f"{LABELS[d.cls]} {z:.1f}m"))

            if z <= c.baseline_range:
                items.append((z, d.cls, d.box))

        if not items or t - self.last < c.baseline_interval - 1e-9:
            return None, 0, drawn

        self.last = t
        items.sort()

        self.mentioned = [(cls, box) for z, cls, box in items]

        msg = ". ".join(
            f"{LABELS[k]} {round(z)} {'meter' if round(z) == 1 else 'meters'}"
            for z, k, box in items
        )

        return msg, len(items), drawn