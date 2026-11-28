"""
eval_tracker.py  -  does the tracker keep ONE ID per real object?

Runs the OLD IoU-only tracker and the CURRENT tracker (assist_core.SimpleTracker) on IDENTICAL detections,
matches tracker outputs to KITTI ground-truth tracks (IoU >= 0.5, compatible class), and counts:

  IDs created          every ID the tracker handed out
  GT tracks matched    real objects that were detected and matched at least once
  extra IDs / GT track IDs beyond the first, per matched GT track  (fragmentation; ideal = 0)
  merged IDs           tracker IDs that were matched to more than one GT object (ID swaps; ideal = 0)
  unmatched IDs        IDs never matched to any GT object (false detections or unlabelled objects)

Usage (from C:\\datasets, next to the other scripts):
    python eval_tracker.py --seq 0019 0004 0013 --max-frames 200
    python eval_tracker.py --detector gt-noisy --seq 0004          # no YOLO, simulated detections (self-test)

Detections are computed once per frame and shared by both trackers, so the comparison is fair.
"""
import argparse
import os
from collections import defaultdict

from assist_core import Det, SimpleTracker, iou
from eval_detector import COMPAT, GT2DET, build_detector, match
from kitti_prepare import DEFAULT_ROOT, get_paths, list_frames, read_labels


class OldIoUTracker:
    """The tracker used before the fix: greedy IoU only (IoU >= 0.3, max age 5 frames)."""

    def __init__(self, iou_thr=0.3, max_age=5):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks, self.next_id = {}, 1

    def update(self, dets):
        cand = []
        for ti, tr in self.tracks.items():
            for di, d in enumerate(dets):
                if d.cls == tr["cls"]:
                    v = iou(tr["box"], d.box)
                    if v >= self.iou_thr:
                        cand.append((v, ti, di))
        cand.sort(reverse=True)
        used_t, assign = set(), {}
        for v, ti, di in cand:
            if ti in used_t or di in assign:
                continue
            used_t.add(ti)
            assign[di] = ti
        out, seen = [], set()
        for di, d in enumerate(dets):
            if di in assign:
                ti = assign[di]
            else:
                ti = self.next_id
                self.next_id += 1
            self.tracks[ti] = {"box": d.box, "cls": d.cls, "missed": 0}
            seen.add(ti)
            out.append((ti, d))
        for ti in list(self.tracks):
            if ti not in seen:
                self.tracks[ti]["missed"] += 1
                if self.tracks[ti]["missed"] > self.max_age:
                    del self.tracks[ti]
        return out


class Counter:
    def __init__(self):
        self.gt_to_ids = defaultdict(set)
        self.id_to_gt = defaultdict(set)
        self.all_ids = set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--seq", nargs="+", default=["0019", "0004", "0013"])
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--detector", choices=["yolo", "gt-noisy"], default="yolo")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()

    P = get_paths(a.root)
    detector = build_detector(a)
    need_img = a.detector == "yolo"
    import cv2

    print(f"{'seq':>5} {'tracker':>9} {'IDs created':>12} {'GT matched':>11} {'extra IDs/GT':>13} "
          f"{'merged IDs':>11} {'unmatched IDs':>14}")
    totals = {"old": defaultdict(float), "current": defaultdict(float)}
    for sq in a.seq:
        objs = read_labels(os.path.join(P["lab"], sq + ".txt"))
        by_frame = defaultdict(list)
        for o in objs:
            by_frame[o["frame"]].append(o)
        frames = list_frames(P["img"], sq) if need_img else None
        nframes = min(a.max_frames, len(frames) if frames else (max(by_frame) + 1))

        trackers = {"old": OldIoUTracker(), "current": SimpleTracker()}
        counters = {k: Counter() for k in trackers}
        for f in range(nframes):
            img = cv2.imread(frames[f]) if need_img else None
            raw = detector(img, by_frame[f])                           # [(cls, box, conf)], computed ONCE
            dets = [Det(c, b, s) for c, b, s in raw]
            gt = [o for o in by_frame[f] if o["cls"] in GT2DET and o["truncated"] <= 0.5
                  and o["occluded"] <= 2 and (o["bbox"][3] - o["bbox"][1]) >= 25]
            for name, tr in trackers.items():
                pairs = tr.update(dets)
                cnt = counters[name]
                cnt.all_ids.update(tid for tid, _ in pairs)
                det_tuples = [(d.cls, d.box, d.conf) for _, d in pairs]
                for o, bi in match(gt, det_tuples, a.iou):
                    if bi is not None:
                        tid = pairs[bi][0]
                        cnt.gt_to_ids[o["track_id"]].add(tid)
                        cnt.id_to_gt[tid].add(o["track_id"])

        for name, cnt in counters.items():
            created = trackers[name].next_id - 1
            matched = len(cnt.gt_to_ids)
            extra = sum(len(v) - 1 for v in cnt.gt_to_ids.values())
            merged = sum(1 for v in cnt.id_to_gt.values() if len(v) > 1)
            unmatched = len(cnt.all_ids) - len(cnt.id_to_gt)
            per = extra / matched if matched else float("nan")
            print(f"{sq:>5} {name:>9} {created:>12} {matched:>11} {per:>13.2f} {merged:>11} {unmatched:>14}")
            t = totals[name]
            t["created"] += created; t["matched"] += matched; t["extra"] += extra
            t["merged"] += merged; t["unmatched"] += unmatched

    print("\nALL SEQUENCES")
    for name, t in totals.items():
        per = t["extra"] / t["matched"] if t["matched"] else float("nan")
        print(f"{'':>5} {name:>9} {int(t['created']):>12} {int(t['matched']):>11} {per:>13.2f} "
              f"{int(t['merged']):>11} {int(t['unmatched']):>14}")
    print("\nextra IDs/GT: lower is better (0 = one ID per object). merged IDs: lower is better.")
    print("unmatched IDs include detections of objects KITTI does not label, so do not expect 0.")


if __name__ == "__main__":
    main()