"""
eval_detector.py  -  distance evaluation with REAL detections (and optionally a metric depth model).

Same ground truth, filters and metrics as eval_cues.py, but the 2D boxes now come from a detector,
so detector errors are included. Each eligible KITTI object is matched to a detection (IoU >= 0.5,
compatible class); the cues are computed from the DETECTED box and the DETECTED class prior.

Cues
  B pinhole        Z = fy * H_prior(detected class) / box_height
  C ground-plane   Z = fy * cam_height / (box_bottom - v_h)       (v_h fitted on even sequences)
  A depth model    percentiles (p50 = median, p20 = nearer) of metric depth in the central\n                   part of the box   (--depth da2, --depth-pcts 50 20 10)
  fused variants   inverse-variance weighted; sigma_B = 0.07 Z, sigma_A = 0.10 Z, sigma_C from --dv

Install (once):
    pip install ultralytics transformers torch

Run in this order (from C:\\datasets, next to kitti_prepare.py and eval_cues.py):
    python eval_detector.py --detector gt-noisy --split test             # self-test, no models needed
    python eval_detector.py --detector yolo --split test --stride 5      # YOLO only
    python eval_detector.py --detector yolo --depth da2 --split test --stride 5

Calibrated height prior (fitted on even sequences, evaluated on odd ones) and class breakdown:
    python eval_detector.py --detector yolo --split test --stride 2 --prior fit --by-class

Notes
  * --split test uses odd-numbered sequences; the horizon is fitted on even ones.
  * --stride N evaluates every Nth frame (5 keeps CPU runs manageable).
  * Weights download automatically on first use (internet needed once).
  * The metric depth model was fine-tuned on Virtual KITTI 2, a synthetic copy of KITTI-style
    scenes, so KITTI results for cue A are probably optimistic. State this in the paper.
"""
import argparse
import csv
import os
import random
import statistics
import time
from collections import defaultdict

import numpy as np

from eval_cues import (BUCKETS, GROUP, SIGMA_B_REL, SKIP_FRAMES, eligible, fit_horizon,
                       gt_distance, summarize)
from kitti_prepare import DEFAULT_ROOT, get_paths, list_frames, read_calib, read_labels

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
COCO = {0: "person", 2: "car", 5: "bus", 7: "truck"}
DET_PRIOR = {"person": 1.75, "car": 1.55, "truck": 3.2, "bus": 3.2}
COMPAT = {"person": {"Pedestrian", "Cyclist"}, "car": {"Car", "Van"},
          "truck": {"Truck", "Van"}, "bus": {"Truck", "Van"}}
GT2DET = {"Pedestrian": "person", "Cyclist": "person", "Car": "car", "Van": "car", "Truck": "truck"}
SIGMA_A_REL = 0.10


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(ev, dets, thr):
    """Greedy one-to-one matching of eligible GT objects to detections. Returns [(obj, det_index|None)]."""
    used, out = set(), []
    for o in ev:
        best, bi = 0.0, -1
        for i, (dc, db, _) in enumerate(dets):
            if i in used or o["cls"] not in COMPAT[dc]:
                continue
            v = iou(o["bbox"], db)
            if v > best:
                best, bi = v, i
        if best >= thr:
            used.add(bi)
            out.append((o, bi))
        else:
            out.append((o, None))
    return out


def bucket_of(depth):
    for lo, hi in BUCKETS:
        if lo <= depth < hi:
            return f"{lo}-{hi} m"
    return None


# ------------------------------------------------------------------ detectors
def build_detector(a):
    if a.detector == "gt-noisy":
        rng = random.Random(0)

        def det(img, frame_objs):
            out = []
            for o in frame_objs:
                if o["cls"] not in GT2DET:
                    continue
                l, t, r, b = o["bbox"]
                w, h, s = r - l, b - t, a.noise
                box = (l + rng.gauss(0, s * w), t + rng.gauss(0, s * h),
                       r + rng.gauss(0, s * w), b + rng.gauss(0, s * h))
                out.append((GT2DET[o["cls"]], box, 0.9))
            return out
        return det

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed. Run: pip install ultralytics")
    model = YOLO(a.weights, task="detect")

    def det(img, frame_objs):
        res = model.predict(img, conf=a.conf, classes=list(COCO), imgsz=a.imgsz, verbose=False)[0]
        out = []
        for bx in res.boxes:
            out.append((COCO[int(bx.cls)], tuple(float(v) for v in bx.xyxy[0].tolist()), float(bx.conf)))
        return out
    return det


# ------------------------------------------------------------------ depth
def build_depth(a):
    if a.depth == "none":
        return None
    if a.depth == "fake":                       # self-test only
        return lambda img: np.full(img.shape[:2], 20.0, dtype=np.float32)
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError:
        raise SystemExit("Run: pip install transformers torch   (transformers >= 4.45 needed)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(dev).eval()
    print(f"depth model loaded on {dev}")
    state = {"printed": False}

    def depth(img):
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        inputs = proc(images=rgb, return_tensors="pt").to(dev)
        with torch.no_grad():
            d = model(**inputs).predicted_depth
        d = torch.nn.functional.interpolate(d.unsqueeze(1), size=img.shape[:2], mode="bicubic",
                                            align_corners=False).squeeze().cpu().numpy()
        if not state["printed"]:
            print(f"first depth map: min {d.min():.1f}  median {np.median(d):.1f}  max {d.max():.1f} "
                  f"(should be metres)")
            state["printed"] = True
        return d
    return depth


def fuse(pairs):
    w = [1.0 / s ** 2 for _, s in pairs]
    return sum(wi * z for wi, (z, _) in zip(w, pairs)) / sum(w)


def fit_height_prior(P, seqs, a, detector, need_img):
    """One-time calibration: effective height per detected class for THIS detector's boxes."""
    import cv2
    hs, ratios = defaultdict(list), defaultdict(list)
    for sq in seqs:
        objs = read_labels(os.path.join(P["lab"], sq + ".txt"))
        fy = read_calib(os.path.join(P["cal"], sq + ".txt"))["fy"]
        by_frame = defaultdict(list)
        for o in objs:
            by_frame[o["frame"]].append(o)
        frames = list_frames(P["img"], sq) if need_img else None
        nframes = len(frames) if frames else (max(by_frame) + 1)
        print(f"  fitting prior on sequence {sq}", flush=True)
        for f in range(SKIP_FRAMES, nframes):
            if f % a.stride:
                continue
            ev = [o for o in by_frame.get(f, []) if eligible(o, a.min_depth, a.max_depth, a.max_occ)]
            if not ev:
                continue
            img = cv2.imread(frames[f]) if need_img else None
            dets = detector(img, by_frame[f])
            for o, bi in match(ev, dets, a.iou):
                if bi is None:
                    continue
                dc, (l, t, r, b), _ = dets[bi]
                gt = gt_distance(o, a.gt)
                if gt < 1 or b - t < 10:
                    continue
                hs[dc].append(gt * (b - t) / fy)
                ratios[dc].append((b - t) / (o["bbox"][3] - o["bbox"][1]))
    prior = dict(DET_PRIOR)
    print("calibrated height prior (class: default -> fitted, median box-height ratio detector/KITTI)")
    for dc, v in sorted(hs.items()):
        if dc not in a.fit_classes:
            print(f"  {dc:<7} n={len(v):>5}  not calibrated (mixed KITTI classes), keeping {DET_PRIOR[dc]:.2f} m   "
                  f"ratio {statistics.median(ratios[dc]):.3f}")
        elif len(v) >= 30:
            prior[dc] = statistics.median(v)
            print(f"  {dc:<7} n={len(v):>5}  {DET_PRIOR[dc]:.2f} m -> {prior[dc]:.2f} m   "
                  f"ratio {statistics.median(ratios[dc]):.3f}")
        else:
            print(f"  {dc:<7} n={len(v):>5}  too few samples, keeping {DET_PRIOR[dc]:.2f} m")
    return prior


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--detector", choices=["yolo", "gt-noisy"], default="yolo")
    ap.add_argument("--weights", default="yolov8s.pt",
                    help="YOLO weights or an exported model (.onnx / OpenVINO folder)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size in pixels (smaller = faster)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=0.03, help="gt-noisy: box jitter, fraction of box size")
    ap.add_argument("--depth", choices=["none", "da2", "fake"], default="none")
    ap.add_argument("--split", choices=["all", "tune", "test"], default="test")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--gt", choices=["face", "center"], default="face")
    ap.add_argument("--cam-height", type=float, default=1.65)
    ap.add_argument("--horizon", choices=["cy", "fit"], default="fit")
    ap.add_argument("--dv", type=float, default=8.0)
    ap.add_argument("--max-occ", type=int, default=0)
    ap.add_argument("--min-depth", type=float, default=5.0)
    ap.add_argument("--max-depth", type=float, default=40.0)
    ap.add_argument("--prior", choices=["fixed", "fit"], default="fixed",
                    help="fit = calibrate the class height prior on even sequences")
    ap.add_argument("--by-class", action="store_true", help="also report per KITTI class")
    ap.add_argument("--fit-classes", nargs="+", default=["person", "car"],
                    help="detector classes whose height prior is calibrated (truck/bus mix several KITTI classes)")
    ap.add_argument("--depth-pcts", nargs="+", type=int, default=[50, 20, 10],
                    help="percentiles of depth inside the box to report as separate A cues (lower = nearer)")
    ap.add_argument("--fuse-pct", type=int, default=20, help="percentile used in the A fusion variants")
    ap.add_argument("--csv", default="detector_results.csv")
    a = ap.parse_args()

    if a.fuse_pct not in a.depth_pcts:
        a.depth_pcts.append(a.fuse_pct)
    order = (["B pinhole", "C ground-plane"] + [f"A p{p}" for p in a.depth_pcts]
             + ["B+C weighted", "A+B weighted", "A+B+C weighted"])

    P = get_paths(a.root)
    all_seqs = sorted(f[:-4] for f in os.listdir(P["lab"]) if f.endswith(".txt"))
    seqs = all_seqs
    if a.split == "tune":
        seqs = [s for s in all_seqs if int(s) % 2 == 0]
    elif a.split == "test":
        seqs = [s for s in all_seqs if int(s) % 2 == 1]

    v_h = None
    if a.horizon == "fit":
        v_h, n_fit = fit_horizon(P, [s for s in all_seqs if int(s) % 2 == 0], a)
        print(f"fitted horizon row v_h = {v_h:.1f} px from {n_fit} samples (even sequences)")
    print(f"detector={a.detector} depth={a.depth} split={a.split} stride={a.stride} "
          f"gt={a.gt} max_occ={a.max_occ}\n")

    detector, depth = build_detector(a), build_depth(a)
    need_img = a.detector == "yolo" or a.depth != "none"
    import cv2

    prior = DET_PRIOR
    if a.prior == "fit":
        print("fitting height prior on even-numbered sequences ...")
        prior = fit_height_prior(P, [x for x in all_seqs if int(x) % 2 == 0], a, detector, need_img)
        if a.split != "test":
            print("NOTE: prior fitted on even sequences, so results on those are in-sample. Use --split test.")
        print()

    store = defaultdict(list)
    seq_store = defaultdict(list)
    n_eval, n_match = defaultdict(int), defaultdict(int)
    rec_eval, rec_match = defaultdict(int), defaultdict(int)
    t_det, t_dep, n_frames = 0.0, 0.0, 0

    for s in seqs:
        objs = read_labels(os.path.join(P["lab"], s + ".txt"))
        cal = read_calib(os.path.join(P["cal"], s + ".txt"))
        fy, cy = cal["fy"], cal["cy"]
        vh = cy if v_h is None else v_h
        by_frame = defaultdict(list)
        for o in objs:
            by_frame[o["frame"]].append(o)
        frames = list_frames(P["img"], s) if need_img else None
        nframes = len(frames) if frames else (max(by_frame) + 1)
        print(f"sequence {s}: {nframes} frames", flush=True)

        for f in range(SKIP_FRAMES, nframes):
            if f % a.stride:
                continue
            ev = [o for o in by_frame.get(f, []) if eligible(o, a.min_depth, a.max_depth, a.max_occ)]
            if not ev:
                continue
            img = cv2.imread(frames[f]) if need_img else None
            t0 = time.perf_counter()
            dets = detector(img, by_frame[f])
            t1 = time.perf_counter()
            dmap = depth(img) if depth else None
            t2 = time.perf_counter()
            t_det += t1 - t0
            t_dep += t2 - t1
            n_frames += 1

            for o, bi in match(ev, dets, a.iou):
                grp = GROUP[o["cls"]]
                bk = bucket_of(o["depth"])
                n_eval[grp] += 1
                rec_eval[(grp, bk)] += 1
                rec_eval[("cls:" + o["cls"], "ALL")] += 1
                if bi is None:
                    continue
                n_match[grp] += 1
                rec_match[(grp, bk)] += 1
                rec_match[("cls:" + o["cls"], "ALL")] += 1
                dc, (l, t, r, b), _ = dets[bi]
                gt = gt_distance(o, a.gt)
                if gt < 1 or b - t < 10:
                    continue

                zb = fy * prior[dc] / (b - t)
                sb = SIGMA_B_REL * zb
                est = {"B pinhole": zb}
                zc = sc = za = None
                if b - vh > 5:
                    zc = fy * a.cam_height / (b - vh)
                    sc = zb ** 2 * a.dv / (fy * a.cam_height)
                    est["C ground-plane"] = zc
                    est["B+C weighted"] = fuse([(zb, sb), (zc, sc)])
                if dmap is not None:
                    h_img, w_img = dmap.shape
                    bw, bh = r - l, b - t
                    x0, x1 = int(max(0, l + 0.25 * bw)), int(min(w_img, r - 0.25 * bw))
                    y0, y1 = int(max(0, t + 0.25 * bh)), int(min(h_img, b - 0.25 * bh))
                    if x1 > x0 and y1 > y0:
                        patch = dmap[y0:y1, x0:x1]
                        for p in a.depth_pcts:
                            est[f"A p{p}"] = float(np.percentile(patch, p))
                        za = est[f"A p{a.fuse_pct}"]
                        sa = SIGMA_A_REL * zb
                        est["A+B weighted"] = fuse([(za, sa), (zb, sb)])
                        if zc is not None:
                            est["A+B+C weighted"] = fuse([(za, sa), (zb, sb), (zc, sc)])

                for cue, z in est.items():
                    if grp == "Pedestrian+Cyclist":
                        seq_store[(s, cue)].append(abs(z - gt) / gt <= 0.10)
                    if a.by_class:
                        store[(cue, "cls:" + o["cls"], "ALL")].append((gt, z))
                    for lo, hi in BUCKETS:
                        if lo <= o["depth"] < hi:
                            store[(cue, grp, f"{lo}-{hi} m")].append((gt, z))
                            store[(cue, grp, "ALL")].append((gt, z))

    print("\nDetection recall on eligible objects (matched / evaluated)")
    for g in sorted(n_eval):
        print(f"  {g:<20}{n_match[g]:>7} / {n_eval[g]:<7} = {100 * n_match[g] / n_eval[g]:.1f}%")
    print("\nRecall by distance range")
    for g in sorted(n_eval):
        cells = []
        for lo, hi in BUCKETS:
            k = (g, f"{lo}-{hi} m")
            if rec_eval[k]:
                cells.append(f"{lo}-{hi} m: {100 * rec_match[k] / rec_eval[k]:.0f}% (n={rec_eval[k]})")
        print(f"  {g:<20}" + "   ".join(cells))
    if a.by_class:
        print("Recall by KITTI class")
        for k in sorted(k for k in rec_eval if k[0].startswith("cls:")):
            print(f"  {k[0][4:]:<12}{100 * rec_match[k] / rec_eval[k]:.1f}%  (n={rec_eval[k]})")
    if n_frames:
        print(f"\nTiming per evaluated frame: detector {1000 * t_det / n_frames:.0f} ms, "
              f"depth {1000 * t_dep / n_frames:.0f} ms  ({n_frames} frames)")

    rows = []
    print(f"\n{'cue':<17}{'group':<20}{'range':<9}{'n':>7}{'MAE (m)':>9}{'bias (m)':>10}"
          f"{'med rel %':>11}{'within 10%':>12}")
    for key in sorted(store, key=lambda k: (k[1], k[2] != "ALL", k[2], order.index(k[0]))):
        sm = summarize(store[key])
        rows.append({"cue": key[0], "group": key[1], "range": key[2], **sm})
        print(f"{key[0]:<17}{key[1]:<20}{key[2]:<9}{sm['n']:>7}{sm['MAE_m']:>9.2f}{sm['bias_m']:>10.2f}"
              f"{sm['median_rel_%']:>11.1f}{sm['within_10%']:>11.1f}%")

    cues = [c for c in order if any(k[1] == c for k in seq_store)]
    print("\nPer-sequence, Pedestrian+Cyclist, share within 10%")
    print(f"{'seq':>4} {'n':>6}" + "".join(f"{c:>17}" for c in cues))
    macro = {c: [] for c in cues}
    for sq in seqs:
        n = len(seq_store.get((sq, "B pinhole"), []))
        if n == 0:
            continue
        cells = ""
        for c in cues:
            v = seq_store.get((sq, c))
            if v:
                p = 100 * sum(v) / len(v)
                cells += f"{p:>16.1f}%"
                if n >= 30:
                    macro[c].append(p)
            else:
                cells += f"{'-':>17}"
        print(f"{sq:>4} {n:>6}" + cells)
    print(f"{'avg':>4} {'(n>=30)':>6}" + "".join(
        f"{(sum(macro[c]) / len(macro[c]) if macro[c] else float('nan')):>16.1f}%" for c in cues))

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cue", "group", "range", "n", "MAE_m", "bias_m",
                                          "median_rel_%", "within_10%"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {a.csv}")


if __name__ == "__main__":
    main()