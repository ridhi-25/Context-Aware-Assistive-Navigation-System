"""
eval_cues.py (v3)  -  distance experiment with geometric cues, NO neural network needed.

Uses the 2D boxes from the KITTI labels (perfect detector = upper bound) and compares
estimated distance with the LiDAR-based ground truth.

  B  known-size pinhole : Z = fy * H_prior / box_height_px
  C  ground-plane       : Z = fy * cam_height / (box_bottom_row - v_h)
                          v_h = horizon row; default cy, or fitted with --horizon fit
  B+C mean              : plain average
  B+C weighted          : inverse-variance fusion, sigma_B = 0.07*Z,
                          sigma_C = Z^2 * dv / (fy * cam_height)

Ground truth (--gt):
  face   : distance to the nearest visible face = z - half extent of the 3D box along z
  center : the raw KITTI z (distance to the 3D box centre)
Report both in the paper and say which is which.

Usage (from C:\\datasets, with kitti_prepare.py in the same folder):
    python eval_cues.py                          # all sequences, face GT, cam height 1.65
    python eval_cues.py --gt center
    python eval_cues.py --split tune --dv 6      # set parameters on even-numbered sequences
    python eval_cues.py --split test --dv 6      # report final numbers on odd-numbered ones
"""
import argparse
import csv
import math
import os
import statistics
from collections import defaultdict

from kitti_prepare import DEFAULT_ROOT, get_paths, read_calib, read_labels

PRIOR_H = {"Pedestrian": 1.75, "Cyclist": 1.75, "Car": 1.55, "Van": 2.0, "Truck": 3.2}
GROUP = {"Pedestrian": "Pedestrian+Cyclist", "Cyclist": "Pedestrian+Cyclist",
         "Car": "Vehicles", "Van": "Vehicles", "Truck": "Vehicles"}
BUCKETS = [(5, 10), (10, 20), (20, 40)]
SKIP_FRAMES = 30          # same frames skipped as before, so results stay comparable
SIGMA_B_REL = 0.07


def gt_distance(o, mode):
    if mode == "center":
        return o["depth"]
    half_z = 0.5 * (abs(math.sin(o["ry"])) * o["l"] + abs(math.cos(o["ry"])) * o["w"])
    return o["depth"] - half_z


def eligible(o, min_depth, max_depth, max_occ=1):
    return (o["cls"] in PRIOR_H and o["truncated"] <= 0.15 and o["occluded"] <= max_occ
            and min_depth <= o["depth"] <= max_depth and (o["bbox"][3] - o["bbox"][1]) >= 20
            and o["bbox"][3] < 372)


def fit_horizon(P, seqs, a):
    """One-time calibration: v_h = median(b - fy*h/Z_gt) over calibration objects."""
    vals = []
    for s in seqs:
        objs = read_labels(os.path.join(P["lab"], s + ".txt"))
        cal = read_calib(os.path.join(P["cal"], s + ".txt"))
        for o in objs:
            if o["frame"] < SKIP_FRAMES or not eligible(o, a.min_depth, a.max_depth, a.max_occ):
                continue
            gt = gt_distance(o, a.gt)
            if gt >= 1:
                vals.append(o["bbox"][3] - cal["fy"] * a.cam_height / gt)
    return statistics.median(vals), len(vals)


def summarize(pairs):
    errs = [e - g for g, e in pairs]
    rel = [abs(e - g) / g for g, e in pairs]
    n = len(pairs)
    return {"n": n, "MAE_m": sum(abs(x) for x in errs) / n, "bias_m": sum(errs) / n,
            "median_rel_%": 100 * statistics.median(rel),
            "within_10%": 100 * sum(r <= 0.10 for r in rel) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--cam-height", type=float, default=1.65)
    ap.add_argument("--gt", choices=["face", "center"], default="face")
    ap.add_argument("--dv", type=float, default=8.0, help="assumed ground-plane row error in pixels")
    ap.add_argument("--split", choices=["all", "tune", "test"], default="all")
    ap.add_argument("--min-depth", type=float, default=5.0)
    ap.add_argument("--max-depth", type=float, default=40.0)
    ap.add_argument("--horizon", choices=["cy", "fit"], default="cy",
                    help="cy = assume level camera; fit = calibrate on even-numbered sequences")
    ap.add_argument("--max-occ", type=int, default=1,
                    help="0 = only fully visible objects, 1 = also partly occluded (default)")
    ap.add_argument("--per-seq", action="store_true", help="also print a per-sequence table")
    ap.add_argument("--csv", default="cue_results_v3.csv")
    a = ap.parse_args()

    P = get_paths(a.root)
    all_seqs = sorted(f[:-4] for f in os.listdir(P["lab"]) if f.endswith(".txt"))
    seqs = all_seqs
    if a.split == "tune":
        seqs = [s for s in seqs if int(s) % 2 == 0]
    elif a.split == "test":
        seqs = [s for s in seqs if int(s) % 2 == 1]
    print(f"split={a.split}  sequences={len(seqs)}  gt={a.gt}  cam_h={a.cam_height}  dv={a.dv}px  horizon={a.horizon}")
    v_h_fit = None
    if a.horizon == "fit":
        calib_seqs = [x for x in all_seqs if int(x) % 2 == 0]
        v_h_fit, n_fit = fit_horizon(P, calib_seqs, a)
        cal0 = read_calib(os.path.join(P["cal"], all_seqs[0] + ".txt"))
        tilt = math.degrees(math.atan((cal0["cy"] - v_h_fit) / cal0["fy"]))
        print(f"fitted horizon row v_h = {v_h_fit:.1f} px (cy = {cal0['cy']:.1f}), "
              f"equivalent tilt {tilt:+.2f} deg (positive = pitched down), from {n_fit} samples")
        if a.split != "test":
            print("NOTE: fitted on even sequences, so results on those sequences are in-sample. "
                  "Report --split test.")
    print()
    seq_store = defaultdict(list)
    seq_cy = {}

    store = defaultdict(list)
    for s in seqs:
        objs = read_labels(os.path.join(P["lab"], s + ".txt"))
        cal = read_calib(os.path.join(P["cal"], s + ".txt"))
        fy, cy = cal["fy"], cal["cy"]
        seq_cy[s] = cy
        for o in objs:
            if o["frame"] < SKIP_FRAMES or not eligible(o, a.min_depth, a.max_depth, a.max_occ):
                continue
            l, t, r, b = o["bbox"]
            gt = gt_distance(o, a.gt)
            if gt < 1:
                continue
            zb = fy * PRIOR_H[o["cls"]] / (b - t)
            est = {"B pinhole": zb}
            vh = cy if v_h_fit is None else v_h_fit
            if b - vh > 5:
                zc = fy * a.cam_height / (b - vh)
                sb = SIGMA_B_REL * zb
                sc = zb ** 2 * a.dv / (fy * a.cam_height)
                wb, wc = 1 / sb ** 2, 1 / sc ** 2
                est["C ground-plane"] = zc
                est["B+C mean"] = 0.5 * (zb + zc)
                est["B+C weighted"] = (wb * zb + wc * zc) / (wb + wc)
            for cue, z in est.items():
                if GROUP[o["cls"]] == "Pedestrian+Cyclist":
                    seq_store[(s, cue)].append(abs(z - gt) / gt <= 0.10)
                for lo, hi in BUCKETS:
                    if lo <= o["depth"] < hi:
                        store[(cue, GROUP[o["cls"]], f"{lo}-{hi} m")].append((gt, z))
                        store[(cue, GROUP[o["cls"]], "ALL")].append((gt, z))

    order = {"B pinhole": 0, "C ground-plane": 1, "B+C mean": 2, "B+C weighted": 3}
    rows = []
    print(f"{'cue':<16}{'group':<20}{'range':<9}{'n':>7}{'MAE (m)':>9}{'bias (m)':>10}{'med rel %':>11}{'within 10%':>12}")
    for key in sorted(store, key=lambda k: (k[1], k[2] != "ALL", k[2], order[k[0]])):
        sm = summarize(store[key])
        rows.append({"cue": key[0], "group": key[1], "range": key[2], **sm})
        print(f"{key[0]:<16}{key[1]:<20}{key[2]:<9}{sm['n']:>7}{sm['MAE_m']:>9.2f}{sm['bias_m']:>10.2f}"
              f"{sm['median_rel_%']:>11.1f}{sm['within_10%']:>11.1f}%")

    if a.per_seq:
        print("\nPer-sequence, Pedestrian+Cyclist, share within 10%")
        print(f"{'seq':>4} {'n':>6} {'cy':>7}" + "".join(f"{c:>16}" for c in order))
        macro = {c: [] for c in order}
        for sq in seqs:
            n = len(seq_store.get((sq, "B pinhole"), []))
            if n == 0:
                continue
            cells = ""
            for c in order:
                v = seq_store.get((sq, c))
                if v:
                    pct = 100 * sum(v) / len(v)
                    cells += f"{pct:>15.1f}%"
                    if n >= 50:
                        macro[c].append(pct)
                else:
                    cells += f"{'-':>16}"
            print(f"{sq:>4} {n:>6} {seq_cy[sq]:>7.1f}" + cells)
        print(f"{'avg':>4} {'(n>=50)':>14}" + "".join(
            f"{(sum(macro[c]) / len(macro[c]) if macro[c] else float('nan')):>15.1f}%" for c in order))

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cue", "group", "range", "n", "MAE_m", "bias_m",
                                          "median_rel_%", "within_10%"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {a.csv}")


if __name__ == "__main__":
    main()