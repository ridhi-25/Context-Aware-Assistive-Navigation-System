"""
kitti_prepare.py  -  helper for the KITTI Tracking dataset (training split only,
because the testing split has no labels).

Usage (PowerShell, from C:\\datasets):
    python kitti_prepare.py check
    python kitti_prepare.py video --seq 0 1 2            # plain mp4s
    python kitti_prepare.py video --seq 0 --draw         # mp4 with GT boxes + distance
    python kitti_prepare.py video --all

Options:
    --root   dataset root (default C:\\datasets\\kitti_tracking)
    --out    output folder for videos (default C:\\datasets\\kitti_videos)

Needs:  pip install opencv-python numpy      (only the 'video' command needs them)

Label columns (KITTI tracking, per line):
    frame, track_id, type, truncated, occluded, alpha,
    bbox_left, bbox_top, bbox_right, bbox_bottom,
    height, width, length, x, y, z, rotation_y
x, y, z are in the camera frame (metres): x right, y down, z forward.
y is the BOTTOM-centre of the object, so for objects standing on the road
y is roughly the camera height above ground.
"""
import argparse
import glob
import math
import os
from collections import Counter, defaultdict

DEFAULT_ROOT = r"C:\datasets\kitti_tracking"
DEFAULT_OUT = r"C:\datasets\kitti_videos"
FPS = 10  # KITTI tracking is recorded at about 10 frames per second


# ----------------------------------------------------------------- paths
def get_paths(root):
    return {
        "img": os.path.join(root, "data_tracking_image_2", "training", "image_02"),
        "lab": os.path.join(root, "data_tracking_label_2", "training", "label_02"),
        "cal": os.path.join(root, "data_tracking_calib", "training", "calib"),
    }


def seq_name(i):
    return f"{int(i):04d}"


# ----------------------------------------------------------------- loaders
def read_calib(path):
    """Return intrinsics of the left colour camera (P2): fx, fy, cx, cy in pixels."""
    with open(path) as f:
        for line in f:
            if line.startswith("P2:"):
                v = [float(t) for t in line.split()[1:]]
                return {"fx": v[0], "cx": v[2], "fy": v[5], "cy": v[6]}
    raise ValueError(f"No P2 line in {path}")


def read_labels(path):
    """Return a list of object dicts. 'DontCare' regions are skipped."""
    objs = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 17 or p[2] == "DontCare":
                continue
            x, y, z = float(p[13]), float(p[14]), float(p[15])
            objs.append({
                "frame": int(p[0]),
                "track_id": int(p[1]),
                "cls": p[2],
                "truncated": float(p[3]),
                "occluded": int(float(p[4])),
                "bbox": tuple(float(t) for t in p[6:10]),  # l, t, r, b (pixels)
                "h": float(p[10]), "w": float(p[11]), "l": float(p[12]),
                "x": x, "y": y, "z": z,
                "ry": float(p[16]),
                "depth": z,                      # forward distance (ground truth)
                "range": math.hypot(x, z),       # straight-line ground distance
            })
    return objs


def list_frames(img_dir, seq):
    return sorted(glob.glob(os.path.join(img_dir, seq, "*.png")))


# ----------------------------------------------------------------- check
def cmd_check(root):
    P = get_paths(root)
    for k, v in P.items():
        print(f"{k}: {v}  ->  {'OK' if os.path.isdir(v) else 'MISSING'}")
    if not all(os.path.isdir(v) for v in P.values()):
        print("\nFix the missing folders above (use --root if your path differs).")
        return

    seqs = sorted(d for d in os.listdir(P["img"]) if os.path.isdir(os.path.join(P["img"], d)))
    print(f"\n{len(seqs)} training sequences found\n")
    print(f"{'seq':>4} {'frames':>7} {'objects':>8} {'tracks':>7}  classes")

    all_objs = []
    problems = []
    for s in seqs:
        frames = list_frames(P["img"], s)
        lab_path = os.path.join(P["lab"], s + ".txt")
        cal_path = os.path.join(P["cal"], s + ".txt")
        if not os.path.isfile(lab_path) or not os.path.isfile(cal_path):
            problems.append(f"{s}: missing label or calib file")
            continue
        objs = read_labels(lab_path)
        all_objs += objs
        tracks = {o["track_id"] for o in objs}
        cls = Counter(o["cls"] for o in objs)
        top = ", ".join(f"{c}:{n}" for c, n in cls.most_common(3))
        print(f"{s:>4} {len(frames):>7} {len(objs):>8} {len(tracks):>7}  {top}")
        if len(frames) == 0:
            problems.append(f"{s}: no PNG frames (incomplete extraction?)")

    print("\nGround-truth distance (z, metres) per class")
    by_cls = defaultdict(list)
    for o in all_objs:
        by_cls[o["cls"]].append(o["depth"])
    for c, d in sorted(by_cls.items(), key=lambda kv: -len(kv[1])):
        d = sorted(d)
        med = d[len(d) // 2]
        print(f"  {c:<15} n={len(d):>6}  min={d[0]:5.1f}  median={med:5.1f}  max={d[-1]:5.1f}")

    near = [o for o in all_objs if 1 <= o["depth"] <= 8]
    print(f"\nObject-frames with GT distance in 1-8 m: {len(near)} of {len(all_objs)}")

    cal = read_calib(os.path.join(P["cal"], seqs[0] + ".txt"))
    print(f"\nCamera intrinsics (seq {seqs[0]}): fx={cal['fx']:.1f} fy={cal['fy']:.1f} "
          f"cx={cal['cx']:.1f} cy={cal['cy']:.1f}")

    ped = [o["y"] for o in all_objs if o["cls"] in ("Pedestrian", "Cyclist") and o["truncated"] < 0.1]
    if ped:
        ped.sort()
        print(f"Camera height estimate from label y of pedestrians/cyclists: "
              f"median {ped[len(ped)//2]:.2f} m")

    print("\nPROBLEMS:" if problems else "\nNo problems found.")
    for p in problems:
        print("  -", p)


# ----------------------------------------------------------------- video
def cmd_video(root, out, seqs, draw):
    import cv2  # imported here so 'check' works without OpenCV

    P = get_paths(root)
    os.makedirs(out, exist_ok=True)
    for i in seqs:
        s = seq_name(i)
        frames = list_frames(P["img"], s)
        if not frames:
            print(f"[{s}] no frames, skipping")
            continue
        by_frame = defaultdict(list)
        if draw:
            for o in read_labels(os.path.join(P["lab"], s + ".txt")):
                by_frame[o["frame"]].append(o)

        first = cv2.imread(frames[0])
        h, w = first.shape[:2]
        suffix = "_gt" if draw else ""
        out_path = os.path.join(out, f"kitti_seq{s}{suffix}.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))

        for idx, fp in enumerate(frames):
            img = cv2.imread(fp)
            if draw:
                for o in by_frame.get(idx, []):
                    l, t, r, b = (int(v) for v in o["bbox"])
                    cv2.rectangle(img, (l, t), (r, b), (0, 200, 0), 2)
                    cv2.putText(img, f"{o['cls']} {o['depth']:.1f}m", (l, max(t - 5, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            writer.write(img)
        writer.release()
        print(f"[{s}] {len(frames)} frames -> {out_path}")

    print("\nIf a browser/Streamlit cannot play these mp4 files, re-encode to H.264:")
    print('  ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4')


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="KITTI tracking helper")
    ap.add_argument("command", choices=["check", "video"])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seq", type=int, nargs="*", default=[0])
    ap.add_argument("--all", action="store_true", help="convert every training sequence")
    ap.add_argument("--draw", action="store_true", help="overlay GT boxes and distance")
    a = ap.parse_args()

    if a.command == "check":
        cmd_check(a.root)
    else:
        seqs = a.seq
        if a.all:
            P = get_paths(a.root)
            seqs = sorted(int(d) for d in os.listdir(P["img"]) if d.isdigit())
        cmd_video(a.root, a.out, seqs, a.draw)


if __name__ == "__main__":
    main()