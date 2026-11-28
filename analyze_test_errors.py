
import os
import csv
from types import SimpleNamespace
from collections import defaultdict

import eval_alerts as ea

ROOT = r"C:\datasets\kitti_tracking"
CACHE = os.path.join("results", "cache")
SEQUENCES = ["0001", "0003", "0005", "0007", "0009",
             "0011", "0013", "0015", "0017", "0019"]
SYSTEMS = {
    "proposed": ("pipeline", {}),
    "proposed_calibrated": ("pipeline", {"car_height_calibration": True})
}
DEFINITIONS = ["A8", "A6", "A10", "B"]

args = SimpleNamespace(
    root=ROOT,
    max_frames=0,
    detector="yolo",
    weights="yolov8s.pt",
    imgsz=640,
    conf=0.25,
    noise=0.03,
    cache_dir=CACHE
)

tag = f"{args.detector}_{os.path.basename(args.weights)}_{args.imgsz}_{args.conf}"

for seq in SEQUENCES:
    path = os.path.join(CACHE, f"dets_{seq}_{tag}.json")
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Missing or empty cache: {path}")

paths = ea.get_paths(ROOT)
seqdata = [ea.load_sequence(paths, seq, args) for seq in SEQUENCES]
detections = {s["seq"]: ea.get_detections(s, args) for s in seqdata}

event_rows = []
alert_rows = []
summary_rows = []

for system_name, (kind, overrides) in SYSTEMS.items():
    for S in seqdata:
        seq = S["seq"]
        run = ea.run_system(kind, overrides, S, detections[seq])
        mentions = sorted(run["mentions"], key=lambda x: x[0])

        for definition in DEFINITIONS:
            events = ea.hazard_events(S, definition)
            by_gid = defaultdict(list)

            for t, gid, level in mentions:
                if gid is not None:
                    by_gid[gid].append((t, level))

            event_counts = {"timely": 0, "late": 0, "missed": 0}

            for index, event in enumerate(events, 1):
                candidates = [
                    (t, level)
                    for t, level in by_gid.get(event["gid"], [])
                    if event["t0"] - ea.PRE_WINDOW <= t <= event["t1"]
                ]

                first = min(candidates, key=lambda x: x[0]) if candidates else None

                if first is None:
                    status = "missed"
                    first_time = ""
                    lead = ""
                    first_level = ""
                else:
                    first_time, first_level = first
                    lead = round(event["tc"] - first_time, 3)
                    status = "timely" if first_time <= event["tc"] + 1e-9 else "late"

                event_counts[status] += 1

                event_rows.append({
                    "system": system_name,
                    "sequence": seq,
                    "definition": definition,
                    "event_number": index,
                    "ground_truth_track_id": event["gid"],
                    "class": event["cls"],
                    "event_start_s": round(event["t0"], 2),
                    "event_end_s": round(event["t1"], 2),
                    "critical_time_s": round(event["tc"], 2),
                    "reaches_3m": event["reaches3"],
                    "first_alert_s": round(first_time, 2) if first else "",
                    "first_alert_level": first_level,
                    "lead_time_s": lead,
                    "status": status
                })

            by_gid_events = defaultdict(list)
            for event in events:
                by_gid_events[event["gid"]].append(event)

            last_time = {}
            alert_counts = {"in_window": 0, "false": 0, "unmatched": 0, "redundant": 0}

            for t, gid, level in mentions:
                if gid is None:
                    category = "unmatched"
                    alert_counts["unmatched"] += 1
                    event_ids = ""
                else:
                    matching_events = [
                        i for i, event in enumerate(events, 1)
                        if event["gid"] == gid
                        and event["t0"] - ea.PRE_WINDOW <= t <= event["t1"]
                    ]

                    if matching_events:
                        category = "in_window"
                        alert_counts["in_window"] += 1
                        event_ids = ";".join(map(str, matching_events))
                    else:
                        category = "false"
                        alert_counts["false"] += 1
                        event_ids = ""

                    if gid in last_time and t - last_time[gid] <= ea.PRE_WINDOW:
                        alert_counts["redundant"] += 1

                    last_time[gid] = t

                alert_rows.append({
                    "system": system_name,
                    "sequence": seq,
                    "definition": definition,
                    "alert_time_s": round(t, 2),
                    "ground_truth_track_id": gid if gid is not None else "",
                    "severity": level,
                    "category": category,
                    "matching_event_numbers": event_ids
                })

            summary_rows.append({
                "system": system_name,
                "sequence": seq,
                "definition": definition,
                "ground_truth_events": len(events),
                "timely": event_counts["timely"],
                "late": event_counts["late"],
                "missed": event_counts["missed"],
                "alerts": len(mentions),
                "in_window_alerts": alert_counts["in_window"],
                "false_alerts": alert_counts["false"],
                "unmatched_alerts": alert_counts["unmatched"],
                "redundant_alerts": alert_counts["redundant"]
            })

def save_csv(filename, rows):
    if not rows:
        print(f"No records for {filename}")
        return
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {filename}: {len(rows)} rows")

save_csv("test_event_analysis.csv", event_rows)
save_csv("test_alert_analysis.csv", alert_rows)
save_csv("test_sequence_summary.csv", summary_rows)

print("\nEvent analysis complete.")
