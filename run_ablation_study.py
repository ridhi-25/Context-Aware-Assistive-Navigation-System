"""
run_ablation_study.py
=====================
Complete, validated ablation study runner for the UROP research project:
AI-Based Context-Aware Assistive Navigation System for Blind and Visually Impaired People.

Methodology follows eval_alerts.py strictly:
  1. Each sequence evaluated independently.
  2. Sequence-level stats collected via score(run, events_for_sequence).
  3. Aggregation across sequences via metrics(stats).
  4. 95% Confidence Intervals via bootstrap(stats).

Configurations:
  1. proposed      - Full proposed system (Reference)
  2. abl_no_ttc    - Without TTC (risk_mode='no_ttc')
  3. abl_dist_only - Distance-only (risk_mode='distance_only')
  4. abl_no_smooth - Without temporal smoothing (smooth=False)

Outputs stored in C:\\urop_project\\results_ablation_final\\
"""

import os
import sys
import json
import csv
import math
import time
import random
import datetime
from types import SimpleNamespace
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\urop_project")

import eval_alerts
from assist_core import Config, Pipeline, Det
from eval_alerts import (
    DT, GT_CLASSES, PRE_WINDOW, CORRIDOR, DEFS,
    hazard_events, link, score, metrics, bootstrap,
    load_sequence, get_detections
)
from kitti_prepare import get_paths

ROOT = r"C:\datasets\kitti_tracking"
CACHE_DIR = r"C:\urop_project\results\cache"
OUT_DIR = r"C:\urop_project\results_ablation_final"
FROZEN_CSV = r"C:\urop_project\results_alerts_test_final.csv"

TEST_SEQS = ['0001', '0003', '0005', '0007', '0009', '0011', '0013', '0015', '0017', '0019']

EXPERIMENTS = [
    {
        "name": "proposed",
        "overrides": {},
        "label": "Full Proposed System",
        "desc": "Reference configuration with all components enabled (Kalman smoothing, velocity/TTC estimation, lateral path weighting, risk-ranked top-2 candidate selection, and cooldown gates)."
    },
    {
        "name": "abl_no_ttc",
        "overrides": {"risk_mode": "no_ttc"},
        "label": "Without TTC",
        "desc": "Component ablation: TTC term removed from risk calculation and TTC critical trigger disabled. Distance-based proximity, lateral path weighting, and Kalman distance smoothing are preserved."
    },
    {
        "name": "abl_dist_only",
        "overrides": {"risk_mode": "distance_only"},
        "label": "Distance-Only",
        "desc": "Combined ablation: TTC term removed AND lateral path weighting disabled (path=1.0 everywhere). Relies strictly on 1D distance proximity across the full camera field-of-view."
    },
    {
        "name": "abl_no_smooth",
        "overrides": {"smooth": False},
        "label": "Without Smoothing",
        "desc": "Combined ablation: Temporal Kalman distance filter disabled. Uses unsmoothed raw single-frame distance cues (height/width). Velocity is zero and TTC estimation is inherently unavailable."
    }
]

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_messages = []
    
    def log(msg):
        print(msg, flush=True)
        log_messages.append(msg)
        
    log(f"================================================================================")
    log(f"ABLATION STUDY EXECUTION & VALIDATION")
    log(f"Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Output Directory: {OUT_DIR}")
    log(f"================================================================================\n")
    
    # -------------------------------------------------------------------------
    # 1. Verify Cache Files
    # -------------------------------------------------------------------------
    log("Step 1: Checking detection caches for all 10 held-out test sequences...")
    args = SimpleNamespace(
        max_frames=0,
        detector='yolo',
        weights='yolov8s.pt',
        imgsz=640,
        conf=0.25,
        noise=0.03,  # Fix potential missing noise bug
        cache_dir=CACHE_DIR
    )
    
    missing_caches = []
    for seq in TEST_SEQS:
        expected_name = f"dets_{seq}_yolo_yolov8s.pt_640_0.25.json"
        p = os.path.join(CACHE_DIR, expected_name)
        if not os.path.isfile(p):
            missing_caches.append(expected_name)
        else:
            log(f"  [OK] Sequence {seq}: cache found ({os.path.getsize(p):,} bytes)")
            
    if missing_caches:
        log(f"\n[ERROR] Missing detection cache files: {missing_caches}")
        log("Execution halted to prevent unintended YOLO re-inference.")
        sys.exit(1)
    log("All 10 test sequence caches verified present.\n")
    
    # -------------------------------------------------------------------------
    # 2. Load Sequence Data and Compute Ground Truth Events
    # -------------------------------------------------------------------------
    log("Step 2: Loading KITTI tracking test sequences & calibration...")
    P = get_paths(ROOT)
    seqdata = [load_sequence(P, s, args) for s in TEST_SEQS]
    total_frames = sum(S["nframes"] for S in seqdata)
    total_minutes = total_frames * DT / 60.0
    log(f"Loaded {len(seqdata)} sequences: {total_frames} frames ({total_minutes:.2f} minutes total).\n")
    
    log("Loading precomputed cached detections...")
    dets = {S["seq"]: get_detections(S, args) for S in seqdata}
    log("Detections loaded successfully.\n")
    
    log("Extracting GT hazard events per sequence...")
    # events: dict mapping (seq, def_name) -> list of event dicts
    seq_events = {}
    total_events_by_def = defaultdict(int)
    for S in seqdata:
        s_id = S["seq"]
        for d in DEFS:
            evs = hazard_events(S, d)
            seq_events[(s_id, d)] = evs
            total_events_by_def[d] += len(evs)
            
    for d in DEFS:
        log(f"  Definition {d:<4}: {total_events_by_def[d]} total GT hazard events across 10 sequences")
    log("")
    
    # -------------------------------------------------------------------------
    # 3. Validation: Verify Reference Pipeline against Frozen Results
    # -------------------------------------------------------------------------
    log("Step 3: Validating reference pipeline against frozen results_alerts_test_final.csv...")
    frozen_metrics = {}
    if os.path.exists(FROZEN_CSV):
        with open(FROZEN_CSV, 'r') as fh:
            for row in csv.DictReader(fh):
                if row["system"] == "proposed":
                    frozen_metrics[(row["definition"], row["metric"])] = float(row["value"])
    else:
        log(f"[WARNING] Frozen results file {FROZEN_CSV} not found!")
        
    # Run reference proposed system independently per sequence
    ref_runs = [eval_alerts.run_system("pipeline", {}, S, dets[S["seq"]]) for S in seqdata]
    validation_passed = True
    for d in DEFS:
        ref_stats = [score(r, seq_events[(S["seq"], d)]) for r, S in zip(ref_runs, seqdata)]
        m = metrics(ref_stats)
        for k in ["events", "recall", "timely_recall", "median_lead_s", "alerts_per_min", "false_per_min", "words_per_min"]:
            val = m.get(k, float("nan"))
            f_val = frozen_metrics.get((d, k), float("nan"))
            match = (math.isnan(val) and math.isnan(f_val)) or (abs(val - f_val) < 1e-4)
            if not match:
                log(f"  [MISMATCH] Def {d} Metric {k}: computed={val}, frozen={f_val}")
                validation_passed = False
    
    if validation_passed:
        log("  [VALIDATION PASSED] Sequence-local evaluation matches frozen results_alerts_test_final.csv exactly!\n")
    else:
        log("  [VALIDATION FAILED] Discrepancy found with frozen results. Investigation required.")
        sys.exit(1)
        
    # Save individual experiment config files
    for exp in EXPERIMENTS:
        cfg_file = os.path.join(OUT_DIR, f"config_{exp['name']}.json")
        with open(cfg_file, "w") as fh:
            json.dump({
                "experiment": exp["name"],
                "label": exp["label"],
                "description": exp["desc"],
                "overrides": exp["overrides"],
                "base_configuration": "assist_core.Config defaults (fx,fy,cx,cy per seq calib; width=1242, height=375, dt=0.1)"
            }, fh, indent=2)
            
    # -------------------------------------------------------------------------
    # 4. Execute Full Ablation Experiments
    # -------------------------------------------------------------------------
    log("Step 4: Executing all 4 ablation experiments...")
    
    combined_rows = []
    per_seq_rows = []
    per_event_rows = []
    ci_rows = []
    
    exp_summary_data = {} # (exp_name, def_name) -> metrics_dict
    
    for exp in EXPERIMENTS:
        exp_name = exp["name"]
        ov = exp["overrides"]
        log(f"\n--- Running Experiment: {exp['label']} ({exp_name}) ---")
        t_start = time.time()
        
        # 1. Run pipeline on each sequence independently
        runs = [eval_alerts.run_system("pipeline", ov, S, dets[S["seq"]]) for S in seqdata]
        
        # 2. Evaluate for each definition
        for d in DEFS:
            stats = []
            for r, S in zip(runs, seqdata):
                s_id = S["seq"]
                evs = seq_events[(s_id, d)]
                st = score(r, evs)
                stats.append(st)
                
                # Per-sequence record
                s_ev = st["events"]
                s_min = st["minutes"]
                s_leads = st["leads"]
                per_seq_rows.append({
                    "experiment": exp_name,
                    "definition": d,
                    "sequence": s_id,
                    "frames": S["nframes"],
                    "minutes": round(s_min, 4),
                    "events": s_ev,
                    "warned": st["warned"],
                    "recall": round(st["warned"] / s_ev, 4) if s_ev else float("nan"),
                    "timely": st["timely"],
                    "timely_recall": round(st["timely"] / s_ev, 4) if s_ev else float("nan"),
                    "close_events": st["close_events"],
                    "close_timely": st["close_timely"],
                    "close_timely_recall": round(st["close_timely"] / st["close_events"], 4) if st["close_events"] else float("nan"),
                    "median_lead_s": round(sorted(s_leads)[len(s_leads)//2], 3) if s_leads else float("nan"),
                    "total_alerts": st["mentions"],
                    "alerts_per_min": round(st["mentions"] / s_min, 4) if s_min else float("nan"),
                    "false": st["false"],
                    "false_per_min": round(st["false"] / s_min, 4) if s_min else float("nan"),
                    "unmatched": st["unmatched"],
                    "unmatched_per_min": round(st["unmatched"] / s_min, 4) if s_min else float("nan"),
                    "redundant_frac": round(st["redundant"] / st["matched"], 4) if st["matched"] else float("nan"),
                    "utterances": st["utter"],
                    "words": st["words"],
                    "words_per_min": round(st["words"] / s_min, 4) if s_min else float("nan")
                })
                
                # Per-event records for this sequence
                by_gid = defaultdict(list)
                for t_m, gid, _ in r["mentions"]:
                    if gid is not None:
                        by_gid[gid].append(t_m)
                        
                for e in evs:
                    cand = [t_m for t_m in by_gid.get(e["gid"], []) if e["t0"] - PRE_WINDOW <= t_m <= e["t1"]]
                    first = min(cand) if cand else None
                    timely = first is not None and first <= e["tc"] + 1e-9
                    per_event_rows.append({
                        "experiment": exp_name,
                        "definition": d,
                        "sequence": s_id,
                        "gt_track_id": e["gid"],
                        "class": e["cls"],
                        "event_t0": round(e["t0"], 2),
                        "event_t1": round(e["t1"], 2),
                        "event_tc": round(e["tc"], 2),
                        "reaches3": e["reaches3"],
                        "warned": first is not None,
                        "first_alert_t": round(first, 2) if first is not None else "",
                        "timely": timely,
                        "lead_s": round(e["tc"] - first, 2) if first is not None else ""
                    })

            # 3. Aggregate metrics across sequences
            m = metrics(stats)
            ci = bootstrap(stats, n=1000, seed=0)
            exp_summary_data[(exp_name, d)] = m
            
            # Combined aggregate row
            S_func = lambda k: sum(s[k] for s in stats)
            combined_rows.append({
                "experiment": exp_name,
                "definition": d,
                "events": m["events"],
                "warned": S_func("warned"),
                "recall": round(m["recall"], 4),
                "timely": S_func("timely"),
                "timely_recall": round(m["timely_recall"], 4),
                "close_events": m["close_events"],
                "close_timely": S_func("close_timely"),
                "close_timely_recall": round(m["close_timely_recall"], 4) if not math.isnan(m["close_timely_recall"]) else float("nan"),
                "median_lead_s": round(m["median_lead_s"], 3) if not math.isnan(m["median_lead_s"]) else float("nan"),
                "total_alerts": S_func("mentions"),
                "alerts_per_min": round(m["alerts_per_min"], 4),
                "false": S_func("false"),
                "false_per_min": round(m["false_per_min"], 4),
                "unmatched": S_func("unmatched"),
                "unmatched_per_min": round(m["unmatched_per_min"], 4),
                "redundant_frac": round(m["redundant_frac"], 4) if not math.isnan(m["redundant_frac"]) else float("nan"),
                "utterances": S_func("utter"),
                "utterances_per_min": round(m["utterances_per_min"], 4),
                "words": S_func("words"),
                "words_per_min": round(m["words_per_min"], 4)
            })
            
            # Confidence intervals
            for k, (lo, hi) in ci.items():
                ci_rows.append({
                    "experiment": exp_name,
                    "definition": d,
                    "metric": k,
                    "value": round(m[k], 4) if not math.isnan(m[k]) else float("nan"),
                    "ci_lo": round(lo, 4) if not math.isnan(lo) else float("nan"),
                    "ci_hi": round(hi, 4) if not math.isnan(hi) else float("nan")
                })
                
            log(f"  Def {d:<3}: Recall={m['recall']:.3f} | Timely={m['timely_recall']:.3f} | "
                f"Lead={m['median_lead_s']:.2f}s | Alerts/min={m['alerts_per_min']:.2f} | False/min={m['false_per_min']:.2f}")

        t_elapsed = time.time() - t_start
        log(f"Completed {exp_name} in {t_elapsed:.2f}s")
        
    # -------------------------------------------------------------------------
    # 5. Save CSV Outputs
    # -------------------------------------------------------------------------
    log("\nStep 5: Writing CSV outputs...")
    
    # 1. ablation_combined.csv
    f_comb = os.path.join(OUT_DIR, "ablation_combined.csv")
    with open(f_comb, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(combined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(combined_rows)
    log(f"  Wrote {f_comb} ({len(combined_rows)} rows)")

    # 2. ablation_per_sequence.csv
    f_pseq = os.path.join(OUT_DIR, "ablation_per_sequence.csv")
    with open(f_pseq, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_seq_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_seq_rows)
    log(f"  Wrote {f_pseq} ({len(per_seq_rows)} rows)")

    # 3. ablation_per_event.csv
    f_pevt = os.path.join(OUT_DIR, "ablation_per_event.csv")
    with open(f_pevt, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_event_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_event_rows)
    log(f"  Wrote {f_pevt} ({len(per_event_rows)} rows)")

    # 4. ablation_confidence_intervals.csv
    f_ci = os.path.join(OUT_DIR, "ablation_confidence_intervals.csv")
    with open(f_ci, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ci_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ci_rows)
    log(f"  Wrote {f_ci} ({len(ci_rows)} rows)")
    
    # -------------------------------------------------------------------------
    # 6. Generate Publication-Quality Visualizations
    # -------------------------------------------------------------------------
    log("\nStep 6: Generating publication-quality charts...")
    
    defs_list = ["A8", "A6", "A10", "B"]
    exp_names = [e["name"] for e in EXPERIMENTS]
    exp_labels = [e["label"] for e in EXPERIMENTS]
    
    # Colors for the 4 experiments
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    # Chart 1: Event Recall Comparison
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    x = range(len(defs_list))
    width = 0.2
    
    for idx, (ename, elabel, color) in enumerate(zip(exp_names, exp_labels, colors)):
        recalls = [exp_summary_data[(ename, d)]["recall"] * 100 for d in defs_list]
        offsets = [xi + (idx - 1.5) * width for xi in x]
        bars = ax.bar(offsets, recalls, width, label=elabel, color=color, edgecolor='black', linewidth=0.8, alpha=0.9)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=7.5, fontweight='bold')
            
    ax.set_ylabel("Hazard Event Recall (%)", fontsize=11, fontweight='bold')
    ax.set_title("Hazard Event Recall Across Alert Definitions (Test Split)", fontsize=13, fontweight='bold', pad=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Definition {d}\n(H={DEFS[d][1]}m)" if DEFS[d][1] else f"Definition {d}\n(TTC/Proximity)" for d in defs_list], fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(framealpha=0.95, loc='upper right', fontsize=9.5)
    plt.tight_layout()
    f_chart1 = os.path.join(OUT_DIR, "ablation_recall.png")
    plt.savefig(f_chart1)
    plt.close()
    log(f"  Saved {f_chart1}")
    
    # Chart 2: False Alerts per Minute Comparison
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    for idx, (ename, elabel, color) in enumerate(zip(exp_names, exp_labels, colors)):
        false_rates = [exp_summary_data[(ename, d)]["false_per_min"] for d in defs_list]
        offsets = [xi + (idx - 1.5) * width for xi in x]
        bars = ax.bar(offsets, false_rates, width, label=elabel, color=color, edgecolor='black', linewidth=0.8, alpha=0.9)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.1f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=7.5, fontweight='bold')
            
    ax.set_ylabel("False Alerts per Minute", fontsize=11, fontweight='bold')
    ax.set_title("False Alert Rate Across Alert Definitions (Test Split)", fontsize=13, fontweight='bold', pad=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Definition {d}\n(H={DEFS[d][1]}m)" if DEFS[d][1] else f"Definition {d}\n(TTC/Proximity)" for d in defs_list], fontsize=10)
    ax.set_ylim(0, max([exp_summary_data[(e, d)]["false_per_min"] for e in exp_names for d in defs_list]) * 1.25)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(framealpha=0.95, loc='upper right', fontsize=9.5)
    plt.tight_layout()
    f_chart2 = os.path.join(OUT_DIR, "ablation_false_alerts.png")
    plt.savefig(f_chart2)
    plt.close()
    log(f"  Saved {f_chart2}")
    
    # Chart 3: Total Alerts / Speech Load per Minute
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    # Notice total alerts per min is identical across definitions for a given system
    alert_rates = [exp_summary_data[(ename, "A8")]["alerts_per_min"] for ename in exp_names]
    word_rates = [exp_summary_data[(ename, "A8")]["words_per_min"] for ename in exp_names]
    
    x_idx = range(len(exp_names))
    width_load = 0.35
    b1 = ax.bar([xi - width_load/2 for xi in x_idx], alert_rates, width_load, label="Alerts / min", color='#1f77b4', edgecolor='black')
    ax.set_ylabel("Alerts per Minute", fontsize=11, fontweight='bold', color='#1f77b4')
    ax.tick_params(axis='y', labelcolor='#1f77b4')
    ax.set_ylim(0, max(alert_rates) * 1.25)
    for bar in b1:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')
        
    ax2 = ax.twinx()
    b2 = ax2.bar([xi + width_load/2 for xi in x_idx], word_rates, width_load, label="Words / min", color='#2ca02c', edgecolor='black', alpha=0.85)
    ax2.set_ylabel("Words per Minute", fontsize=11, fontweight='bold', color='#2ca02c')
    ax2.tick_params(axis='y', labelcolor='#2ca02c')
    ax2.set_ylim(0, max(word_rates) * 1.25)
    for bar in b2:
        height = bar.get_height()
        ax2.annotate(f"{height:.1f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(list(x_idx))
    ax.set_xticklabels(exp_labels, fontsize=9.5, fontweight='bold', rotation=10)
    ax.set_title("Speech & Auditory Load Comparison Across Configurations", fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    f_chart3 = os.path.join(OUT_DIR, "ablation_alert_load.png")
    plt.savefig(f_chart3)
    plt.close()
    log(f"  Saved {f_chart3}")
    
    # -------------------------------------------------------------------------
    # 7. Write Execution Log
    # -------------------------------------------------------------------------
    f_log = os.path.join(OUT_DIR, "execution_log.txt")
    with open(f_log, "w") as fh:
        fh.write("\n".join(log_messages))
    log(f"\nExecution log written to {f_log}")
    
    # -------------------------------------------------------------------------
    # 8. Print Console Comparison Table
    # -------------------------------------------------------------------------
    log("\n" + "="*105)
    log("FINAL ABLATION STUDY COMPARISON TABLE (Held-Out KITTI Test Split)")
    log("="*105)
    
    for d in DEFS:
        log(f"\n--- Definition {d} ({'H=' + str(DEFS[d][1]) + 'm' if DEFS[d][1] else 'TTC/Proximity'}) ---")
        hdr = f"  {'Configuration':<22} | {'Recall':>7} | {'T-Recall':>8} | {'Lead (s)':>8} | {'Alrt/min':>8} | {'False/min':>9} | {'Words/min':>9}"
        log(hdr)
        log("  " + "-"*100)
        for exp in EXPERIMENTS:
            ename = exp["name"]
            m = exp_summary_data[(ename, d)]
            rec = f"{m['recall']*100:.1f}%"
            trec = f"{m['timely_recall']*100:.1f}%"
            lead = f"{m['median_lead_s']:.2f}" if not math.isnan(m['median_lead_s']) else "n/a"
            alrt = f"{m['alerts_per_min']:.2f}"
            false = f"{m['false_per_min']:.2f}"
            wrd = f"{m['words_per_min']:.1f}"
            log(f"  {exp['label']:<22} | {rec:>7} | {trec:>8} | {lead:>8} | {alrt:>8} | {false:>9} | {wrd:>9}")
            
    log("\nExecution and analysis completed successfully.")

if __name__ == "__main__":
    main()
