# Ablation Study Reproduction Guide

**Project:** AI-Based Context-Aware Assistive Navigation System for Blind and Visually Impaired People  
**Working Directory:** `C:\urop_project`  
**Target Platform:** Windows 10/11 (PowerShell)  
**Authoritative Script:** `run_ablation_study.py`  

---

## 1. System Requirements & Environment

### 1.1 Python Environment
- **Python Version:** 3.12.3 (64-bit)
- **Interpreter Location:** `C:\Users\ridhi\AppData\Local\Programs\Python\Python312\python.exe`
- **Core Dependencies:**
  - `numpy` (>= 2.1.0)
  - `matplotlib` (>= 3.10.0)
  - `opencv-python` (>= 4.10.0)
  - `pytest` (>= 8.2.0, for unit tests)

### 1.2 Dataset & Calibration Requirements
The ablation study uses the KITTI Tracking dataset. All sequences must be present at:
- **Root Directory:** `C:\datasets\kitti_tracking`
  - Labels: `C:\datasets\kitti_tracking\data_tracking_label_2\training\label_02\`
  - Camera Calibration: `C:\datasets\kitti_tracking\data_tracking_calib\training\calib\`
  - Images: `C:\datasets\kitti_tracking\data_tracking_image_2\training\image_02\`
- **Held-Out Test Sequences:** All 10 odd-numbered sequences (`0001`, `0003`, `0005`, `0007`, `0009`, `0011`, `0013`, `0015`, `0017`, `0019`).

### 1.3 Detection Cache Location
To avoid redundant and expensive detector re-inference, precomputed YOLOv8s detections (image size 640, confidence 0.25) are cached in:
- `C:\urop_project\results\cache\`
- Required files:
  - `dets_0001_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0003_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0005_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0007_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0009_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0011_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0013_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0015_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0017_yolo_yolov8s.pt_640_0.25.json`
  - `dets_0019_yolo_yolov8s.pt_640_0.25.json`

---

## 2. Execution Command

Open a PowerShell terminal and navigate to the project root:

```powershell
cd C:\urop_project
python run_ablation_study.py
```

*Note:* `run_ablations.py` is configured as a forwarder wrapper pointing to `run_ablation_study.py`. Running `python run_ablations.py` will also execute the authoritative runner.

---

## 3. Execution Pipeline & Internal Verification

When executed, `run_ablation_study.py` automatically performs the following sequence:

1. **Detection Cache Integrity Check:** Validates that all 10 JSON cache files exist in `results\cache\`. If any file is missing, execution terminates immediately to prevent unintended detector re-inference.
2. **Benchmark Matching Verification:** Executes the reference `proposed` configuration across all 10 test sequences and compares the resulting metrics against `results_alerts_test_final.csv`. If any metric deviates by $> 10^{-4}$, execution halts.
3. **Sequence-Independent Evaluation:**
   - Runs each sequence through a freshly initialized `Pipeline` instance.
   - Evaluates each sequence against its local ground-truth hazard events.
   - Computes sequence-level metrics (`ablation_per_sequence.csv`).
4. **Aggregation & Bootstrapping:**
   - Aggregates sequence stats into global benchmark metrics (`ablation_combined.csv`).
   - Computes 95% confidence intervals via 1,000 bootstrap resamples over sequences (`ablation_confidence_intervals.csv`).
   - Exports event-level results (`ablation_per_event.csv`).
5. **Visualization Generation:** Produces three publication-ready bar charts (`ablation_recall.png`, `ablation_false_alerts.png`, `ablation_alert_load.png`).
6. **Report Generation:** Generates `ABLATION_STUDY_REPORT.md` inside `results_ablation_final\`.

---

## 4. Expected Outputs

All outputs are saved to `C:\urop_project\results_ablation_final\`:

| Output File | Expected Rows | Description |
|---|---|---|
| `ablation_combined.csv` | 17 (1 header + 16 rows) | Combined summary across 4 configs × 4 definitions. |
| `ablation_per_sequence.csv` | 161 (1 header + 160 rows) | Granular sequence-by-sequence metrics (4 configs × 4 defs × 10 seqs). |
| `ablation_per_event.csv` | 269 (1 header + 268 rows) | Individual ground-truth event outcomes with sequence ID, timestamps, and lead times. |
| `ablation_confidence_intervals.csv` | 193 (1 header + 192 rows) | 95% bootstrap confidence intervals for all metrics. |
| `execution_log.txt` | ~60 lines | Execution log with cache check and validation records. |
| `config_proposed.json` | - | Configuration parameters for full proposed system. |
| `config_abl_no_ttc.json` | - | Configuration parameters for without-TTC ablation. |
| `config_abl_dist_only.json` | - | Configuration parameters for distance-only ablation. |
| `config_abl_no_smooth.json` | - | Configuration parameters for without-smoothing ablation. |
| `ablation_recall.png` | ~163 KB | Publication chart: Hazard event recall across definitions. |
| `ablation_false_alerts.png` | ~150 KB | Publication chart: False alerts per minute across definitions. |
| `ablation_alert_load.png` | ~159 KB | Publication chart: Total alerts and speech rate per minute. |
| `ABLATION_STUDY_REPORT.md` | ~13 KB | Formal experimental report. |

---

## 5. Output Verification Check

To verify that the outputs match the frozen reference benchmark, run:

```powershell
python -c "
import csv
with open(r'results_ablation_final\ablation_combined.csv') as f:
    rows = list(csv.DictReader(f))
for r in rows:
    if r['experiment'] == 'proposed' and r['definition'] == 'A8':
        assert abs(float(r['recall']) - 0.8500) < 1e-4, 'Recall mismatch'
        assert abs(float(r['alerts_per_min']) - 10.6605) < 1e-3, 'Alert rate mismatch'
        print('Verification passed: Proposed A8 matches reference benchmark (Recall=85.0%, Alerts/min=10.66).')
"
```

---

## 6. Protected Source Files (Do Not Overwrite)

The following files must **never** be modified or overwritten during reproduction:
- `assist_core.py` (Source of truth for system logic and thresholds)
- `eval_alerts.py` (Source of truth for evaluation definitions and metrics)
- `results_alerts_test_final.csv` (Frozen reference evaluation benchmark)
- `results\cache\dets_*.json` (Precomputed detection cache files)

---

## 7. Known Experimental Limitations

1. **Kalman Smoothing and Velocity Coupling:** In `assist_core.py`, velocity $\dot{Z}$ and TTC are computed directly from the Kalman filter state vector. Setting `smooth = False` inherently sets $\dot{Z} = 0$ and disables TTC. The `abl_no_smooth` experiment represents a combined ablation of both temporal filtering and velocity estimation.
2. **Fixed Top-2 Alert Window:** In `abl_dist_only`, the removal of lateral weighting causes distant off-axis objects to compete for the top-2 candidate slots, artificially suppressing alerts for in-path hazards due to candidate pool exhaustion.
3. **Sensor Platform:** The KITTI dataset is captured from an automobile roof rack, providing smoother forward motion than body-mounted cameras.
