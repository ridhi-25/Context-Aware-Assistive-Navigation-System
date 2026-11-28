# AI-Based Context-Aware Assistive Navigation System for Blind and Visually Impaired (BVI) People

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.64.0-FF4B4B.svg)](https://streamlit.io/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Perception-YOLOv8s-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Benchmark KITTI](https://img.shields.io/badge/Benchmark-KITTI%20Tracking-green.svg)](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

An end-to-end context-aware assistive navigation system designed for blind and visually impaired (BVI) individuals. The system transforms monocular video streams into real-time, trajectory-aware hazard warnings, prioritizing impending collisions and close-proximity obstacles while actively preventing cognitive and acoustic overload.

---

## Table of Contents
- [1. Overview & Key Contributions](#1-overview--key-contributions)
- [2. System Architecture](#2-system-architecture)
- [3. Mathematical Formulation](#3-mathematical-formulation)
  - [3.1 Monocular 3D Spatial Geometry](#31-monocular-3d-spatial-geometry)
  - [3.2 Constant-Velocity Kalman Filtering & TTC](#32-constant-velocity-kalman-filtering--ttc)
  - [3.3 Lateral Path-Decay & Risk Modeling](#33-lateral-path-decay--risk-modeling)
  - [3.4 Alert Scheduling & Speech Ergonomics](#34-alert-scheduling--speech-ergonomics)
- [4. Repository Structure](#4-repository-structure)
- [5. Installation & Setup](#5-installation--setup)
- [6. Reproducing Research Experiments](#6-reproducing-research-experiments)
  - [6.1 Running the Interactive Streamlit Application](#61-running-the-interactive-streamlit-application)
  - [6.2 Full Benchmark Evaluation (Held-Out Test Split)](#62-full-benchmark-evaluation-held-out-test-split)
  - [6.3 Authoritative Ablation Study](#63-authoritative-ablation-study)
  - [6.4 Missed-Event Diagnostics](#64-missed-event-diagnostics)
  - [6.5 Running Test Suites](#65-running-test-suites)
  - [6.6 Generating Publication Figures](#66-generating-publication-figures)
- [7. Benchmark Results & Findings](#7-benchmark-results--findings)
  - [7.1 Held-Out Test Evaluation Results](#71-held-out-test-evaluation-results)
  - [7.2 Ablation Study Analysis](#72-ablation-study-analysis)
- [8. Datasets & Detection Caching](#8-datasets--detection-caching)
- [9. Citation & Contact](#9-citation--contact)

---

## 1. Overview & Key Contributions

Navigating dynamic urban environments poses acute safety challenges for BVI individuals. Existing visual assistance tools frequently suffer from **acoustic flooding**—broadcasting every detected object indiscriminately, which masks natural auditory cues and overwhelms user cognition.

This system addresses this dilemma through:
1. **Dynamic Monocular Perception:** Couples 2D object detection (YOLOv8s) with camera calibration and class-specific priors to infer 3D metric distance and lateral displacement without depth sensors.
2. **Trajectory-Aware Closing Dynamics:** Employs a constant-velocity Kalman filter on distance ($[Z, \dot{Z}]^T$) to compute continuous relative closing velocity and Time-to-Contact (TTC).
3. **Ergonomic Context-Aware Risk Formulation:** Integrates distance proximity, closing velocity urgency, class severity weights, and exponential lateral path decay ($w = 0.9\,\text{m}$) into a normalized risk metric.
4. **Cognitive Load Optimization:** Implements risk-ranked top-2 candidate selection, multi-tier escalation/cooldown gates (4.0 s re-announcement interval), and an asynchronous priority audio queue to guarantee concise, life-critical alerts without auditory clutter.

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Monocular Video Frame / Camera"] --> B["Perception Engine (YOLOv8s @ 640px)"]
    B --> C["SORT Multi-Object Tracker (IoU Association)"]
    C --> D["3D Metric Geometry & Pinhole Priors"]
    D --> E["Distance Kalman Filter (Z, dZ/dt)"]
    E --> F["Relative Velocity & TTC Computation"]
    F --> G["Context-Aware Risk & Severity Engine"]
    G --> H["Risk Ranking & Top-2 Candidate Gate"]
    H --> I["Multi-Tier Alert Filtering (Cooldown & Gap)"]
    I --> J["Dual-Mode Priority Audio Queue"]
    J --> K1["Offline TTS (pyttsx3)"]
    J --> K2["Browser Voice (SpeechSynthesis)"]
    J --> L["HUD Video Annotation / Visual HUD"]
```

---

## 3. Mathematical Formulation

### 3.1 Monocular 3D Spatial Geometry
Given vertical focal length $f_y$, camera optical center $(c_x, c_y)$, and bounding box $[l, t, r, b]$ with height $h = b - t$ and width $w = r - l$:

$$Z_{\text{height}} = \frac{f_y \cdot H_{\text{prior}}(\text{class})}{h}$$

When an obstacle is vertically truncated by the frame boundary, the pipeline transitions seamlessly to a near-field width cue:

$$Z_{\text{width}} = \frac{f_x \cdot W_{\text{prior}}(\text{class})}{w}$$

Lateral coordinate $X$ in camera coordinates is computed as:

$$X = \frac{\frac{l + r}{2} - c_x}{f_x} \cdot Z$$

### 3.2 Constant-Velocity Kalman Filtering & TTC
For each tracked object, a linear Kalman filter models the continuous state vector $\mathbf{x} = [Z, \dot{Z}]^T$:

$$\mathbf{x}_{k} = \mathbf{F} \mathbf{x}_{k-1} + \mathbf{w}_k, \quad \mathbf{z}_k = \mathbf{H} \mathbf{x}_k + v_k$$

Where relative closing velocity is estimated as $v = \dot{Z}$. When closing towards the user ($v < -0.3\,\text{m/s}$) and track age $\ge 3$ frames:

$$\text{TTC} = \frac{Z}{-v} = \frac{Z}{-\dot{Z}}$$

### 3.3 Lateral Path-Decay & Risk Modeling
To prevent off-axis obstacles (e.g., parked cars on distant sidewalks) from triggering false alarms, lateral path weighting models the user's travel corridor ($w_{\text{path}} = 0.9\,\text{m}$):

$$path(|X|) = \begin{cases} 
1.0 & \text{if } |X| \le w_{\text{path}} \\
\max\left(0.15, \exp\left(-\frac{|X| - w_{\text{path}}}{1.5}\right)\right) & \text{if } |X| > w_{\text{path}}
\end{cases}$$

Proximity urgency $prox(Z)$ and dynamic collision urgency $ttc\_term(\text{TTC})$ are clamped to $[0, 1]$:

$$prox(Z) = \text{clamp}\left(\frac{d_{\text{far}} - Z}{d_{\text{far}} - d_{\text{near}}}, 0, 1\right), \quad ttc\_term(\text{TTC}) = \text{clamp}\left(\frac{\text{TTC}_{\max} - \text{TTC}}{\text{TTC}_{\max}}, 0, 1\right)$$

The compound risk score is computed as:

$$\text{Risk} = \text{Severity}(\text{class}) \cdot path(|X|) \cdot \left[0.6 \cdot prox(Z) + 0.4 \cdot ttc\_term(\text{TTC})\right]$$

Obstacles are classified into hierarchical urgency tiers:
- **Critical** ($\text{Risk} \ge 0.55$, or in-path $Z < 3.0\,\text{m}$, or in-path $\text{TTC} < 2.5\,\text{s}$ at $Z < 8.0\,\text{m}$).
- **Medium** ($\text{Risk} \ge 0.30$).
- **Low** ($\text{Risk} < 0.30$, suppressed from speech).

### 3.4 Alert Scheduling & Speech Ergonomics
- **Top-2 Candidate Gating:** The top-2 candidates ordered by $(-\text{LevelRank}, -\text{Risk})$ are considered per frame.
- **Cooldown Re-announcement:** Medium alerts require a 4.0 s cooldown and active corridor presence ($|X| \le 1.4\,\text{m}$) before repeat speech.
- **Escalation Override:** A drop in distance $> 35\%$ or transition to Critical overrides cooldown.
- **Global Gap:** A mandatory 1.0 s gap (0.0 s for immediate critical warnings) enforces acoustic breathing room.

---

## 4. Repository Structure

```
C:\urop_project\
├── assist_core.py                      # Core perception, Kalman filter, 3D geometry & risk engine
├── eval_alerts.py                      # Benchmark evaluation suite, hazard definitions & bootstrap CIs
├── assist_run.py                       # Video processing pipeline & multi-alert HUD video renderer
├── app.py                              # Streamlit web application with dual-mode audio scheduler
├── kitti_prepare.py                    # KITTI Tracking dataset & calibration parser
├── eval_detector.py                    # 2D detection evaluation & IoU greedy matching
├── eval_cues.py                        # 3D spatial distance cue & GT face distance calculator
├── eval_tracker.py                     # Multi-object tracker evaluation routines
├── run_ablation_study.py               # Authoritative sequence-independent ablation runner
├── run_ablations.py                    # Ablation execution forwarder wrapper
│
├── test_core.py                        # Pipeline end-to-end unit test
├── test_regression.py                  # Functional regression test suite
├── test_multi_alert.py                 # Multi-alert concurrency test suite
├── test_ablation_fixes.py              # Unit tests for risk modes (full, no_ttc, distance_only)
│
├── diagnose_all_missed_events.py       # Diagnostic audit tool for missed hazard events
├── diagnose_topk.py                    # Diagnostic tool for top-K candidate pool gating
├── analyze_test_errors.py              # Error analysis tool across test sequences
│
├── make_figure1.py ... make_figure5.py # Publication figure generation scripts (Figures 1-5)
├── Figure1_test_performance.png / .pdf # Paper Figure 1: Test performance across definitions
├── Figure2_distance_accuracy.png / .pdf# Paper Figure 2: Distance estimation accuracy
├── Figure3_range_wise_accuracy.png/.pdf# Paper Figure 3: Range-wise error distribution
├── Figure4_sequence_performance.png/.pdf# Paper Figure 4: Sequence-by-sequence evaluation
├── Figure5_runtime_performance.png/.pdf# Paper Figure 5: Runtime latency profiling
│
├── results_alerts_test_final.csv       # Frozen reference benchmark results (held-out test split)
├── all_missed_event_summary.csv        # Detailed audit summary of missed hazard events
├── all_missed_event_diagnostic.csv     # Per-frame diagnostic log of missed events
├── test_event_analysis.csv             # Event-level audit analysis
├── test_alert_analysis.csv             # Alert utterance evaluation log
├── test_sequence_summary.csv           # Sequence-level benchmark breakdown
│
├── results_ablation_final\             # Authoritative ablation study results
│   ├── ablation_combined.csv           # Combined metrics across configurations & definitions
│   ├── ablation_per_sequence.csv       # Granular sequence-by-sequence metrics
│   ├── ablation_per_event.csv          # Event-level audit log with sequence tracking
│   ├── ablation_confidence_intervals.csv # 95% bootstrap confidence intervals
│   ├── execution_log.txt               # Verifiable execution & validation log
│   ├── config_*.json                   # JSON configuration files for all 4 experiments
│   ├── ablation_recall.png             # Figure: Event recall comparison
│   ├── ablation_false_alerts.png       # Figure: False alert rate comparison
│   └── ablation_alert_load.png         # Figure: Auditory load & speech rate comparison
│
├── results\cache\                      # Precomputed YOLOv8s detection caches (seq 0000-0020)
├── ABLATION_STUDY_REPORT.md            # Comprehensive research ablation report
├── ABLATION_REPRODUCTION_GUIDE.md      # Reproduction instructions & environment specs
├── FINAL_ABLATION_FILE_INVENTORY.md    # Source-of-truth file classification
├── requirements.txt                    # Pinned Python package dependencies
├── .gitignore                          # Standard research Git ignore rules
└── README.md                           # Master project documentation
```

---

## 5. Installation & Setup

### 5.1 Environment Requirements
- **Operating System:** Windows 10/11, Ubuntu 20.04/22.04, or macOS
- **Python:** Version 3.12 (tested on 3.12.3 64-bit)
- **GPU:** Optional (precomputed detection caches allow complete evaluation on standard CPU)

### 5.2 Clone & Install Dependencies
```bash
git clone https://github.com/ridhi-25/Context-Aware-Assistive-Navigation-System.git
cd Context-Aware-Assistive-Navigation-System

# Create and activate virtual environment (optional but recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

---

## 6. Reproducing Research Experiments

### 6.1 Running the Interactive Streamlit Application
Launch the real-time assistive navigation interface:
```bash
streamlit run app.py
```
Features available in the UI:
- **Video Playback & HUD:** Visual banners showing class, distance, direction, severity, and suggested movement.
- **Audio Modes:** Switch between local offline speech (`pyttsx3`) and browser voice (`SpeechSynthesis`).
- **Interactive Multi-Alert Timeline:** Timeline breakdown of spoken alerts with risk scores and lead times.
- **Sequence Selection:** Load and replay any processed KITTI sequence.

### 6.2 Full Benchmark Evaluation (Held-Out Test Split)
Evaluate the proposed system and baselines across all 10 test sequences:
```bash
python eval_alerts.py --split test
```

### 6.3 Authoritative Ablation Study
Run the sequence-independent ablation study comparing all 4 configurations:
```bash
python run_ablation_study.py
```
Outputs are automatically verified against the frozen baseline and written to `results_ablation_final/`.

### 6.4 Missed-Event Diagnostics
Audit the root causes of all missed hazard events:
```bash
python diagnose_all_missed_events.py
```

### 6.5 Running Test Suites
Verify algorithmic integrity across all unit and regression tests:
```bash
pytest test_core.py test_regression.py test_multi_alert.py test_ablation_fixes.py
```

### 6.6 Generating Publication Figures
Generate the five core research paper figures:
```bash
python make_figure1.py
python make_figure2.py
python make_figure3.py
python make_figure4.py
python make_figure5.py
```

---

## 7. Benchmark Results & Findings

### 7.1 Held-Out Test Evaluation Results
Evaluated on the 10 odd-numbered KITTI Tracking test sequences (4,784 frames, 7.97 minutes):

| Hazard Definition | Metric | Proposed System | Baseline (Nearest) | Baseline (All Detections) |
|---|---|---|---|---|
| **Def A8** ($H=8.0\,\text{m}$) | Recall (%) | **85.0%** | 80.0% | 100.0% |
| | False Alerts / min | **5.77** | 12.30 | 58.20 |
| | Median Lead Time | **2.00 s** | 1.80 s | 3.10 s |
| | Speech Rate | **54.4 wpm** | 81.2 wpm | 324.5 wpm |
| **Def A6** ($H=6.0\,\text{m}$) | Recall (%) | **100.0%** | 100.0% | 100.0% |
| | False Alerts / min | **7.15** | 13.90 | 59.80 |
| **Def B** (TTC / Proximity) | Recall (%) | **55.6%** | 33.3% | 77.8% |
| | False Alerts / min | **8.40** | 15.20 | 61.40 |

*Takeaway:* While an unconstrained baseline achieves high raw recall by broadcasting every detection, it generates an intolerable 58+ false alarms per minute (324 words/min). The proposed system achieves **85.0% recall on A8** with an **88% reduction in speech clutter**, preserving natural hearing for the user.

---

### 7.2 Ablation Study Analysis

Evaluated across 4 architectural configurations on the held-out test split:

| Event Definition | Configuration | Events | Recall (%) | Timely Recall (%) | Median Lead | Alerts / min | False Alerts / min | Words / min |
|---|---|---|---|---|---|---|---|---|
| **A8** ($H=8.0\,\text{m}$) | **Full Proposed System** | 20 | **85.0%** | **85.0%** | **2.00 s** | 10.66 | **5.77** | **54.4** |
| | Without TTC | 20 | 75.0% | 75.0% | 2.00 s | 6.65 | 3.76 | 34.7 |
| | Distance-Only | 20 | 55.0% | 55.0% | 2.80 s | 38.63 | 31.23 | 177.1 |
| | Without Smoothing | 20 | 65.0% | 65.0% | 2.10 s | 6.90 | 4.14 | 36.0 |
| **B** (TTC / Proximity) | **Full Proposed System** | 9 | **55.6%** | **55.6%** | **0.50 s** | 10.66 | **8.40** | **54.4** |
| | Without TTC | 9 | 11.1% | 11.1% | 0.10 s | 6.65 | 5.89 | 34.7 |
| | Distance-Only | 9 | 11.1% | 11.1% | 0.10 s | 38.63 | 33.11 | 177.1 |
| | Without Smoothing | 9 | 11.1% | 11.1% | 0.30 s | 6.90 | 6.27 | 36.0 |

#### Key Insights:
1. **Criticality of TTC for Closing Collision Trajectories:** On Definition B, omitting TTC causes recall to drop from **55.6% to 11.1%** (an 80% relative drop), proving that static distance estimation cannot protect against rapid dynamic closures.
2. **Lateral Path Decay Protects Speech Ergonomics:** Removing lateral path weighting (`abl_dist_only`) causes false alerts to spike by **+441%** (31.23 false alerts/min) and degrades A8 recall to 55.0% because off-path obstacles crowd out the top-2 alert pool.
3. **Kalman Filtering Stabilizes Distance Estimates:** Disabling temporal smoothing (`abl_no_smooth`) leads to single-frame distance jitter, dropping A8 recall to **65.0%** (10 percentage points lower than `abl_no_ttc` at 75.0%).

---

## 8. Datasets & Detection Caching

### KITTI Tracking Dataset Setup
If evaluating on raw video frames, download the [KITTI Tracking Benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) data:
- `data_tracking_image_2/training/image_02/` (Left color camera images)
- `data_tracking_label_2/training/label_02/` (3D ground truth tracking labels)
- `data_tracking_calib/training/calib/` (Camera calibration files)

Set the dataset root path in `kitti_prepare.py` or pass `--root <PATH_TO_KITTI>` to evaluation scripts.

### Zero-GPU Precomputed Detection Caches
To ensure immediate, deterministic reproducibility without GPU hardware or downloading weights, all precomputed YOLOv8s detections for sequences `0000` through `0020` are included in `results/cache/`. The evaluation scripts automatically load these caches.

---

## 9. Citation & Contact

If you use this work, codebase, or evaluation protocol in your research, please cite:

```bibtex
@misc{context_aware_assistive_navigation_2026,
  author = {Ridhi Sai},
  title = {AI-Based Context-Aware Assistive Navigation System for Blind and Visually Impaired People},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/ridhi-25/Context-Aware-Assistive-Navigation-System}}
}
```

**Project Maintainer:** Ridhi Sai ([@ridhi-25](https://github.com/ridhi-25))  
**Academic Affiliation:** Undergraduate Research Opportunities Program (UROP)
