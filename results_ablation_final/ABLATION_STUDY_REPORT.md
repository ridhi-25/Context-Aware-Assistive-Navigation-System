# Ablation Study Report: Component Contributions in Vision-Based Hazard Warning for Assistive Navigation

**Project:** AI-Based Context-Aware Assistive Navigation System for Blind and Visually Impaired (BVI) People  
**Dataset:** KITTI Tracking Benchmark (Held-out Test Split: 10 Odd-Numbered Sequences)  
**Date:** November 23, 2026  
**Evaluation Script:** `run_ablation_study.py`  
**Output Directory:** `C:\urop_project\results_ablation_final\`  

---

## 1. Executive Summary

This ablation study investigates the empirical contribution of key architectural components within the proposed context-aware visual assistance hazard-alert system. Evaluated across 10 held-out test sequences (4,784 frames, 7.97 minutes of real-world driving/walking video) on the KITTI Tracking dataset, four configurations were benchmarked under identical detector inputs (YOLOv8s, 640px, conf=0.25) and hazard definitions (A8, A6, A10, and B).

### Primary Findings
1. **Time-to-Contact (TTC) is indispensable for dynamic and imminent hazards (Definition B):**
   - Disabling TTC (`abl_no_ttc`) causes hazard recall under Definition B to collapse from **55.6% to 11.1%** (an 80.0% relative drop), reducing median warning lead time from **0.50 s to 0.10 s**.
   - On static/proximity hazards (Definition A8), removing TTC moderately reduces recall from **85.0% to 75.0%**, while decreasing false alerts from 5.77 to 3.76 alerts/min.
2. **Lateral Path Weighting is critical for auditory ergonomics and candidate selection:**
   - Removing lateral path weighting (`abl_dist_only`, where $path = 1.0$ across the full field-of-view) causes false alerts to explode from **5.77 to 31.23 false alerts/min** (a **+441% increase**), and speech output to surge from **54.4 to 177.1 words/min**.
   - Crucially, this auditory flooding also **degrades event recall** (A8 recall drops from **85.0% to 55.0%**) because irrelevant off-axis obstacles crowd the top-2 alert candidates and trigger cooldown gates, suppressing warnings for true in-path hazards.
3. **Temporal Smoothing (Kalman Filtering) stabilizes distance estimates:**
   - Disabling temporal filtering (`abl_no_smooth`) relies on raw, single-frame bounding-box distance estimates and zeroes velocity. This reduces A8 recall from **85.0% to 65.0%** (worse than simply disabling TTC at 75.0%), demonstrating that distance jitter causes dropped tracks and unstable risk ranking.

---

## 2. Experimental Methodology & Evaluation Protocol

### 2.1 Dataset and Split
- **Benchmark:** KITTI Tracking dataset (annotated video sequences).
- **Split:** Held-out test split consisting of all 10 odd-numbered sequences: `0001`, `0003`, `0005`, `0007`, `0009`, `0011`, `0013`, `0015`, `0017`, `0019`.
- **Total Data:** 4,784 frames at $\Delta t = 0.1\,\text{s}$ (7.97 minutes total duration).
- **Target Classes:** Pedestrian, Cyclist, Car, Van, Truck.

### 2.2 Correct Sequence-Local Scoring Protocol
Earlier ablation scripts improperly concatenated alert mentions across sequences before scoring, causing cross-sequence track ID collisions and corrupted false alert counts. The methodology implemented in `run_ablation_study.py` adheres strictly to `eval_alerts.py`:
1. Each video sequence is processed **completely independently** with a freshly initialized `Pipeline` instance.
2. Alert mentions are matched exclusively against ground-truth hazard events within that specific sequence.
3. Sequence-level statistics are generated via `score(run, sequence_events)`.
4. Sequence-level statistics are aggregated across all 10 sequences using `metrics(stats)`.
5. 95% bootstrap confidence intervals are computed over sequences ($B = 1000$ resamples) using `bootstrap(stats)`.
6. Validation check: The reference configuration reproduced the frozen benchmark results in `results_alerts_test_final.csv` exactly down to machine precision.

### 2.3 Hazard Event Definitions
- **Definition A8 (Nominal Proximity):** Ground-truth obstacle in lateral corridor ($|x| \le 1.2\,\text{m}$) with nearest visible face distance $d \le 8.0\,\text{m}$ for $\ge 5$ consecutive frames ($N=20$ events).
- **Definition A6 (Close Proximity):** Same corridor, $d \le 6.0\,\text{m}$ for $\ge 5$ consecutive frames ($N=10$ events).
- **Definition A10 (Extended Proximity):** Same corridor, $d \le 10.0\,\text{m}$ for $\ge 5$ consecutive frames ($N=28$ events).
- **Definition B (Imminent / Dynamic TTC):** Same corridor, $d \le 3.0\,\text{m}$ OR ($v_{\text{closing}} > 0.3\,\text{m/s}$ and $d \le 15\,\text{m}$ and $\text{TTC} \le 3.0\,\text{s}$) for $\ge 3$ consecutive frames ($N=9$ events).
- **Warning Window:** An alert is credited if spoken between $t_0 - 5.0\,\text{s}$ and $t_1$. An alert is *timely* if delivered prior to critical time $t_c$.

---

## 3. Investigated Configurations

| Configuration | System Identifier | Key Code Overrides | Component Description |
|---|---|---|---|
| **1. Full Proposed System** | `proposed` | `{}` | Complete proposed pipeline: Constant-velocity Kalman distance filter, TTC estimation, exponential lateral path decay ($w = 0.9\,\text{m}$), risk-ranked top-2 candidate selection, and multi-tier cooldown suppression. |
| **2. Without TTC** | `abl_no_ttc` | `{"risk_mode": "no_ttc"}` | **Component ablation:** TTC term omitted from risk score ($risk = \text{severity} \times path \times 0.6 \cdot prox$) and TTC critical trigger disabled. Kalman smoothing, distance estimation, and lateral path weighting remain fully active. |
| **3. Distance-Only** | `abl_dist_only` | `{"risk_mode": "distance_only"}` | **Combined ablation:** TTC term omitted AND lateral path decay removed ($path = 1.0$ for all objects). Obstacles are scored strictly based on 1D radial distance across the entire camera horizontal field-of-view. |
| **4. Without Smoothing** | `abl_no_smooth` | `{"smooth": False}` | **Combined ablation:** Temporal Kalman distance filter disabled. System relies on raw single-frame pinhole measurements ($Z = f_y \cdot H / h$). Relative velocity is zero and TTC is structurally unavailable. |

---

## 4. Empirical Results

### 4.1 Aggregate Comparison Across Alert Definitions

| Event Definition | Configuration | Events | Warned | Recall (%) | Timely Recall (%) | Median Lead (s) | Alerts / min | False / min | Words / min |
|---|---|---|---|---|---|---|---|---|---|
| **A8** ($H=8.0\,\text{m}$) | **Full Proposed System** | 20 | 17 | **85.0%** | **85.0%** | **2.00** | 10.66 | 5.77 | 54.4 |
| | Without TTC | 20 | 15 | 75.0% | 75.0% | 2.00 | 6.65 | 3.76 | 34.7 |
| | Distance-Only | 20 | 11 | 55.0% | 55.0% | 2.80 | 38.63 | 31.23 | 177.1 |
| | Without Smoothing | 20 | 13 | 65.0% | 65.0% | 2.10 | 6.90 | 4.14 | 36.0 |
| **A6** ($H=6.0\,\text{m}$) | **Full Proposed System** | 10 | 10 | **100.0%** | **100.0%** | **1.90** | 10.66 | 7.15 | 54.4 |
| | Without TTC | 10 | 10 | 100.0% | 100.0% | 1.90 | 6.65 | 4.39 | 34.7 |
| | Distance-Only | 10 | 9 | 90.0% | 90.0% | 2.20 | 38.63 | 31.48 | 177.1 |
| | Without Smoothing | 10 | 10 | 100.0% | 100.0% | 1.90 | 6.90 | 4.64 | 36.0 |
| **A10** ($H=10.0\,\text{m}$) | **Full Proposed System** | 28 | 18 | **64.3%** | **64.3%** | **2.05** | 10.66 | 5.52 | 54.4 |
| | Without TTC | 28 | 17 | 60.7% | 60.7% | 2.00 | 6.65 | 3.51 | 34.7 |
| | Distance-Only | 28 | 13 | 46.4% | 46.4% | 2.40 | 38.63 | 30.98 | 177.1 |
| | Without Smoothing | 28 | 17 | 60.7% | 60.7% | 1.90 | 6.90 | 3.64 | 36.0 |
| **B** (TTC / Proximity) | **Full Proposed System** | 9 | 5 | **55.6%** | **55.6%** | **0.50** | 10.66 | 8.40 | 54.4 |
| | Without TTC | 9 | 1 | 11.1% | 11.1% | 0.10 | 6.65 | 5.89 | 34.7 |
| | Distance-Only | 9 | 1 | 11.1% | 11.1% | 0.10 | 38.63 | 33.11 | 177.1 |
| | Without Smoothing | 9 | 1 | 11.1% | 11.1% | 0.30 | 6.90 | 6.27 | 36.0 |

---

### 4.2 95% Bootstrap Confidence Intervals (Key Metrics)

| Event Definition | Configuration | Recall (95% CI) | False Alerts / min (95% CI) | Median Lead Time (s) (95% CI) |
|---|---|---|---|---|
| **A8** | Full Proposed System | 0.850 [0.333, 1.000] | 5.769 [3.339, 7.942] | 2.00 [1.85, 5.70] |
| | Without TTC | 0.750 [0.333, 1.000] | 3.763 [1.714, 5.735] | 2.00 [1.95, 3.70] |
| | Distance-Only | 0.550 [0.313, 1.000] | 31.229 [23.916, 38.161] | 2.80 [1.80, 3.40] |
| | Without Smoothing | 0.650 [0.333, 1.000] | 4.139 [1.736, 6.510] | 2.10 [1.95, 3.70] |
| **B** | Full Proposed System | 0.556 [0.200, 1.000] | 8.403 [3.196, 14.004] | 0.50 [0.30, 0.80] |
| | Without TTC | 0.111 [0.000, 0.333] | 5.895 [1.863, 10.255] | 0.10 [0.10, 0.10] |
| | Distance-Only | 0.111 [0.000, 0.333] | 33.110 [24.792, 40.355] | 0.10 [0.10, 0.10] |
| | Without Smoothing | 0.111 [0.000, 0.333] | 6.271 [1.792, 11.226] | 0.30 [0.30, 0.30] |

---

## 5. Technical Interpretation

### 5.1 The Role of Time-to-Contact (TTC)
- **Dynamic Safety Criticality:** Under Definition B, which evaluates closing hazards where obstacle velocity and collision time dictate urgency, removing TTC causes an acute drop in hazard detection: **recall collapses from 55.6% to 11.1%**, and median warning lead drops to just 0.10 s. This demonstrates that distance proximity alone cannot detect impending collisions caused by rapidly closing oncoming vehicles or crossing pedestrians.
- **Auditory Trade-off on Static Hazards:** Under nominal proximity definitions (A8, A10), removing TTC reduces the overall alert rate from 10.66 to 6.65 alerts/min and false alarms from 5.77 to 3.76/min, with only a minor loss in recall (from 85% to 75% on A8). This reveals that while TTC increases alert volume during general navigation, it is strictly necessary to preserve coverage on closing collision trajectories.

### 5.2 The Critical Function of Lateral Path Weighting
- **False Alarm Elimination:** In `abl_dist_only`, removing the exponential lateral penalty ($path = 1.0$) causes false alarms to jump by **+441%** (from 5.77 to 31.23 false alerts/min). In a practical BVI mobility context, delivering 38.6 alerts/min (177 words/min) represents severe cognitive overload and auditory masking of natural acoustic environmental cues.
- **Candidate Pool Crowding:** More unexpectedly, `abl_dist_only` also **reduces event recall** from 85.0% to 55.0% on A8 and 64.3% to 46.4% on A10. Because the system limits spoken alerts to the top-2 ranked candidates, distant non-hazardous objects on the far sidewalk (e.g., parked cars at $X = 3\,\text{m}$) crowd out true hazards in the user's travel path ($|X| \le 0.9\,\text{m}$). Lateral path decay is therefore both a filter for speech ergonomics and an essential mechanism for hazard prioritization.

### 5.3 The Contribution of Temporal Smoothing (Kalman Filtering)
- **Distance Jitter vs. Track Stability:** Disabling the Kalman filter (`abl_no_smooth`) forces the system to rely on single-frame bounding box heights. Under high-frequency bounding box noise, estimated distance jumps between frames. This distance jitter causes objects to prematurely drop below the `min_box_px` or `medium_thr` thresholds or fail consistent track-age gating, causing A8 recall to decline to **65.0%**.
- Comparing `abl_no_smooth` (65.0% A8 recall) against `abl_no_ttc` (75.0% A8 recall) isolates the independent value of distance smoothing: even in the absence of TTC, temporal filtering provides a **+10.0 percentage point recall improvement** purely by stabilizing distance estimates over time.

---

## 6. Threats to Validity and Limitations

1. **Dataset Nature:** KITTI Tracking is captured from a moving vehicle platform rather than a pedestrian body-worn sensor. While obstacle relative motions and camera geometry match forward navigation, pedestrian ego-dynamics (e.g., head bobbing, abrupt turns) are not captured.
2. **Coupled Nature of Smoothing and Velocity:** In the existing architecture, velocity estimation and TTC are derived from the Kalman filter state vector $[Z, \dot{Z}]^T$. Disabling smoothing (`smooth = False`) inherently zeroes $\dot{Z}$ and eliminates TTC. Thus, `abl_no_smooth` is a joint ablation of smoothing and velocity rather than an isolated distance-only filter test.
3. **Detection Bottleneck:** Across all configurations, detector misdetections (YOLOv8s missing small or occluded pedestrians beyond 15 m) set an upper bound on early warning capability, as diagnosed in the accompanying missed-event diagnostic study.

---

## 7. Artifacts & Generated Files

All generated experiment artifacts are stored in `C:\urop_project\results_ablation_final\`:

- `ablation_combined.csv`: Summary metrics across all 4 configurations and 4 definitions.
- `ablation_per_sequence.csv`: Granular sequence-by-sequence metrics (160 rows).
- `ablation_per_event.csv`: Individual event outcomes, timestamps, and lead times (268 rows).
- `ablation_confidence_intervals.csv`: 95% bootstrap confidence intervals for all metrics (192 rows).
- `execution_log.txt`: Verifiable execution timestamp log and sequence-level validation outputs.
- `config_proposed.json`, `config_abl_no_ttc.json`, `config_abl_dist_only.json`, `config_abl_no_smooth.json`: Standalone machine-readable configuration files.
- `ablation_recall.png`: Bar chart comparing event recall across definitions.
- `ablation_false_alerts.png`: Bar chart comparing false alert rates per minute.
- `ablation_alert_load.png`: Bar chart illustrating total auditory load (alerts/min and words/min).
