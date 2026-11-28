# Final Ablation File Inventory & Code Classification

**Project:** AI-Based Context-Aware Assistive Navigation System for Blind and Visually Impaired People  
**Repository Location:** `C:\urop_project`  
**Date:** November 23, 2026  
**Audit Purpose:** Establish source of truth, classify active vs. historical files, and document reproducible research artifacts.

---

## 1. Executive Code Audit: Authoritative vs. Superseded Scripts

### Authoritative Final Runner: `run_ablation_study.py`
- **Status:** **AUTHORITATIVE FINAL SCRIPT** (Category A)
- **Execution Evidence:** Executed at `2026-11-23 02:23:34` (Task `task-451`), generating all final artifacts in `results_ablation_final\`.
- **Methodological Soundness:**
  1. Implements strict **sequence-local scoring**: evaluates each of the 10 test sequences independently (`score(run, sequence_events)`), preventing cross-sequence track ID collisions and timestamp overlap.
  2. Reuses verified YOLOv8s 640px conf=0.25 detection caches for all 10 odd-numbered test sequences (`results\cache\`).
  3. Formally validates that the reference `proposed` configuration matches `results_alerts_test_final.csv` exactly prior to running ablations.
  4. Correctly aggregates sequence-level statistics using `eval_alerts.metrics()` and computes 95% bootstrap confidence intervals via `eval_alerts.bootstrap()`.
  5. Evaluates all four required configurations across all four hazard definitions (A8, A6, A10, B) on 4,784 frames (7.97 minutes).
  6. Outputs tabular CSVs, configuration JSONs, execution log, publication-quality bar charts (`ablation_recall.png`, `ablation_false_alerts.png`, `ablation_alert_load.png`), and `ABLATION_STUDY_REPORT.md`.

### Superseded Implementation: `run_ablations.py`
- **Status:** **SUPERSEDED / REDIRECT WRAPPER** (Category D)
- **History & Defects in Original Version:**
  - An earlier draft of `run_ablations.py` contained a severe methodological defect: it aggregated raw alert mentions into a global dictionary across all sequences before calling `score()`. This caused track ID collisions across sequences and corrupted sequence timestamps, distorting false-alert rates and timely recall.
  - To prevent accidental execution of the flawed logic, `run_ablations.py` was replaced with a minimal 13-line forwarder redirecting directly to `run_ablation_study.main()`.
- **Recommendation:** Can safely be archived or kept as a compatibility pointer.

---

## 2. Comprehensive File Classification

### Category A: KEEP — Final Source Code
*Core files strictly required to execute the pipeline, run the ablation study, and reproduce all research findings.*

| File Name | Path | Purpose & Role | Required for Reproduction? |
|---|---|---|---|
| `run_ablation_study.py` | `C:\urop_project\run_ablation_study.py` | **Authoritative Ablation Runner.** Implements sequence-wise evaluation, validation against frozen baseline, bootstrap CIs, CSV export, and chart generation. | **YES (Primary Runner)** |
| `assist_core.py` | `C:\urop_project\assist_core.py` | **Core System Engine.** Implements `Config`, `Pipeline`, tracker, `DistanceFilter` (Kalman), `_risk()` calculation, risk modes (`full`, `no_ttc`, `distance_only`), and alert gating. | **YES (Frozen Core)** |
| `eval_alerts.py` | `C:\urop_project\eval_alerts.py` | **Evaluation Framework.** Implements `hazard_events()`, `link()`, `score()`, `metrics()`, `bootstrap()`, `load_sequence()`, and `get_detections()`. | **YES (Frozen Eval)** |
| `kitti_prepare.py` | `C:\urop_project\kitti_prepare.py` | **Dataset & Calibration Utilities.** Implements `read_labels()`, `read_calib()`, `get_paths()`, and frame indexing. | **YES (Data Layer)** |
| `eval_detector.py` | `C:\urop_project\eval_detector.py` | **Detection Matching Utilities.** Implements `match()`, `iou()`, and `COMPAT` class mappings. | **YES (Matching Layer)** |
| `eval_cues.py` | `C:\urop_project\eval_cues.py` | **Geometric Cue Computation.** Implements `gt_distance()` (face and center distance calculations). | **YES (Metrics Layer)** |
| `app.py` | `C:\urop_project\app.py` | **Interactive Streamlit Application.** Audio scheduler, multi-alert timeline, playback controls, and visualization UI. | **YES (Application)** |
| `assist_run.py` | `C:\urop_project\assist_run.py` | **Video Processing & Annotation Engine.** Video frame rendering, multi-alert video banner drawing, CSV recording. | **YES (Application)** |
| `test_ablation_fixes.py` | `C:\urop_project\test_ablation_fixes.py` | **Unit Test Suite for Ablation Risk Modes.** Tests `risk_mode='full'`, `no_ttc'`, and `distance_only'` behavior. | **YES (Validation Suite)** |
| `test_core.py` | `C:\urop_project\test_core.py` | **Core Pipeline Unit Tests.** Verifies end-to-end alert generation on synthetic test cases. | **YES (Validation Suite)** |
| `test_regression.py` | `C:\urop_project\test_regression.py` | **Regression Tests.** Verifies consistency of core tracking and risk functions. | **YES (Validation Suite)** |
| `test_multi_alert.py` | `C:\urop_project\test_multi_alert.py` | **Multi-Alert Verification.** Tests multi-alert candidate handling. | **YES (Validation Suite)** |

---

### Category B: KEEP — Final Experimental Results
*Authoritative experimental artifacts, benchmarks, configuration files, and research documentation.*

| File Name | Path | Purpose & Role | Required for Reproduction? |
|---|---|---|---|
| `results_alerts_test_final.csv` | `C:\urop_project\results_alerts_test_final.csv` | **Authoritative Frozen Benchmark.** The frozen evaluation results of the proposed system and baselines on the held-out test split. | **YES (Ground Truth)** |
| `ablation_combined.csv` | `results_ablation_final\ablation_combined.csv` | **Authoritative Ablation Table.** Aggregated metrics (recall, false/min, lead time, words/min) across all 4 configs and 4 definitions (16 rows). | **YES (Primary Output)** |
| `ablation_per_sequence.csv` | `results_ablation_final\ablation_per_sequence.csv` | **Sequence-Level Breakdown.** Disaggregated metrics for every sequence, configuration, and definition (160 rows). | **YES (Detailed Output)** |
| `ablation_per_event.csv` | `results_ablation_final\ablation_per_event.csv` | **Event-Level Audit Trail.** Warning status, timestamps, and lead times for every ground-truth hazard event (268 rows). | **YES (Detailed Output)** |
| `ablation_confidence_intervals.csv` | `results_ablation_final\ablation_confidence_intervals.csv` | **Statistical Significance.** 95% bootstrap confidence intervals for all metrics across sequences (192 rows). | **YES (Statistical Output)** |
| `execution_log.txt` | `results_ablation_final\execution_log.txt` | **Verifiable Execution Log.** Timestamped record of cache verification, baseline matching, and runtime metrics. | **YES (Audit Log)** |
| `ABLATION_STUDY_REPORT.md` | `results_ablation_final\ABLATION_STUDY_REPORT.md` | **Formal Research Report.** Comprehensive documentation of methodology, findings, technical analysis, and limitations. | **YES (Final Report)** |
| `ablation_recall.png` | `results_ablation_final\ablation_recall.png` | **Publication Figure 1.** Bar chart comparing hazard event recall across definitions. | **YES (Figure)** |
| `ablation_false_alerts.png` | `results_ablation_final\ablation_false_alerts.png` | **Publication Figure 2.** Bar chart comparing false alert rates across definitions. | **YES (Figure)** |
| `ablation_alert_load.png` | `results_ablation_final\ablation_alert_load.png` | **Publication Figure 3.** Bar chart comparing auditory load (alerts/min and words/min). | **YES (Figure)** |
| `config_proposed.json` | `results_ablation_final\config_proposed.json` | Config parameters for reference full proposed system. | **YES (Reproducibility)** |
| `config_abl_no_ttc.json` | `results_ablation_final\config_abl_no_ttc.json` | Config parameters for without-TTC ablation. | **YES (Reproducibility)** |
| `config_abl_dist_only.json` | `results_ablation_final\config_abl_dist_only.json` | Config parameters for distance-only ablation. | **YES (Reproducibility)** |
| `config_abl_no_smooth.json` | `results_ablation_final\config_abl_no_smooth.json` | Config parameters for without-smoothing ablation. | **YES (Reproducibility)** |
| `dets_*.json` (10 files) | `results\cache\dets_0001_...json` to `...0019_...json` | **Precomputed YOLOv8s Detection Caches.** Required to evaluate without GPU/detector re-inference. | **YES (Data Dependency)** |

---

### Category C: OPTIONAL — Historical & Diagnostic Files
*Diagnostic scripts, scratch files, and intermediate analyses produced during development. Useful for audit trail but not needed to rerun the ablation study.*

| File Name | Path | Description & Recommendation |
|---|---|---|
| `diagnose_topk.py` | `C:\urop_project\diagnose_topk.py` | Standalone diagnostic analyzing top-K candidate gate on sequence `0019`. **Optional (Retain for diagnostic reference).** |
| `topk_*.csv` (3 files) | `C:\urop_project\topk_*.csv` | Diagnostic outputs for top-K analysis. **Optional.** |
| `diagnose_all_missed_events.py` | `C:\urop_project\diagnose_all_missed_events.py` | Diagnostic script auditing the 17 missed hazard events across test sequences. **Optional (Valuable audit trail).** |
| `all_missed_event_*.csv` (2 files) | `C:\urop_project\all_missed_event_*.csv` | Outputs of missed event audit. **Optional.** |
| `scratch_audit.py` | `C:\urop_project\scratch_audit.py` | Scratch script checking frozen benchmark metrics. **Optional.** |
| `scratch_verify_audit.py` | `C:\urop_project\scratch_verify_audit.py` | Scratch script used to verify output consistency. **Optional.** |
| `scratch_*.py` | `C:\urop_project\scratch_*.py` | Ad-hoc inspection helpers (`scratch_analysis.py`, `scratch_gid34.py`, `scratch_missed.py`, etc.). **Safe to archive or delete.** |
| `make_figure1.py` - `make_figure5.py` | `C:\urop_project\make_figure*.py` | Plotting scripts for general paper figures (Figures 1–5). **Retain for general paper publication.** |
| `Figure1_*` - `Figure5_*` | `C:\urop_project\Figure*.*` | Pre-existing paper figures. **Retain for paper publication.** |
| `test_event_analysis.csv` | `C:\urop_project\test_event_analysis.csv` | Prior event-level error analysis. **Optional.** |
| `test_alert_analysis.csv` | `C:\urop_project\test_alert_analysis.csv` | Prior alert-level error analysis. **Optional.** |
| `test_sequence_summary.csv` | `C:\urop_project\test_sequence_summary.csv` | Prior sequence-level summary. **Optional.** |

---

### Category D: SUPERSEDED — Old Implementations
*Files that have been replaced or made redundant by newer authoritative implementations.*

| File Name | Path | Reason for Superseding | Recommendation |
|---|---|---|---|
| `run_ablations.py` | `C:\urop_project\run_ablations.py` | The initial implementation merged cross-sequence mentions prior to scoring. It is currently a wrapper pointing to `run_ablation_study.py`. | **SUPERSEDED:** Retain as compatibility wrapper or archive. |
| `assist_core_before_*.py` (4 files) | `C:\urop_project\assist_core_before_*.py` | Historical backups created prior to rank fix, calibration, and multi-alert features. | **SUPERSEDED:** Safe to archive into a `backup\` folder. |
| `assist_run_before_*.py` (4 files) | `C:\urop_project\assist_run_before_*.py` | Historical backups of video runner before streaming and multi-alert enhancements. | **SUPERSEDED:** Safe to archive into a `backup\` folder. |
| `app_before_*.py` (7 files) | `C:\urop_project\app_before_*.py` | Historical backups of Streamlit application before priority audio and UI optimizations. | **SUPERSEDED:** Safe to archive into a `backup\` folder. |
| `eval_alerts_before_width_test.py`| `C:\urop_project\eval_alerts_before_width_test.py` | Historical backup of evaluation script. | **SUPERSEDED:** Safe to archive into a `backup\` folder. |
