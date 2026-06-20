# Capstone Design Document: Hybrid Agentic FDD Architecture

**Objective:**
Develop a two-stage Fault Detection and Diagnostics (FDD) pipeline. Stage 1 utilizes domain-adapted machine learning (CatBoost) to act as a highly sensitive, low-cost anomaly trigger. Stage 2 utilizes an Agentic Large Language Model (LLM) equipped with Retrieval-Augmented Generation (RAG) to perform stateful, physics-based verification and generate plain-English diagnostic reports.

---

## Part 1: Machine Learning Classification (The Trigger)

### 1. Domain Scope & Data Integrity
* **Scope:** The target domain for adaptation was restricted strictly to the Office BMS environment.
* **Justification:** Initial validation revealed severe data missingness and schema inconsistencies in the Warehouse dataset. Furthermore, the Office data possessed explicit compressor staging signals (`stage_1_active`), eliminating the need to synthetically infer mechanical cooling loads and ensuring high thermodynamic fidelity.

### 2. Core Architecture & Feature Engineering
* **Chronological Data Splitting (Preventing Data Leakage):** We strictly prohibited random `train_test_split` shuffling, implementing an 80/10/10 chronological split. This forces the model to learn thermodynamic physics rather than memorizing timelines, preventing artificially inflated (1.00) F1 scores.
* **Physics-Informed ML (PI-ML):** * *Ambient-to-Supply Differential:* Engineered to provide environmental condenser-load context, preventing the model from hallucinating faults during extreme heatwaves.
  * *Thermodynamic Derivative (`sat_derivative`):* We calculated the rate of change of the supply air temperature over a rolling window. This allowed the model to successfully distinguish between a failing compressor and a healthy compressor in a transient "pull-down" state, significantly reducing False Positives during system startup.
  * *Dynamic Operational Envelope (`is_healthy_cooling`):* A boolean feature combining mechanical state with thermodynamic reality. It flags `1` (Healthy) only if the compressor is active AND the system is either in a steady-state cooling envelope ($52^\circ\text{F} - 62^\circ\text{F}$) OR in an active transient "pull-down" phase (`sat_derivative` < -0.5). This provided the model with a hard mathematical shortcut to confidently identify normal operations, significantly reducing False Positives during system startup.

### 3. Model Adaptation & Class Balancing
* **Teacher-Student Pseudo-Labeling:** A Base Model trained on LBNL lab data evaluated the Office BMS data, selecting predictions with $>90\%$ confidence to serve as "pseudo-labels" for the Adapted Model.
* **Explicit Loop vs. Scikit-Learn:** We engineered a custom self-training loop rather than using `sklearn.semi_supervised.SelfTrainingClassifier`. The automated wrapper acts as a black box and would cause "majority-class wash-out" by ingesting tens of thousands of "Normal" BMS rows.
* **Dynamic Capping & Weighting:** We implemented a dynamic cap to restrict the ingestion of Normal pseudo-labels to $\sim 33\%$ of the LBNL training size. We simultaneously maintained `auto_class_weights='Balanced'` in the CatBoost initialization to ensure the model respected the natural rarity of faults.

---

## Part 2: Agentic LLM Diagnostics (The Reasoning Engine)

### 1. The "Lab Simulation Bias" 
During the evaluation of the Base Model on the pristine LBNL hold-out set, we discovered a fundamental flaw in the lab-generated data: it severely over-indexes on simulated faults and under-represents diverse, healthy baseline operations. Consequently, a purely data-driven model inherits a bias toward guessing "Fault," resulting in a low Normal Recall (high False Positive rate). 

### 2. The Hybrid FDD Workflow
Because a purely data-driven classification model struggles with this lab-to-real-world baseline shift, we implemented a Two-Stage Hybrid architecture to prevent facility manager "alarm fatigue":
* **Stage 1 (The Trigger):** CatBoost acts as a stateless, highly sensitive radar. It processes millions of telemetry rows at near-zero compute cost. It is optimized for **High Recall**, guaranteeing it almost never misses a creeping mechanical failure, but it generates occasional False Positives.
* **Stage 2 (The Senior Technician):** When CatBoost flags an anomaly, it triggers the Agentic AI. The LLM uses RAG to pull the previous 4 hours of sensor telemetry and the exact manufacturer troubleshooting manual. Using temporal context and mechanical reasoning, the LLM filters out the False Positives (e.g., recognizing a harmless transient start-up delay). If verified as a True Positive, it generates an actionable dispatch report.

---

## Part 3: Known Limitations & Engineering Trade-offs

* **Undercharge vs. Overcharge Recall Prioritization:** The Adapted Model achieved near-perfect Recall ($\sim 0.99$) for Undercharge faults, while Overcharge Recall stabilized lower ($\sim 0.69$). We accepted this trade-off based on mechanical realities: Undercharge represents a dynamic, creeping failure (micro-leaks) that requires continuous automated monitoring. Overcharge is a static, human-induced error that occurs strictly during maintenance windows. Therefore, maximizing sensitivity to dynamic leaks was our primary deployment objective.
* **Indirect Refrigerant Diagnostics:**
  Because the model only observes air-side temperatures, it cannot definitively prove a loss of refrigerant mass via superheat/subcooling. It acts as an early warning symptom-detector to dispatch a technician with manifold gauges.