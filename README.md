# Two-Stage Hybrid Quantum-Classical Intrusion Detection System (IDS)

## Project Metadata
- **Project Title:** Two-Stage Hybrid Quantum-Classical Intrusion Detection System with Real-Time SOC Analytics
- **Student Name:** Aditya Acharjee
- **Institution:** Techno College of Engineering Agartala
- **University Roll No.:** 2367040058 | **Student ID:** 23304011002
- **Guide Name:** [Enter Guide's Name]
- **Live Dashboard URL:** [Enter Streamlit Cloud URL]

---

## 1. Abstract
Conventional Network Intrusion Detection Systems (NIDS) powered solely by classical machine learning often struggle to generalize across complex, non-linear, and zero-day attack boundaries. Conversely, pure Quantum Machine Learning (QML) models on Noisy Intermediate-Scale Quantum (NISQ) processors are constrained by low qubit counts, forcing aggressive dimensionality reduction that discards fine-grained packet clues and introduces high simulation latency.

This project presents a **Two-Stage Hybrid Quantum-Classical IDS** trained and evaluated on the **NSL-KDD** dataset. In **Stage 1**, a 4-qubit `ZZFeatureMap` Quantum Support Vector Machine (QSVM) maps PCA-reduced traffic flows into a 16-dimensional Hilbert space for binary anomaly detection (**84.0% accuracy**, outperforming Classical RBF-SVM at **~73.0%**), operating in parallel with a **41-feature Random Forest Hybrid Fusion guard** to recover rare or zero-day attacks lost during compression. In **Stage 2**, flagged intrusions are categorized into **DoS, Probe, R2L, or U2R**, accompanied by rule-based packet anomaly explainability and an audible Security Operations Center (SOC) alert. Precomputed support-vector statevectors enable exact quantum kernel inference in **< 5 ms per packet**, validated alongside NISQ depolarizing gate noise and circuit ablation studies.

---

## 2. Problem Statement & Research Gaps Addressed

### Limitations of Existing Approaches
1. **Classical ML Limitations:** Standard classical kernels (such as RBF-SVM) struggle when normal and malicious flows overlap non-linearly in unseen test distributions (`KDDTest+`), hitting an accuracy ceiling (~73.0%) and missing subtle zero-day shifts.
2. **Pure Quantum ML Limitations:** Near-term NISQ hardware restricts circuits to **4 qubits**, requiring 41 network flow features to be compressed into 4 Principal Component Analysis (PCA) features. This compression strips out subtle packet-level indicators for rare attacks (**R2L** and **U2R**), while full quantum circuit simulation per packet is too slow for real-time network monitoring.
3. **Lack of Actionable SOC Triage:** Existing QML-IDS prototypes stop at offline binary classification (`Normal` vs. `Attack`) without multi-class threat categorization, packet-level explainability, or real-time alerting.

### Core Contributions (Novelty)
- **Stage 1 Quantum Anomaly Detection:** Uses a 4-qubit `ZZFeatureMap` (`reps=2`, linear entanglement) QSVM to capture non-linear feature correlations across $2^4 = 16$ quantum basis states.
- **Parallel 41-Feature Hybrid Fusion:** Pairs the 4-qubit QSVM in parallel with a 41-feature classical guard (`threshold = 0.40`), eliminating the 4-qubit PCA blind spot on rare/zero-day attacks.
- **Stage 2 Multi-Class Triage & Explainability:** Classifies detected attacks into **DoS, Probe, R2L, or U2R** and inspects raw TCP/flow attributes (`serror_rate`, `flag`, `count`, `diff_srv_rate`, `num_failed_logins`, `root_shell`) to explain *why* each packet was flagged.
- **Sub-5 ms Statevector Inference & NISQ Validation:** Precomputes support-vector statevectors for real-time web deployment and benchmarks robustness under simulated depolarizing quantum gate noise.

---

## 3. System Architecture (End-to-End Pipeline)

1. **Telemetry Ingestion & Preprocessing (`01_preprocess.py`):**
   - Loads the **NSL-KDD** dataset (`KDDTrain+.txt` and `KDDTest+.txt`) with 41 network flow features + attack label.
   - Applies One-Hot / Ordinal encoding to categorical protocol features (`protocol_type`, `service`, `flag`), scales numerical features using `MinMaxScaler`, and applies **PCA** to compress 41 features into **4 principal components** suitable for a 4-qubit quantum register.
2. **Stage 1 — Quantum & Classical Anomaly Detection (`03_train_qsvm.py`, `04_train_vqc.py`, `02_train_classical.py`):**
   - Encodes 4D vectors using `ZZFeatureMap(feature_dimension=4, reps=2, entanglement='linear')`.
   - Computes the quantum fidelity kernel $K(x_i, x_j) = |\langle \phi(x_i) | \phi(x_j) \rangle|^2$ for **QSVM** and benchmarks it against **Variational Quantum Classifier (VQC)** (`RealAmplitudes` + `COBYLA`) and five classical baselines (**Classical SVM, Random Forest, Neural Network MLP, XGBoost, Gradient Boosting**).
3. **Stage 1 — Hybrid Fusion Guard (`app.py`):**
   - Evaluates incoming packets simultaneously through the 4-qubit QSVM and a 41-feature Random Forest classifier. If either detects an anomaly, the packet is escalated to Stage 2.
4. **Stage 2 — Multi-Class Threat Categorization & Explainability (`app.py`):**
   - Categorizes flagged intrusions into **DoS** (Denial of Service), **Probe** (Scanning/Reconnaissance), **R2L** (Remote-to-Local), or **U2R** (User-to-Root).
   - Generates human-readable anomaly diagnostics and triggers a synthesized dual-tone audio alert in the SOC dashboard.
5. **NISQ Hardware Noise & Circuit Ablation (`07_noise_and_ablation.py`):**
   - Evaluates accuracy degradation under increasing depolarizing quantum gate error probabilities and compares circuit repetitions (`reps=1` vs. `reps=2`) and entanglement topologies (`linear` vs. `full`).

---

## 4. Repository & File Guide (For Report Figures & Tables)

| File / Folder | Description & Use in Report |
| :--- | :--- |
| `app.py` | Full Streamlit SOC Web Application (Live Packet Inspector, Hybrid Fusion, Stage 2 Triage, Audio Alarm, Benchmarks, and Architecture tabs). |
| `01_preprocess.py` | NSL-KDD preprocessing, feature scaling, and 41-to-4 PCA dimensionality reduction. |
| `02_train_classical.py` | Trains Classical SVM baseline on the 4-feature split. |
| `03_train_qsvm.py` | Trains the 4-qubit `ZZFeatureMap` Quantum Support Vector Machine (QSVM). |
| `04_train_vqc.py` | Trains the 4-qubit Variational Quantum Classifier (VQC). |
| `05_visualize_results.py` | Generates core accuracy comparison and confusion matrix plots. |
| `06_classical_benchmarks.py` | Benchmarks QSVM & VQC against Random Forest, MLP, XGBoost, and Gradient Boosting. |
| `07_noise_and_ablation.py` | Runs NISQ depolarizing noise simulation and circuit depth/entanglement ablation. |
| `retrain_classical_svm.py` | Dynamically retrains Classical SVM and updates benchmark metrics/charts. |
| `results/benchmark_metrics.csv` | Exact Accuracy, Precision, Recall, and F1-Score table for all evaluated models. |
| `results/noise_ablation_metrics.csv` | Numerical results for gate noise rates and circuit ablation configurations. |
| `results/quantum_circuit.png` | **Figure:** 4-Qubit `ZZFeatureMap` quantum circuit diagram. |
| `results/accuracy_comparison.png` | **Figure:** Core Quantum SVM (84.0%) vs. Classical SVM (~73.0%) accuracy chart. |
| `results/extended_benchmark_comparison.png` | **Figure:** Extended 7-model benchmark comparison chart. |
| `results/confusion_matrices.png` | **Figure:** Normal vs. Attack confusion matrices. |
| `results/quantum_noise_robustness.png` | **Figure:** NISQ hardware depolarizing noise robustness curve. |
| `results/ablation_study.png` | **Figure:** Circuit depth and entanglement ablation comparison. |
| `models/` | Saved trained model weights (`qsvm_model.joblib`, `vqc_weights.npy`, `classical_svm.joblib`, `rf_model.joblib`, `mlp_model.joblib`, `xgb_model.joblib`, `gb_model.joblib`). |

---

## 5. How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-run full training & benchmark pipeline
python run_all.py

# 3. Launch the Live Quantum SOC Dashboard
streamlit run app.py
```

---

## 6. Literature Survey & References

1. **Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009).** *A Detailed Analysis of the KDD CUP 99 Data Set.* IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA), pp. 1–6. *(Introduced the NSL-KDD benchmark dataset resolving redundant records in KDD'99).*
2. **Gouveia, A., & Correia, M. (2020).** *Towards Quantum-Enhanced Machine Learning for Network Intrusion Detection.* IEEE 19th International Symposium on Network Computing and Applications (NCA). *(Early QSVM/QNN evaluation on reduced network subsets; limited to binary accuracy without addressing PCA feature loss).*
3. **Payares, E. D., & Martinez-Santos, J. C. (2021).** *Quantum Machine Learning for Intrusion Detection of Distributed Denial of Service Attacks: A Comparative Overview.* SPIE Quantum Computing, Communication, and Simulation. *(Focused exclusively on binary DDoS detection; did not classify multi-class Probe, R2L, or U2R attacks).*
4. **Abreu, S., et al. (2024).** *QML-IDS: Quantum Machine Learning for Intrusion Detection Systems.* IEEE Symposium on Computers and Communications (ISCC). *(Evaluated QSVM and variational circuits offline; incurred high simulator memory overhead with no real-time SOC deployment).*
5. **Lo Anguera, M., et al. (2025).** *Benchmarking Quantum Machine Learning Models for Network Intrusion Detection.* IEEE International Conference on Machine Learning for Communication and Networking (ICMLCN). *(Confirmed QSVM accuracy advantage over classical SVM on network flows, but relied on slow batch quantum circuit simulation).*