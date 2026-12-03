import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
except ImportError:
    raise ImportError(
        "qiskit-aer is required for noise simulation. Run: python -m pip install qiskit-aer"
    )

os.makedirs("results", exist_ok=True)
plt.style.use("default")
sns.set_theme(style="whitegrid")

# 1. Load the exact same NSL-KDD subset used across all benchmarks
X_train = np.load("data/processed/X_train.npy")[:200]
y_train = np.load("data/processed/y_train.npy")[:200]
X_test = np.load("data/processed/X_test.npy")[:50]
y_test = np.load("data/processed/y_test.npy")[:50]

# Standard IBM native basis gates for realistic NISQ noise injection
BASIS_GATES = ["rz", "sx", "x", "cx"]


def build_noise_model(p_2q: float):
    """Build a realistic NISQ depolarizing noise model (1-qubit error ~ 1/5th of 2-qubit CX error)."""
    if p_2q <= 0.0:
        return None
    noise_model = NoiseModel()
    p_1q = min(p_2q / 5.0, 0.75)
    err_1q = depolarizing_error(p_1q, 1)
    err_2q = depolarizing_error(min(p_2q, 0.99), 2)
    noise_model.add_all_qubit_quantum_error(err_1q, ["rz", "sx", "x"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cx"])
    return noise_model


def compute_density_vectors(X: np.ndarray, transpiled_circuit, simulator):
    """Simulate each sample's quantum state (ideal or noisy) as a flattened density matrix."""
    circuits = []
    for x in X:
        bound = transpiled_circuit.assign_parameters(x)
        bound.save_density_matrix()
        circuits.append(bound)

    result = simulator.run(circuits).result()
    vectors = np.array(
        [np.asarray(result.data(i)["density_matrix"]).ravel() for i in range(len(X))]
    )
    return vectors


def evaluate_qsvm(reps: int, entanglement: str, noise_prob: float):
    """Train and evaluate QSVM under a given feature map configuration and hardware noise rate."""
    feature_map = ZZFeatureMap(feature_dimension=4, reps=reps, entanglement=entanglement)
    transpiled = transpile(feature_map, basis_gates=BASIS_GATES, optimization_level=1)

    cx_count = transpiled.count_ops().get("cx", 0)
    depth = transpiled.depth()

    noise_model = build_noise_model(noise_prob)
    simulator = AerSimulator(method="density_matrix", noise_model=noise_model)

    V_train = compute_density_vectors(X_train, transpiled, simulator)
    V_test = compute_density_vectors(X_test, transpiled, simulator)

    # Exact Hilbert-Schmidt quantum kernel: K(x_i, x_j) = Tr(rho_i * rho_j)
    K_train = np.real(V_train @ V_train.conj().T)
    K_test = np.real(V_test @ V_train.conj().T)

    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    y_pred = clf.predict(K_test)
    acc = accuracy_score(y_test, y_pred) * 100.0
    return acc, depth, cx_count


# ---------------------------------------------------------
# Baseline Classical SVM reference (synced with saved 73.0% model)
# ---------------------------------------------------------
if os.path.exists("models/classical_svm.joblib"):
    classical_svm = joblib.load("models/classical_svm.joblib")
else:
    classical_svm = SVC(kernel="linear", random_state=42)
    classical_svm.fit(X_train, y_train)

classical_acc = accuracy_score(y_test, classical_svm.predict(X_test)) * 100.0
print(f"Classical SVM Reference Accuracy: {classical_acc:.1f}%\n")

# ---------------------------------------------------------
# Experiment 1: NISQ Hardware Noise Robustness Curve
# ---------------------------------------------------------
print("=== Experiment 1: Quantum Noise Robustness (ZZFeatureMap, reps=2, linear) ===")
noise_levels = [0.00, 0.01, 0.02, 0.05, 0.10, 0.15]
noise_records = []

t0 = time.time()
for p in noise_levels:
    acc, depth, cx = evaluate_qsvm(reps=2, entanglement="linear", noise_prob=p)
    noise_records.append({
        "Experiment": "Noise Robustness",
        "Config": "reps=2, linear",
        "Noise (%)": round(p * 100, 1),
        "Circuit Depth": depth,
        "CX Gates": cx,
        "Accuracy (%)": round(acc, 2),
    })
    print(f"  Noise {p*100:4.1f}% -> QSVM Accuracy: {acc:.2f}% (Depth={depth}, CX={cx})")

# Plot 1: Noise Robustness Curve
noise_df = pd.DataFrame(noise_records)
fig, ax = plt.subplots(figsize=(8.5, 5), facecolor="white")
ax.set_facecolor("white")

ax.plot(
    noise_df["Noise (%)"],
    noise_df["Accuracy (%)"],
    marker="o",
    linewidth=2.5,
    markersize=8,
    color="#2ECC71",
    label="Quantum SVM (ZZFeatureMap)",
)
ax.axhline(
    y=classical_acc,
    color="#4A90E2",
    linestyle="--",
    linewidth=2,
    label=f"Classical SVM Baseline ({classical_acc:.1f}%)",
)

for x_val, y_val in zip(noise_df["Noise (%)"], noise_df["Accuracy (%)"]):
    ax.annotate(
        f"{y_val:.1f}%",
        (x_val, y_val),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=10,
        fontweight="bold",
    )

ax.set_ylim(40, 100)
ax.set_xlabel("Two-Qubit Gate Depolarizing Error Rate (%)", fontsize=11, fontweight="bold")
ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
ax.set_title("NISQ Hardware Noise Robustness: QSVM vs. Classical Baseline", fontsize=13, fontweight="bold", pad=14)
ax.legend(loc="lower left", frameon=True, facecolor="white")

plt.tight_layout()
plt.savefig("results/quantum_noise_robustness.png", dpi=300, facecolor="white")
plt.close()
print("Saved: results/quantum_noise_robustness.png\n")

# ---------------------------------------------------------
# Experiment 2: Circuit Architecture Ablation Study
# ---------------------------------------------------------
print("=== Experiment 2: Circuit Ablation Study (Ideal 0% vs. NISQ 5% Noise) ===")
configs = [
    ("reps=1, linear", 1, "linear"),
    ("reps=2, linear\n(Baseline)", 2, "linear"),
    ("reps=2, full", 2, "full"),
    ("reps=3, linear", 3, "linear"),
]

ablation_records = []
for label, reps, ent in configs:
    acc_ideal, depth, cx = evaluate_qsvm(reps=reps, entanglement=ent, noise_prob=0.0)
    acc_noisy, _, _ = evaluate_qsvm(reps=reps, entanglement=ent, noise_prob=0.05)
    clean_label = label.replace("\n", " ")
    ablation_records.append({
        "Experiment": "Ablation",
        "Config": clean_label,
        "PlotLabel": label,
        "Circuit Depth": depth,
        "CX Gates": cx,
        "Ideal (0%)": round(acc_ideal, 2),
        "NISQ (5% Noise)": round(acc_noisy, 2),
    })
    print(
        f"  {clean_label:24s} | Depth={depth:2d}, CX={cx:2d} | "
        f"Ideal: {acc_ideal:.1f}% -> 5% Noise: {acc_noisy:.1f}%"
    )

# Plot 2: Grouped Bar Chart for Ablation Study
ab_df = pd.DataFrame(ablation_records)
x = np.arange(len(ab_df))
width = 0.35

fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor="white")
ax.set_facecolor("white")

bars1 = ax.bar(
    x - width / 2, ab_df["Ideal (0%)"], width,
    label="Ideal Simulator (0% Noise)", color="#2ECC71", edgecolor="black", linewidth=0.8
)
bars2 = ax.bar(
    x + width / 2, ab_df["NISQ (5% Noise)"], width,
    label="NISQ Hardware (5% Depolarizing Noise)", color="#E67E22", edgecolor="black", linewidth=0.8
)

for bars in (bars1, bars2):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold"
        )

ax.set_ylim(0, 105)
ax.set_xticks(x)
ax.set_xticklabels(ab_df["PlotLabel"], fontsize=10, fontweight="bold")
ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
ax.set_title("Quantum Feature Map Ablation: Depth & Entanglement under NISQ Noise", fontsize=13, fontweight="bold", pad=14)
ax.legend(loc="upper right", frameon=True, facecolor="white")

plt.tight_layout()
plt.savefig("results/ablation_study.png", dpi=300, facecolor="white")
plt.close()
print("Saved: results/ablation_study.png")

# Save combined metrics CSV for your final report
combined_csv = pd.concat(
    [
        noise_df,
        ab_df.drop(columns=["PlotLabel"]),
    ],
    ignore_index=True,
)
combined_csv.to_csv("results/noise_ablation_metrics.csv", index=False)
print(f"Saved: results/noise_ablation_metrics.csv (Total runtime: {time.time() - t0:.1f}s)")