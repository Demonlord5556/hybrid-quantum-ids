import os
import json
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from qiskit_machine_learning.algorithms.classifiers import VQC

os.makedirs("results", exist_ok=True)

plt.style.use("default")
sns.set_theme(style="whitegrid")

# 1. Load test subset (same 50 samples used across all models)
X_test = np.load("data/processed/X_test.npy")[:50]
y_test = np.load("data/processed/y_test.npy")[:50]

# 2. Load saved Classical SVM & QSVM models and predict dynamically
print("Loading saved models...")
classical_svm = joblib.load("models/classical_svm.joblib")
qsvm = joblib.load("models/qsvm_model.joblib")

y_pred_classical = classical_svm.predict(X_test)
y_pred_qsvm = qsvm.predict(X_test)

acc_classical = accuracy_score(y_test, y_pred_classical) * 100
acc_qsvm = accuracy_score(y_test, y_pred_qsvm) * 100
cm_classical = confusion_matrix(y_test, y_pred_classical)
cm_qsvm = confusion_matrix(y_test, y_pred_qsvm)

# 3. Load latest VQC metrics automatically (or evaluate saved VQC model directly)
if os.path.exists("results/vqc_metrics.json"):
    with open("results/vqc_metrics.json", "r") as f:
        vqc_data = json.load(f)
    acc_vqc = vqc_data["accuracy"]
    cm_vqc = np.array(vqc_data["confusion_matrix"])
else:
    vqc = VQC.load("models/vqc_model.model")
    y_pred_vqc = vqc.predict(X_test)
    acc_vqc = accuracy_score(y_test, y_pred_vqc) * 100
    cm_vqc = confusion_matrix(y_test, y_pred_vqc)

# ---------------------------------------------------------
# Chart 1: Accuracy Comparison Bar Chart
# ---------------------------------------------------------
models = ["Classical SVM", "Quantum SVM\n(Hybrid)", "VQC\n(Pure Quantum)"]
accuracies = [acc_classical, acc_qsvm, acc_vqc]
colors = ["#4A90E2", "#2ECC71", "#E74C3C"]

fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
ax.set_facecolor("white")

bars = ax.bar(models, accuracies, color=colors, width=0.5, edgecolor="black", linewidth=0.8)
ax.set_ylim(0, 105)
ax.set_ylabel("Test Accuracy (%)", fontsize=12, fontweight="bold")
ax.set_title("NSL-KDD Intrusion Detection: Model Accuracy Comparison", fontsize=14, fontweight="bold", pad=15)

for bar, acc in zip(bars, accuracies):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{acc:.1f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig("results/accuracy_comparison.png", dpi=300, facecolor="white")
plt.close()
print(f"Saved: results/accuracy_comparison.png ({acc_classical:.1f}% / {acc_qsvm:.1f}% / {acc_vqc:.1f}%)")

# ---------------------------------------------------------
# Chart 2: Side-by-Side Confusion Matrix Heatmaps
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor="white")
cms = [cm_classical, cm_qsvm, cm_vqc]
titles = [
    f"Classical SVM ({acc_classical:.1f}%)",
    f"Quantum SVM ({acc_qsvm:.1f}%)",
    f"VQC ({acc_vqc:.1f}%)",
]
labels = ["Normal", "Attack"]

for ax, cm, title in zip(axes, cms, titles):
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("Actual Label", fontsize=10, fontweight="bold")

plt.suptitle("Confusion Matrices (Normal vs. Attack Traffic)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved: results/confusion_matrices.png")

# ---------------------------------------------------------
# Chart 3: Quantum Feature Map Circuit Diagram
# ---------------------------------------------------------
try:
    from qiskit.circuit.library import ZZFeatureMap

    feature_map = ZZFeatureMap(feature_dimension=4, reps=2, entanglement="linear")
    circuit_fig = feature_map.decompose().draw(output="mpl", style="iqp")
    circuit_fig.savefig("results/quantum_circuit.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(circuit_fig)
    print("Saved: results/quantum_circuit.png")
except Exception as e:
    print(f"Skipping circuit diagram (optional dependency missing): {e}")

print("\nAll visualizations automatically synced in the 'results' folder!")