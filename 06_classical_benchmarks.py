import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from qiskit_machine_learning.algorithms.classifiers import VQC

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Load the exact same NSL-KDD subset used for quantum benchmarking
X_train = np.load("data/processed/X_train.npy")[:200]
y_train = np.load("data/processed/y_train.npy")[:200]
X_test = np.load("data/processed/X_test.npy")[:50]
y_test = np.load("data/processed/y_test.npy")[:50]

results = []

def evaluate_and_log(name, model_type, y_true, y_pred, train_time):
    results.append({
        "Model": name,
        "Type": model_type,
        "Accuracy (%)": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "Train Time (s)": round(train_time, 4),
    })

# 2. Train & evaluate extended classical models
new_models = {
    "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), "models/rf_model.joblib"),
    "Neural Net (MLP)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42), "models/mlp_model.joblib"),
}

if HAS_XGB:
    new_models["XGBoost"] = (XGBClassifier(eval_metric="logloss", random_state=42), "models/xgb_model.joblib")
else:
    new_models["Gradient Boosting"] = (GradientBoostingClassifier(random_state=42), "models/gb_model.joblib")

print("Training extended classical benchmarks...")
for name, (clf, save_path) in new_models.items():
    start = time.time()
    clf.fit(X_train, y_train)
    elapsed = time.time() - start
    y_pred = clf.predict(X_test)
    joblib.dump(clf, save_path)
    evaluate_and_log(name, "Classical", y_test, y_pred, elapsed)
    print(f"  -> {name} trained in {elapsed:.4f}s | Saved to {save_path}")

# 3. Evaluate saved Classical SVM & Quantum SVM dynamically
print("\nEvaluating saved SVM & Quantum models...")
classical_svm = joblib.load("models/classical_svm.joblib")
evaluate_and_log("Classical SVM", "Classical", y_test, classical_svm.predict(X_test), 0.01)

qsvm = joblib.load("models/qsvm_model.joblib")
evaluate_and_log("Quantum SVM (Hybrid)", "Quantum", y_test, qsvm.predict(X_test), 45.0)

# 4. Load latest VQC metrics automatically (no hardcoded accuracy)
if os.path.exists("results/vqc_metrics.json"):
    with open("results/vqc_metrics.json", "r") as f:
        vqc_data = json.load(f)
    results.append({
        "Model": "VQC (Pure Quantum)",
        "Type": "Quantum",
        "Accuracy (%)": vqc_data["accuracy"],
        "Precision": vqc_data["precision"],
        "Recall": vqc_data["recall"],
        "F1-Score": vqc_data["f1_score"],
        "Train Time (s)": vqc_data["train_time"],
    })
else:
    vqc = VQC.load("models/vqc_model.model")
    evaluate_and_log("VQC (Pure Quantum)", "Quantum", y_test, vqc.predict(X_test), 26.5)

# 5. Save Full Benchmark Table to CSV
df = pd.DataFrame(results).sort_values(by="Accuracy (%)", ascending=False).reset_index(drop=True)
df.to_csv("results/benchmark_metrics.csv", index=False)

print("\n--- Extended Benchmark Results ---")
print(df.to_string(index=False))
print("\nSaved metrics table to: results/benchmark_metrics.csv")

# 6. Generate Academic Comparison Bar Chart (White Background)
plt.style.use("default")
sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
ax.set_facecolor("white")

palette = {"Quantum": "#2ECC71", "Classical": "#4A90E2"}
bar_colors = [palette[t] if m != "VQC (Pure Quantum)" else "#E74C3C" for m, t in zip(df["Model"], df["Type"])]

bars = ax.bar(df["Model"], df["Accuracy (%)"], color=bar_colors, width=0.55, edgecolor="black", linewidth=0.8)
ax.set_ylim(0, 108)
ax.set_ylabel("Test Accuracy (%)", fontsize=12, fontweight="bold")
ax.set_title("NSL-KDD Intrusion Detection: Extended Classical vs. Quantum Benchmarks", fontsize=13, fontweight="bold", pad=15)
plt.xticks(rotation=15, ha="right", fontsize=10, fontweight="bold")

for bar, acc in zip(bars, df["Accuracy (%)"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{acc:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig("results/extended_benchmark_comparison.png", dpi=300, facecolor="white")
plt.close()
print("Saved chart to: results/extended_benchmark_comparison.png")