import os
import json
import time
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_machine_learning.algorithms.classifiers import VQC

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
algorithm_globals.random_seed = 42

# 1. Load preprocessed NSL-KDD quantum subset
X_train = np.load("data/processed/X_train.npy")[:200]
y_train = np.load("data/processed/y_train.npy")[:200]
X_test = np.load("data/processed/X_test.npy")[:50]
y_test = np.load("data/processed/y_test.npy")[:50]

# 2. Build 4-Qubit Feature Map & Parameterized Ansatz
num_qubits = X_train.shape[1]
feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=2, entanglement="linear")
ansatz = RealAmplitudes(num_qubits=num_qubits, reps=2)
optimizer = COBYLA(maxiter=100)
sampler = StatevectorSampler()

vqc = VQC(
    sampler=sampler,
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer,
)

# 3. Train VQC
print("Training 4-Qubit Variational Quantum Classifier (VQC)...")
start_time = time.time()
vqc.fit(X_train, y_train)
train_time = time.time() - start_time

# 4. Evaluate on 50 test samples (matching 03_train_qsvm.py output format)
y_pred = vqc.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100
cm = confusion_matrix(y_test, y_pred)

print(f"Training Time: {train_time:.4f} seconds")
print(f"Test Accuracy: {acc:.2f}%\n")
print("Confusion Matrix (Normal=0, Attack=1):")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"], zero_division=0))

# 5. Save model/weights (Python 3.15 compatible) and auto-sync JSON metrics
try:
    vqc.save("models/vqc_model.model")
    print("Saved VQC model to models/vqc_model.model")
except AttributeError:
    np.save("models/vqc_weights.npy", vqc.weights)
    print("Saved VQC weights to models/vqc_weights.npy")

vqc_metrics = {
    "accuracy": round(acc, 2),
    "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    "recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    "f1_score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    "confusion_matrix": cm.tolist(),
    "train_time": round(train_time, 4),
}

with open("results/vqc_metrics.json", "w") as f:
    json.dump(vqc_metrics, f, indent=4)

print("Auto-saved live VQC metrics to results/vqc_metrics.json")