import time
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# 1. Load a subset of the data for faster quantum simulation
X_train = np.load("data/processed/X_train.npy")[:200]
y_train = np.load("data/processed/y_train.npy")[:200]
X_test = np.load("data/processed/X_test.npy")[:50]
y_test = np.load("data/processed/y_test.npy")[:50]

print(f"Loaded Subset - Train: {X_train.shape}, Test: {X_test.shape}")
print("Setting up Quantum Feature Map and Kernel...")

# 2. Set up the Quantum Kernel
# We have 4 PCA features, so we need 4 qubits
feature_map = ZZFeatureMap(feature_dimension=4, reps=2, entanglement='linear')
qkernel = FidelityQuantumKernel(feature_map=feature_map)

# 3. Train the QSVM
print("Training Quantum SVM... (This simulates a quantum computer and will take a few minutes. Please wait!)")
start = time.time()
# We pass our custom quantum kernel into the classical Scikit-Learn SVM
qsvm = SVC(kernel=qkernel.evaluate)
qsvm.fit(X_train, y_train)
train_time = time.time() - start

# 4. Evaluate the Model
print("Evaluating model...")
y_pred = qsvm.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\n--- Quantum SVM Results ---")
print(f"Training Time: {train_time:.4f} seconds")
print(f"Test Accuracy: {acc:.2%}")
print("\nConfusion Matrix (Normal=0, Attack=1):")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))

# 5. Save the model
joblib.dump(qsvm, "models/qsvm_model.joblib")
print("Saved QSVM model to models/qsvm_model.joblib")