import qiskit
import qiskit_aer
import qiskit_machine_learning
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
import numpy as np

print("Qiskit version:", qiskit.__version__)
print("Qiskit ML version:", qiskit_machine_learning.__version__)

# Quick 2-qubit quantum kernel test
fmap = ZZFeatureMap(feature_dimension=2, reps=1)
qkernel = FidelityQuantumKernel(feature_map=fmap)
sample_data = np.array([[0.5, 1.2], [2.1, 0.3]])
matrix = qkernel.evaluate(x_vec=sample_data)

print("Quantum Kernel Matrix:\n", matrix)
print("Setup successful!")