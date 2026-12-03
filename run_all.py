import subprocess
import sys

scripts = [
    "02_train_classical.py",
    "03_train_qsvm.py",
    "04_train_vqc.py",
    "05_visualize_results.py",
    "06_classical_benchmarks.py",
]

for script in scripts:
    print(f"\n{'=' * 55}\nRunning {script}...\n{'=' * 55}")
    subprocess.run([sys.executable, script], check=True)

print("\nAll models trained and all charts/CSVs in 'results/' are automatically updated!")