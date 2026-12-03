import time
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Load the preprocessed data
X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

print(f"Loaded Train: {X_train.shape}, Test: {X_test.shape}")
print("Training Classical SVM Baseline...")

# 2. Train the SVM
start = time.time()
clf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
clf.fit(X_train, y_train)
train_time = time.time() - start

# 3. Evaluate the Model
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\n--- Classical SVM Results ---")
print(f"Training Time: {train_time:.4f} seconds")
print(f"Test Accuracy: {acc:.2%}")
print("\nConfusion Matrix (Normal=0, Attack=1):")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))

# 4. Save the model
joblib.dump(clf, "models/classical_svm.joblib")
print("Saved baseline model to models/classical_svm.joblib")