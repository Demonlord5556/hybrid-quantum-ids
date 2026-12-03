import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# NSL-KDD standard 41 features + label + difficulty_level
COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

def load_and_preprocess(n_qubits=4, train_samples=1000, test_samples=300):
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("Loading raw datasets...")
    train_df = pd.read_csv("data/KDDTrain+.txt", names=COLUMNS)
    test_df = pd.read_csv("data/KDDTest+.txt", names=COLUMNS)

    # Drop difficulty score
    train_df.drop(columns=['difficulty'], inplace=True)
    test_df.drop(columns=['difficulty'], inplace=True)

    # Binary target: 0 = normal, 1 = attack
    y_train_full = (train_df['label'] != 'normal').astype(int).values
    y_test_full = (test_df['label'] != 'normal').astype(int).values

    X_train_raw = train_df.drop(columns=['label'])
    X_test_raw = test_df.drop(columns=['label'])

    cat_cols = ['protocol_type', 'service', 'flag']
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    print("Encoding and scaling features...")
    # One-hot encode categoricals + scale numericals to [0, pi]
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
            ('num', MinMaxScaler(feature_range=(0, np.pi)), num_cols)
        ]
    )

    X_train_enc = preprocessor.fit_transform(X_train_raw)
    X_test_enc = preprocessor.transform(X_test_raw)

    print(f"Compressing down to {n_qubits} features using PCA...")
    # Reduce to n_qubits dimensions and rescale to [0, pi] for ZZFeatureMap
    pca = PCA(n_components=n_qubits, random_state=42)
    X_train_pca = pca.fit_transform(X_train_enc)
    X_test_pca = pca.transform(X_test_enc)

    final_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train_scaled = final_scaler.fit_transform(X_train_pca)
    X_test_scaled = final_scaler.transform(X_test_pca)

    print("Extracting balanced sub-samples for quantum simulation...")
    # Stratified subsampling for fast local QML simulation
    X_train_sub, _, y_train_sub, _ = train_test_split(
        X_train_scaled, y_train_full, train_size=train_samples,
        stratify=y_train_full, random_state=42
    )
    X_test_sub, _, y_test_sub, _ = train_test_split(
        X_test_scaled, y_test_full, train_size=test_samples,
        stratify=y_test_full, random_state=42
    )

    # Save arrays and transformers
    np.save("data/processed/X_train.npy", X_train_sub)
    np.save("data/processed/y_train.npy", y_train_sub)
    np.save("data/processed/X_test.npy", X_test_sub)
    np.save("data/processed/y_test.npy", y_test_sub)
    joblib.dump((preprocessor, pca, final_scaler), "models/preprocessing_pipeline.joblib")

    print(f"Success! Train shape: {X_train_sub.shape}, Test shape: {X_test_sub.shape}")
    print(f"PCA Explained Variance Ratio: {pca.explained_variance_ratio_.sum():.2%}")

if __name__ == "__main__":
    load_and_preprocess(n_qubits=4, train_samples=1000, test_samples=300)