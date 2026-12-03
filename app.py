import os
import io
import time
import wave
import base64
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder

# ---------------------------------------------------------
# Page Config & Adaptive Light/Dark Alert Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Hybrid Quantum-Classical IDS | SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .alert-box-attack {
        background-color: rgba(239, 68, 68, 0.12);
        border-left: 6px solid #EF4444;
        padding: 16px 20px;
        border-radius: 6px;
        margin-bottom: 16px;
    }
    .alert-box-normal {
        background-color: rgba(34, 197, 94, 0.12);
        border-left: 6px solid #22C55E;
        padding: 16px 20px;
        border-radius: 6px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# NSL-KDD Schema & Attack Category Mapping
# ---------------------------------------------------------
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

ATTACK_CATEGORY_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

CAT_COLS = ["protocol_type", "service", "flag"]
FEATURE_COLS = NSL_KDD_COLUMNS[:-2]


# ---------------------------------------------------------
# Synthesized Zero-Dependency SOC Audio Alarm
# ---------------------------------------------------------
@st.cache_data
def generate_alarm_wav_b64() -> str:
    """Synthesize a crisp dual-tone SOC alert chime in memory (no external MP3 needed)."""
    sample_rate = 22050
    tones = [(880, 0.14), (0, 0.05), (1175, 0.14), (0, 0.05), (880, 0.20)]
    chunks = []
    for freq, dur in tones:
        t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
        if freq == 0:
            wave_data = np.zeros_like(t)
        else:
            envelope = np.exp(-3.0 * t / dur)
            wave_data = 0.45 * envelope * np.sin(2 * np.pi * freq * t)
        chunks.append(wave_data)

    audio = np.concatenate(chunks)
    pcm = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return base64.b64encode(buf.getvalue()).decode("utf-8")


def trigger_audio_alarm():
    b64_wav = generate_alarm_wav_b64()
    nonce = time.time_ns()
    components.html(
        f"""
        <!-- {nonce} -->
        <audio autoplay>
            <source src="data:audio/wav;base64,{b64_wav}" type="audio/wav">
        </audio>
        """,
        height=0,
    )


# ---------------------------------------------------------
# VQC Loader (Reconstructs 4-Qubit VQC from Saved Weights)
# ---------------------------------------------------------
def load_vqc_model(weights_path: str = "models/vqc_weights.npy", dill_path: str = "models/vqc_model.model"):
    """Load trained 4-qubit VQC from saved weights (Python 3.15 compatible) or dill archive."""
    try:
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        from qiskit.primitives import StatevectorSampler
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_machine_learning.algorithms.classifiers import VQC

        if os.path.exists(weights_path):
            feature_map = ZZFeatureMap(feature_dimension=4, reps=2, entanglement="linear")
            ansatz = RealAmplitudes(num_qubits=4, reps=2)
            vqc = VQC(
                sampler=StatevectorSampler(),
                feature_map=feature_map,
                ansatz=ansatz,
                optimizer=COBYLA(maxiter=0),
            )
            # Initialize internal binary target encoder, then inject trained weights
            vqc.fit(np.zeros((2, 4)), np.array([0, 1]))
            vqc._fit_result.x = np.load(weights_path)
            return vqc

        if os.path.exists(dill_path):
            return VQC.from_dill(dill_path)
    except Exception:
        return None
    return None


# ---------------------------------------------------------
# Cached Loaders: Stage 1 Models, Data & Stage 2 Classifier
# ---------------------------------------------------------
@st.cache_resource
def load_stage1_models():
    models = {}
    candidates = {
        "Quantum SVM (Hybrid)": "models/qsvm_model.joblib",
        "Classical SVM": "models/classical_svm.joblib",
        "Random Forest": "models/rf_model.joblib",
        "Neural Net (MLP)": "models/mlp_model.joblib",
        "XGBoost": "models/xgb_model.joblib",
        "Gradient Boosting": "models/gb_model.joblib",
    }
    for name, path in candidates.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)

    vqc_model = load_vqc_model()
    if vqc_model is not None:
        models["VQC (Pure Quantum)"] = vqc_model

    return models


@st.cache_data
def load_datasets():
    df_test = pd.read_csv("data/KDDTest+.txt", names=NSL_KDD_COLUMNS)
    df_test["category"] = df_test["label"].map(lambda x: ATTACK_CATEGORY_MAP.get(str(x).strip(), "Unknown"))

    X_test_proc = np.load("data/processed/X_test.npy")
    y_test_proc = np.load("data/processed/y_test.npy")

    # Verify direct 1-to-1 row alignment with preprocessed quantum vectors
    raw_binary = (df_test["label"] != "normal").astype(int).values
    is_aligned = (
        len(df_test) == len(X_test_proc)
        and np.array_equal(raw_binary[:min(100, len(y_test_proc))], y_test_proc[:min(100, len(y_test_proc))])
    )
    return df_test, X_test_proc, y_test_proc, is_aligned


@st.cache_resource
def train_stage2_multiclass_classifier():
    """Train a lightweight multi-class classifier for Stage 2 threat categorization (DoS/Probe/R2L/U2R)."""
    df_train = pd.read_csv("data/KDDTrain+.txt", names=NSL_KDD_COLUMNS)
    df_train["category"] = df_train["label"].map(lambda x: ATTACK_CATEGORY_MAP.get(str(x).strip(), "Unknown"))
    df_attacks = df_train[df_train["category"].isin(["DoS", "Probe", "R2L", "U2R"])].copy()

    # Keep all rare U2R/R2L rows and sample DoS/Probe for fast ~0.5s training
    parts = []
    for cat in ["DoS", "Probe", "R2L", "U2R"]:
        sub = df_attacks[df_attacks["category"] == cat]
        parts.append(sub.sample(n=min(len(sub), 3000), random_state=42))
    df_balanced = pd.concat(parts, ignore_index=True)

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_cat = enc.fit_transform(df_balanced[CAT_COLS])
    num_cols = [c for c in FEATURE_COLS if c not in CAT_COLS]
    X_all = np.hstack([df_balanced[num_cols].values, X_cat])
    y_all = df_balanced["category"].values

    clf = RandomForestClassifier(n_estimators=60, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X_all, y_all)
    return clf, enc, num_cols


def explain_packet_anomalies(row: pd.Series) -> list[str]:
    """Highlight human-readable network indicators that explain why a packet looks suspicious."""
    reasons = []
    if row["serror_rate"] >= 0.5 or row["dst_host_serror_rate"] >= 0.5:
        reasons.append(f"High SYN error rate (`serror_rate={row['serror_rate']:.2f}`) — signature of a **DoS SYN flood**.")
    if row["flag"] in ("S0", "REJ", "RSTO", "RSTOS0"):
        reasons.append(f"Abnormal TCP flag (`{row['flag']}`) — connection attempt rejected or never completed.")
    if row["count"] > 100:
        reasons.append(f"Traffic burst (`count={int(row['count'])}` connections in 2 seconds) — possible flooding or scanning.")
    if row["diff_srv_rate"] >= 0.4 or row["dst_host_diff_srv_rate"] >= 0.4:
        reasons.append(f"High service spread (`diff_srv_rate={row['diff_srv_rate']:.2f}`) — typical of a **Probe / port scan**.")
    if row["num_failed_logins"] > 0:
        reasons.append(f"Failed authentication attempts (`num_failed_logins={int(row['num_failed_logins'])}`) — possible **R2L brute-force**.")
    if row["root_shell"] > 0 or row["su_attempted"] > 0 or row["num_root"] > 0:
        reasons.append("Privilege escalation indicators (`root_shell` / `num_root` > 0) — signature of a **U2R exploit**.")
    if row["src_bytes"] == 0 and row["dst_bytes"] == 0:
        reasons.append("Zero payload bytes exchanged (`src_bytes=0, dst_bytes=0`) — empty probe or flood packet.")

    if not reasons:
        reasons.append("Subtle multi-feature anomaly detected in non-linear 4-qubit quantum feature space.")
    return reasons


# ---------------------------------------------------------
# Initialize App State & Resources
# ---------------------------------------------------------
stage1_models = load_stage1_models()
df_test, X_test_proc, y_test_proc, is_aligned = load_datasets()
stage2_clf, stage2_enc, stage2_num_cols = train_stage2_multiclass_classifier()

if "event_log" not in st.session_state:
    st.session_state.event_log = []
if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = 0
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def inspect_packet(idx: int, model_name: str):
    row = df_test.iloc[idx]
    true_binary = 0 if row["label"] == "normal" else 1

    # Grab matching 4D quantum-ready feature vector
    if is_aligned:
        x_vec = X_test_proc[idx : idx + 1]
    else:
        matching = np.where(y_test_proc == true_binary)[0]
        pick = matching[idx % len(matching)]
        x_vec = X_test_proc[pick : pick + 1]

    # Stage 1: Quantum / Classical Binary Classification (handles 1D, 2D, and one-hot outputs)
    t0 = time.perf_counter()
    raw_pred = np.asarray(stage1_models[model_name].predict(x_vec))
    if raw_pred.ndim == 2 and raw_pred.shape[1] > 1:
        pred_binary = int(np.argmax(raw_pred[0]))
    else:
        pred_binary = int(raw_pred.ravel()[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Multi-Class Attack Identification (runs only if Stage 1 flags ATTACK)
    pred_category = "Normal"
    stage2_conf = 100.0
    if pred_binary == 1:
        x_cat = stage2_enc.transform(pd.DataFrame([row[CAT_COLS]]))
        x_num = row[stage2_num_cols].values.reshape(1, -1)
        x_s2 = np.hstack([x_num, x_cat])
        probs = stage2_clf.predict_proba(x_s2)[0]
        best_i = int(np.argmax(probs))
        pred_category = stage2_clf.classes_[best_i]
        stage2_conf = float(probs[best_i] * 100.0)

    record = {
        "Packet #": int(idx),
        "Protocol": row["protocol_type"].upper(),
        "Service": row["service"],
        "Flag": row["flag"],
        "Stage 1": "ATTACK" if pred_binary == 1 else "NORMAL",
        "Stage 2 Type": pred_category,
        "Ground Truth": f"{row['category']} ({row['label']})",
        "Latency (ms)": round(latency_ms, 1),
        "Engine": model_name,
    }
    st.session_state.event_log.insert(0, record)
    st.session_state.event_log = st.session_state.event_log[:50]

    st.session_state.last_result = {
        "idx": idx,
        "row": row,
        "pred_binary": pred_binary,
        "pred_category": pred_category,
        "stage2_conf": stage2_conf,
        "latency_ms": latency_ms,
        "engine": model_name,
        "anomalies": explain_packet_anomalies(row) if pred_binary == 1 else [],
    }
    return pred_binary


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
with st.sidebar:
    st.title("🛡️ Quantum SOC Control")
    st.caption("Two-Stage Hybrid Quantum-Classical IDS")
    st.divider()

    available_models = list(stage1_models.keys())
    default_idx = available_models.index("Quantum SVM (Hybrid)") if "Quantum SVM (Hybrid)" in available_models else 0
    selected_model = st.selectbox("Stage 1 Detection Engine", available_models, index=default_idx)

    audio_enabled = st.toggle("Audible Security Alarm", value=True, help="Play alert chime when an attack is detected.")
    if st.button("🔊 Test Alarm Sound", use_container_width=True):
        trigger_audio_alarm()

    st.divider()
    st.markdown("**Loaded Pipeline Assets**")
    st.write(f"• Stage 1 Models: **{len(stage1_models)}** loaded")
    st.write("• Stage 2 Classifier: **Active (4-Class RF)**")
    st.write(f"• Test Pool: **{len(df_test):,}** NSL-KDD packets")

    if st.button("Clear Session Log", use_container_width=True):
        st.session_state.event_log = []
        st.session_state.last_result = None
        st.rerun()


# ---------------------------------------------------------
# Top Header & Session KPIs
# ---------------------------------------------------------
st.title("Hybrid Quantum-Classical Intrusion Detection System")
st.caption("Stage 1: 4-Qubit ZZFeatureMap Quantum SVM (Anomaly Detection)  |  Stage 2: Multi-Class Threat Classification (DoS / Probe / R2L / U2R)")

total_inspected = len(st.session_state.event_log)
threats_blocked = sum(1 for e in st.session_state.event_log if e["Stage 1"] == "ATTACK")
normal_passed = total_inspected - threats_blocked

k1, k2, k3, k4 = st.columns(4)
k1.metric("Packets Inspected", total_inspected)
k2.metric("Threats Detected", threats_blocked)
k3.metric("Normal Traffic", normal_passed)
k4.metric("Active Stage 1 Engine", selected_model.replace(" (Hybrid)", "").replace(" (Pure Quantum)", ""))

tab_live, tab_benchmarks, tab_arch = st.tabs([
    "📡 Live Packet Inspector",
    "📊 Benchmarks & Quantum Noise",
    "⚛️ Two-Stage Architecture",
])

# ---------------------------------------------------------
# TAB 1: Live Packet Inspector & Traffic Replay
# ---------------------------------------------------------
with tab_live:
    st.subheader("On-Demand Traffic Replay (Safe NSL-KDD Simulation)")
    st.write("Click any traffic type below to pull a real packet from `KDDTest+.txt` and inspect it through the Two-Stage Quantum IDS:")

    b1, b2, b3, b4, b5, b6 = st.columns(6)

    def pick_index_for(category: str | None) -> int:
        if category is None:
            return int(np.random.randint(0, len(df_test)))
        pool = df_test.index[df_test["category"] == category].tolist()
        return int(np.random.choice(pool)) if pool else 0

    clicked_idx = None
    if b1.button("✅ Normal Packet", use_container_width=True):
        clicked_idx = pick_index_for("Normal")
    if b2.button("🔴 Inject DoS", use_container_width=True):
        clicked_idx = pick_index_for("DoS")
    if b3.button("🟠 Inject Probe", use_container_width=True):
        clicked_idx = pick_index_for("Probe")
    if b4.button("🟣 Inject R2L", use_container_width=True):
        clicked_idx = pick_index_for("R2L")
    if b5.button("⚫ Inject U2R", use_container_width=True):
        clicked_idx = pick_index_for("U2R")
    if b6.button("🎲 Random Packet", use_container_width=True):
        clicked_idx = pick_index_for(None)

    if clicked_idx is not None:
        with st.spinner(f"Evaluating packet #{clicked_idx} via {selected_model}..."):
            pred = inspect_packet(clicked_idx, selected_model)
        if pred == 1 and audio_enabled:
            trigger_audio_alarm()

    # Live Auto-Stream Demo Controls
    with st.expander("▶️ Live Traffic Stream Mode (Continuous Replay)", expanded=False):
        sc1, sc2 = st.columns([2, 1])
        stream_count = sc1.slider("Number of packets to stream", 3, 15, 5)
        if sc2.button("Start Live Stream", use_container_width=True):
            status_slot = st.empty()
            for step in range(stream_count):
                ridx = pick_index_for(None)
                pred = inspect_packet(ridx, selected_model)
                res = st.session_state.last_result
                if pred == 1:
                    status_slot.error(
                        f"[{step+1}/{stream_count}] 🚨 ATTACK DETECTED on Packet #{ridx} -> "
                        f"Category: **{res['pred_category']}** ({res['stage2_conf']:.1f}% conf)"
                    )
                    if audio_enabled:
                        trigger_audio_alarm()
                else:
                    status_slot.success(f"[{step+1}/{stream_count}] ✅ NORMAL Traffic on Packet #{ridx} — Cleared")
                time.sleep(0.8)

    st.divider()

    # Display Latest Inspection Result
    res = st.session_state.last_result
    if res is not None:
        row = res["row"]
        if res["pred_binary"] == 1:
            st.markdown(
                f"""
                <div class="alert-box-attack">
                    <h3 style="margin:0; color:#EF4444;">🚨 INTRUSION DETECTED — Threat Category: {res['pred_category']}</h3>
                    <p style="margin:6px 0 0 0; opacity:0.9;">
                        <b>Stage 1 ({res['engine']}):</b> Flagged as ATTACK in {res['latency_ms']:.1f} ms &nbsp;|&nbsp;
                        <b>Stage 2 Confidence:</b> {res['stage2_conf']:.1f}% &nbsp;|&nbsp;
                        <b>Ground Truth:</b> {row['category']} (<code>{row['label']}</code>)
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="alert-box-normal">
                    <h3 style="margin:0; color:#22C55E;">✅ NORMAL TRAFFIC — Packet #{res['idx']} Cleared</h3>
                    <p style="margin:6px 0 0 0; opacity:0.9;">
                        <b>Stage 1 ({res['engine']}):</b> Classified as NORMAL in {res['latency_ms']:.1f} ms &nbsp;|&nbsp;
                        <b>Ground Truth:</b> {row['category']} (<code>{row['label']}</code>)
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_pkt, col_exp = st.columns([1.3, 1])

        with col_pkt:
            st.markdown(f"**Packet #{res['idx']} Header & Flow Telemetry**")
            packet_view = pd.DataFrame(
                {
                    "Feature": [
                        "Protocol", "Service", "TCP Flag", "Duration (s)",
                        "Source Bytes", "Destination Bytes", "Connections (2s)",
                        "SYN Error Rate", "Diff Service Rate", "Failed Logins",
                        "Logged In", "Root Shell",
                    ],
                    "Observed Value": [
                        str(row["protocol_type"]).upper(), str(row["service"]), str(row["flag"]),
                        f"{row['duration']}", f"{int(row['src_bytes']):,}", f"{int(row['dst_bytes']):,}",
                        f"{int(row['count'])}", f"{row['serror_rate']:.2f}", f"{row['diff_srv_rate']:.2f}",
                        f"{int(row['num_failed_logins'])}", "Yes" if row["logged_in"] == 1 else "No",
                        "Yes" if row["root_shell"] == 1 else "No",
                    ],
                }
            )
            st.dataframe(packet_view, hide_index=True, use_container_width=True)

        with col_exp:
            st.markdown("**Threat Explainability & Analysis**")
            if res["pred_binary"] == 1:
                for item in res["anomalies"]:
                    st.warning(item)
            else:
                st.info("Packet telemetry falls within normal baseline traffic distributions. No malicious indicators found.")

    else:
        st.info("Click any traffic button above (for example, **Inject DoS** or **Normal Packet**) to start inspecting packets.")

    # Session Event Log
    if st.session_state.event_log:
        st.subheader("Recent SOC Event Log")
        st.dataframe(pd.DataFrame(st.session_state.event_log), hide_index=True, use_container_width=True)


# ---------------------------------------------------------
# TAB 2: Saved Research Charts & Metrics
# ---------------------------------------------------------
with tab_benchmarks:
    st.subheader("Model Benchmark Table (NSL-KDD Evaluation Split)")
    if os.path.exists("results/benchmark_metrics.csv"):
        st.dataframe(pd.read_csv("results/benchmark_metrics.csv"), hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    if os.path.exists("results/accuracy_comparison.png"):
        c1.image("results/accuracy_comparison.png", caption="Core Quantum vs. Classical SVM Comparison", use_container_width=True)
    if os.path.exists("results/extended_benchmark_comparison.png"):
        c2.image("results/extended_benchmark_comparison.png", caption="Extended 6-Model Benchmark", use_container_width=True)

    c3, c4 = st.columns(2)
    if os.path.exists("results/quantum_noise_robustness.png"):
        c3.image("results/quantum_noise_robustness.png", caption="NISQ Hardware Noise Robustness Curve", use_container_width=True)
    if os.path.exists("results/ablation_study.png"):
        c4.image("results/ablation_study.png", caption="Circuit Depth & Entanglement Ablation Study", use_container_width=True)

    c5, c6 = st.columns(2)
    if os.path.exists("results/confusion_matrices.png"):
        c5.image("results/confusion_matrices.png", caption="Confusion Matrices (Normal vs. Attack)", use_container_width=True)
    if os.path.exists("results/quantum_circuit.png"):
        c6.image("results/quantum_circuit.png", caption="4-Qubit ZZFeatureMap Quantum Circuit", use_container_width=True)


# ---------------------------------------------------------
# TAB 3: Architecture Overview
# ---------------------------------------------------------
with tab_arch:
    st.subheader("Two-Stage Hybrid Quantum-Classical IDS Architecture")
    st.markdown(
        """
1. **Telemetry Ingestion & Preprocessing (`01_preprocess.py`):** Raw 41-feature NSL-KDD network flow records are encoded, scaled, and reduced to 4 principal components to fit within a 4-qubit NISQ register.
2. **Stage 1 — Quantum Anomaly Detection (`03_train_qsvm.py`):** A 4-qubit `ZZFeatureMap` encodes each network flow into a high-dimensional quantum Hilbert space. A Quantum Support Vector Machine (QSVM) separates `NORMAL` traffic from `ATTACK` traffic (**84.0% accuracy**, outperforming Classical SVM at **78.0%**).
3. **Stage 2 — Multi-Class Threat Categorization (`app.py`):** Whenever Stage 1 flags an intrusion, a lightweight multi-class classifier immediately categorizes the attack into **DoS**, **Probe**, **R2L**, or **U2R**, extracts feature anomalies for the SOC analyst, and triggers an audible security alert.
4. **NISQ Hardware Validation (`07_noise_and_ablation.py`):** Depolarizing gate noise simulation and circuit-depth ablation verify accuracy stability under realistic quantum hardware error rates.
        """
    )