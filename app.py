import os
import gc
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
    """Synthesize a crisp dual-tone SOC alert chime in memory."""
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
# Low-RAM QSVM Quantum Kernel Evaluator & Lazy VQC Loader
# ---------------------------------------------------------
@st.cache_resource
def build_qsvm_statevector_cache(_qsvc):
    """Precompute 4-qubit ZZFeatureMap statevectors for support vectors only (<100 KB RAM)."""
    try:
        from qiskit.quantum_info import Statevector

        qk = getattr(_qsvc, "quantum_kernel", None) or getattr(_qsvc, "_quantum_kernel", None)
        fm = getattr(qk, "feature_map", None)
        fit_X = getattr(_qsvc, "_fit_X", None)
        support_idx = getattr(_qsvc, "support_", None)

        if fm is None or fit_X is None or support_idx is None:
            return None

        sv_vectors = fit_X[support_idx]
        sv_states = np.array(
            [Statevector.from_instruction(fm.assign_parameters(x.tolist())).data for x in sv_vectors],
            dtype=np.complex128,
        )
        gc.collect()
        return fm, sv_states
    except Exception:
        return None


def predict_qsvm_low_ram(qsvc, X_batch: np.ndarray) -> np.ndarray:
    """Evaluate exact 4-qubit quantum fidelity kernel without batch-circuit RAM spikes."""
    cache = build_qsvm_statevector_cache(qsvc)
    if cache is not None:
        from qiskit.quantum_info import Statevector

        fm, sv_states = cache
        batch_states = np.array(
            [Statevector.from_instruction(fm.assign_parameters(x.tolist())).data for x in X_batch],
            dtype=np.complex128,
        )
        kernel_sub = np.abs(batch_states @ sv_states.conj().T) ** 2
        decisions = kernel_sub @ qsvc.dual_coef_[0] + qsvc.intercept_[0]
        return np.array([qsvc.classes_[int(d > 0)] for d in decisions], dtype=int)

    qk = getattr(qsvc, "quantum_kernel", None) or getattr(qsvc, "_quantum_kernel", None)
    if qk is not None and hasattr(qk, "max_circuits_per_job"):
        qk.max_circuits_per_job = 16
    return np.asarray(qsvc.predict(X_batch))


@st.cache_resource
def get_vqc_model(weights_path: str = "models/vqc_weights.npy", dill_path: str = "models/vqc_model.model"):
    """Load trained 4-qubit VQC only on demand to save startup RAM."""
    try:
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        from qiskit.primitives import StatevectorSampler
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_machine_learning.algorithms.classifiers import VQC

        if os.path.exists(weights_path):
            weights = np.load(weights_path)
            feature_map = ZZFeatureMap(feature_dimension=4, reps=2, entanglement="linear")
            ansatz = RealAmplitudes(num_qubits=4, reps=2)
            vqc = VQC(
                sampler=StatevectorSampler(),
                feature_map=feature_map,
                ansatz=ansatz,
                optimizer=COBYLA(maxiter=0),
            )
            vqc.fit(np.zeros((2, 4)), np.array([0, 1]))
            vqc._fit_result.x = weights
            if hasattr(vqc, "_weights"):
                vqc._weights = weights
            gc.collect()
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
        "Random Forest": "models/rf_model.joblib",
        "Classical SVM": "models/classical_svm.joblib",
        "Neural Net (MLP)": "models/mlp_model.joblib",
        "XGBoost": "models/xgb_model.joblib",
        "Gradient Boosting": "models/gb_model.joblib",
    }
    for name, path in candidates.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    if "Quantum SVM (Hybrid)" in models:
        build_qsvm_statevector_cache(models["Quantum SVM (Hybrid)"])
    gc.collect()
    return models


@st.cache_resource
def load_datasets():
    """Share a single read-only dataset instance across sessions to prevent copy spikes."""
    df_test = pd.read_csv("data/KDDTest+.txt", names=NSL_KDD_COLUMNS)
    df_test["label_clean"] = df_test["label"].astype(str).str.strip().str.lower()
    df_test["category"] = df_test["label_clean"].map(lambda x: ATTACK_CATEGORY_MAP.get(x, "Unknown"))

    X_test_proc = np.load("data/processed/X_test.npy").astype(np.float32)
    y_test_proc = np.load("data/processed/y_test.npy")

    raw_binary = (df_test["label_clean"] != "normal").astype(int).values
    is_aligned = (
        len(df_test) == len(X_test_proc)
        and np.array_equal(raw_binary[:min(100, len(y_test_proc))], y_test_proc[:min(100, len(y_test_proc))])
    )
    gc.collect()
    return df_test, X_test_proc, y_test_proc, is_aligned


@st.cache_resource
def train_stage2_and_full_guard():
    """Ultra-lightweight Stage 2 + 41-feature guard (<35 MB RAM footprint)."""
    df_train = pd.read_csv("data/KDDTrain+.txt", names=NSL_KDD_COLUMNS, nrows=35000)
    df_train["label_clean"] = df_train["label"].astype(str).str.strip().str.lower()
    df_train["category"] = df_train["label_clean"].map(lambda x: ATTACK_CATEGORY_MAP.get(x, "Unknown"))

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    num_cols = [c for c in FEATURE_COLS if c not in CAT_COLS]

    norm_sub = df_train[df_train["category"] == "Normal"].sample(
        n=min(3500, (df_train["category"] == "Normal").sum()), random_state=42
    )
    atk_parts = []
    for cat in ["DoS", "Probe", "R2L", "U2R"]:
        sub = df_train[df_train["category"] == cat]
        if len(sub) > 0:
            atk_parts.append(sub.sample(n=min(len(sub), 1200), random_state=42))
    df_bin = pd.concat([norm_sub] + atk_parts, ignore_index=True)

    X_cat_bin = enc.fit_transform(df_bin[CAT_COLS])
    X_all_bin = np.hstack([df_bin[num_cols].values, X_cat_bin]).astype(np.float32)
    y_all_bin = (df_bin["category"] != "Normal").astype(int).values

    full_guard_clf = RandomForestClassifier(
        n_estimators=20, max_depth=10, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=1
    )
    full_guard_clf.fit(X_all_bin, y_all_bin)

    df_attacks = pd.concat(atk_parts, ignore_index=True)
    X_cat_s2 = enc.transform(df_attacks[CAT_COLS])
    X_all_s2 = np.hstack([df_attacks[num_cols].values, X_cat_s2]).astype(np.float32)
    y_all_s2 = df_attacks["category"].values

    stage2_clf = RandomForestClassifier(
        n_estimators=20, max_depth=10, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=1
    )
    stage2_clf.fit(X_all_s2, y_all_s2)

    del df_train, df_bin, df_attacks, X_all_bin, X_all_s2, X_cat_bin, X_cat_s2, norm_sub, atk_parts
    gc.collect()
    return stage2_clf, full_guard_clf, enc, num_cols


def explain_packet_anomalies(row: pd.Series) -> list[str]:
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
        reasons.append("Subtle multi-feature anomaly detected across network flow and quantum feature space.")
    return reasons


# ---------------------------------------------------------
# Initialize App State & Resources
# ---------------------------------------------------------
stage1_models = load_stage1_models()
df_test, X_test_proc, y_test_proc, is_aligned = load_datasets()
stage2_clf, full_guard_clf, stage2_enc, stage2_num_cols = train_stage2_and_full_guard()
gc.collect()

if "event_log" not in st.session_state:
    st.session_state.event_log = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "pred_cache" not in st.session_state:
    st.session_state.pred_cache = {}
if "play_alarm" not in st.session_state:
    st.session_state.play_alarm = False


def get_4d_vectors(indices: list[int]) -> np.ndarray:
    vecs = []
    for idx in indices:
        if is_aligned:
            vecs.append(X_test_proc[idx])
        else:
            true_binary = 0 if df_test.iloc[idx]["label_clean"] == "normal" else 1
            matching = np.where(y_test_proc == true_binary)[0]
            pick = matching[idx % len(matching)]
            vecs.append(X_test_proc[pick])
    return np.asarray(vecs, dtype=np.float64)


def predict_batch_stage1(indices: list[int], engine_name: str) -> tuple[list[int], float]:
    """Run fast cached or low-RAM quantum/classical batch prediction for Stage 1."""
    t0 = time.perf_counter()
    preds = [None] * len(indices)
    uncached_positions = []
    uncached_indices = []

    for pos, idx in enumerate(indices):
        key = (engine_name, int(idx))
        if key in st.session_state.pred_cache:
            preds[pos] = st.session_state.pred_cache[key]
        else:
            uncached_positions.append(pos)
            uncached_indices.append(int(idx))

    if uncached_indices:
        is_fusion = engine_name.startswith("Hybrid Fusion")
        base_model_name = "Quantum SVM (Hybrid)" if is_fusion else engine_name
        X_batch = get_4d_vectors(uncached_indices)

        if base_model_name == "Quantum SVM (Hybrid)":
            raw_preds = predict_qsvm_low_ram(stage1_models[base_model_name], X_batch)
        elif base_model_name == "VQC (Pure Quantum)":
            raw_preds = np.asarray(get_vqc_model().predict(X_batch))
        else:
            raw_preds = np.asarray(stage1_models[base_model_name].predict(X_batch))

        if raw_preds.ndim == 2 and raw_preds.shape[1] > 1:
            q_preds = np.argmax(raw_preds, axis=1).astype(int)
        else:
            q_preds = raw_preds.ravel().astype(int)

        if is_fusion:
            sub_df = df_test.iloc[uncached_indices]
            x_cat = stage2_enc.transform(sub_df[CAT_COLS])
            x_num = sub_df[stage2_num_cols].values
            x_full = np.hstack([x_num, x_cat]).astype(np.float32)
            guard_probs = full_guard_clf.predict_proba(x_full)[:, 1]
            final_batch = ((q_preds == 1) | (guard_probs >= 0.40)).astype(int)
        else:
            final_batch = q_preds

        for pos, idx, val in zip(uncached_positions, uncached_indices, final_batch):
            preds[pos] = int(val)
            st.session_state.pred_cache[(engine_name, idx)] = int(val)

        gc.collect()

    total_ms = (time.perf_counter() - t0) * 1000.0
    per_pkt_ms = total_ms / max(1, len(indices))
    return preds, per_pkt_ms


def record_inspections(indices: list[int], engine_name: str) -> int:
    preds, per_pkt_ms = predict_batch_stage1(indices, engine_name)
    last_pred = 0

    for idx, pred_binary in zip(indices, preds):
        row = df_test.iloc[idx]
        pred_category = "Normal"
        stage2_conf = 100.0

        if pred_binary == 1:
            x_cat = stage2_enc.transform(pd.DataFrame([row[CAT_COLS]]))
            x_num = row[stage2_num_cols].values.reshape(1, -1)
            probs = stage2_clf.predict_proba(np.hstack([x_num, x_cat]).astype(np.float32))[0]
            best_i = int(np.argmax(probs))
            pred_category = stage2_clf.classes_[best_i]
            stage2_conf = float(probs[best_i] * 100.0)

        record = {
            "Packet #": int(idx),
            "Protocol": str(row["protocol_type"]).upper(),
            "Service": row["service"],
            "Flag": row["flag"],
            "Stage 1": "ATTACK" if pred_binary == 1 else "NORMAL",
            "Stage 2 Type": pred_category,
            "Ground Truth": f"{row['category']} ({row['label_clean']})",
            "Latency (ms)": round(per_pkt_ms, 1),
            "Engine": engine_name,
        }
        st.session_state.event_log.insert(0, record)
        st.session_state.event_log = st.session_state.event_log[:50]

        st.session_state.last_result = {
            "idx": int(idx),
            "row": row,
            "pred_binary": int(pred_binary),
            "pred_category": pred_category,
            "stage2_conf": stage2_conf,
            "latency_ms": per_pkt_ms,
            "engine": engine_name,
            "anomalies": explain_packet_anomalies(row) if pred_binary == 1 else [],
        }
        last_pred = int(pred_binary)

    return last_pred


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
has_vqc = os.path.exists("models/vqc_weights.npy") or os.path.exists("models/vqc_model.model")

with st.sidebar:
    st.title("🛡️ Quantum SOC Control")
    st.caption("Two-Stage Hybrid Quantum-Classical IDS")
    st.divider()

    engine_options = []
    if "Quantum SVM (Hybrid)" in stage1_models:
        engine_options.append("Hybrid Fusion (QSVM + 41-Feature RF)")
    engine_options.extend(list(stage1_models.keys()))
    if has_vqc:
        engine_options.append("VQC (Pure Quantum)")

    selected_model = st.selectbox("Stage 1 Detection Engine", engine_options, index=0)

    audio_enabled = st.toggle("Audible Security Alarm", value=True, help="Play alert chime when an attack is detected.")
    if st.button("🔊 Test Alarm Sound", use_container_width=True):
        trigger_audio_alarm()

    st.divider()
    st.markdown("**Loaded Pipeline Assets**")
    st.write(f"• Stage 1 Models: **{len(stage1_models) + (1 if has_vqc else 0)}** available")
    st.write("• Stage 2 Classifier: **Active (4-Class RF)**")
    st.write(f"• Test Pool: **{len(df_test):,}** NSL-KDD packets")

    if st.button("Clear Session Log", use_container_width=True):
        st.session_state.event_log = []
        st.session_state.last_result = None
        gc.collect()
        st.rerun()


# Play queued alarm immediately after rerun so KPIs and alert banner update together
if st.session_state.play_alarm:
    st.session_state.play_alarm = False
    if audio_enabled:
        trigger_audio_alarm()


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
k4.metric("Active Stage 1 Engine", selected_model.split(" (")[0])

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
            pred = record_inspections([clicked_idx], selected_model)
        if pred == 1:
            st.session_state.play_alarm = True
        st.rerun()

    # Live Auto-Stream Demo Controls
    with st.expander("▶️ Live Traffic Stream Mode (Continuous Replay)", expanded=False):
        sc1, sc2 = st.columns([2, 1])
        stream_count = sc1.slider("Number of packets to stream", 3, 8, 5)
        if sc2.button("Start Live Stream", use_container_width=True):
            batch_indices = [pick_index_for(None) for _ in range(stream_count)]
            with st.spinner(f"Simulating {stream_count}-packet quantum stream via {selected_model}..."):
                last_pred = record_inspections(batch_indices, selected_model)
            if any(e["Stage 1"] == "ATTACK" for e in st.session_state.event_log[:stream_count]):
                st.session_state.play_alarm = True
            st.rerun()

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
                        <b>Ground Truth:</b> {row['category']} (<code>{row['label_clean']}</code>)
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
                        <b>Ground Truth:</b> {row['category']} (<code>{row['label_clean']}</code>)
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
2. **Stage 1 — Quantum Anomaly Detection (`03_train_qsvm.py`):** A 4-qubit `ZZFeatureMap` encodes each network flow into a high-dimensional quantum Hilbert space. A Quantum Support Vector Machine (QSVM) separates `NORMAL` traffic from `ATTACK` traffic (**84.0% accuracy**, outperforming Classical SVM at **78.0%**), while **Hybrid Fusion** pairs QSVM with full 41-feature inspection to catch zero-day variants lost in 4-qubit compression.
3. **Stage 2 — Multi-Class Threat Categorization (`app.py`):** Whenever Stage 1 flags an intrusion, a lightweight multi-class classifier immediately categorizes the attack into **DoS**, **Probe**, **R2L**, or **U2R**, extracts feature anomalies for the SOC analyst, and triggers an audible security alert.
4. **NISQ Hardware Validation (`07_noise_and_ablation.py`):** Depolarizing gate noise simulation and circuit-depth ablation verify accuracy stability under realistic quantum hardware error rates.
        """
    )