"""Streamlit web app for PGD-Diff peptide generation.

Reuses the verified generation entry points in this repository:
- generate_general_peptides.py + weights/generators/PGD-Diff.ckpt  (broad-spectrum)
- generate_conditional_peptides.py + weights/conditional/Prefix_MLP.pt (tissue-conditioned)

Run with:
    streamlit run app.py
"""

import contextlib
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.update(
    USE_TF="0",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    PYTHONDONTWRITEBYTECODE="1",
)
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

# Import order matters: the general module chdirs to PROJECT_ROOT, the
# conditional module then chdirs to its runtime snapshot. All app paths below
# are absolute, so cwd changes do not affect file access.
from generate_general_peptides import CONFIG, load_model as load_general_model_raw
import generate_conditional_peptides as cond_gen

# Both modules chdir during import (root, then the runtime snapshot). Restore the
# project root so Streamlit's own relative paths and reruns stay consistent.
os.chdir(PROJECT_ROOT)

GENERAL_CHECKPOINT = PROJECT_ROOT / CONFIG["checkpoint_path"]
CONDITIONAL_BACKBONE = PROJECT_ROOT / "weights/generators/PGD-Diff.ckpt"
CONDITIONAL_CHECKPOINT = PROJECT_ROOT / "weights/conditional/Prefix_MLP.pt"
TISSUES = cond_gen.TISSUES
TISSUE_LABELS = {t: t.capitalize() for t in TISSUES}

# ================= Page configuration & styling =================
st.set_page_config(
    page_title="PGD-Diff: Targeted Anticancer Peptide Generation",
    page_icon="🧬",
    layout="wide",
)


def add_custom_css():
    custom_css = """
    <style>
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, #00CED1 0%, #4A90E2 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 206, 209, 0.4);
    }
    .stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] > div,
    .stNumberInput input {
        border-radius: 8px;
        border: 1px solid #444;
        background-color: #262730;
        color: #E0E0E0;
    }
    [data-testid="stDataFrame"] {
        background-color: #1E1E1E;
        border-radius: 12px;
        padding: 10px;
        border: 1px solid #333;
    }
    [data-testid="stSidebar"] {
        background-color: #181818;
    }
    [data-testid="stSidebar"] :is(p, h1, label) {
        color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] h1 {
        font-size: 28px !important;
        margin-bottom: 20px !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        font-size: 18px !important;
        line-height: 1.5 !important;
        padding-left: 5px !important;
    }
    [data-testid="stSidebar"] label p {
        font-size: 16px !important;
        margin-block: 8px !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        align-items: center;
    }
    /* Keep status messages legible independently of the sidebar theme. */
    [data-testid="stSidebar"] [data-testid="stAlert"],
    [data-testid="stSidebar"] [role="alert"] {
        background-color: #fff !important;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] :is([data-testid="stAlert"], [role="alert"]) :is(p, span, strong) {
        color: #111 !important;
        -webkit-text-fill-color: #111;
    }
    .stNumberInput input, .stTextArea textarea {
        -webkit-text-fill-color: #E0E0E0;
    }
    @media (prefers-reduced-motion: reduce) {
        .stButton > button, .stDownloadButton > button {
            transition: none;
            transform: none !important;
        }
    }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


add_custom_css()

# ================= Model loading (cached across reruns) =================
@st.cache_resource(show_spinner="Loading broad-spectrum PGD-Diff model...")
def load_general_model():
    if not GENERAL_CHECKPOINT.is_file():
        return None, f"Checkpoint not found: {GENERAL_CHECKPOINT}"
    try:
        model = load_general_model_raw(str(GENERAL_CHECKPOINT), CONFIG["model_config"])
        if model is None:
            return None, "load_model returned None"
        return model, None
    except Exception as exc:  # pragma: no cover - surfaced in UI
        return None, str(exc)


@st.cache_resource(show_spinner="Loading tissue-conditioned Prefix+MLP model...")
def load_conditional_model():
    if not CONDITIONAL_BACKBONE.is_file():
        return None, f"Backbone not found: {CONDITIONAL_BACKBONE}"
    if not CONDITIONAL_CHECKPOINT.is_file():
        return None, f"Prefix_MLP checkpoint not found: {CONDITIONAL_CHECKPOINT}"
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, head, epoch, _ = cond_gen.load_models(
            CONDITIONAL_BACKBONE, CONDITIONAL_CHECKPOINT, device
        )
        return (model, head, epoch), None
    except Exception as exc:  # pragma: no cover - surfaced in UI
        return None, str(exc)


# ================= Generation helpers =================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_general_sequences(model, length, num_sequences, seed):
    seed_everything(seed)
    with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink):
        sequences, _, _ = model.denoise_seq_sample(
            n_seq=num_sequences,
            seq_length=[int(length)] * int(num_sequences),
            fasta_out_statue=False,
        )
    return [str(seq) for seq in sequences]


def generate_conditional_sequences(model, head, tissue, length, num_sequences, seed):
    device = next(model.parameters()).device
    prior = torch.tensor(cond_gen.aa_count_freq, dtype=torch.float32, device=device)
    logits = cond_gen.make_logits(model, head, device)
    tissue_ids = [cond_gen.TISSUE_TO_IDX[tissue]] * int(num_sequences)
    return cond_gen.sample_batch(
        logits, model, tissue_ids, int(length), int(seed), device, prior
    )


def sequences_to_fasta(sequences, prefix="PGD_Diff"):
    lines = []
    for i, seq in enumerate(sequences, 1):
        lines.append(f">{prefix}_{i:04d}\n{seq}\n")
    return "".join(lines)


# ================= Physicochemical property utilities =================
AA_MASSES = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886,
    "C": 103.1388, "E": 129.1155, "Q": 128.1307, "G": 57.0519,
    "H": 137.1411, "I": 113.1594, "L": 113.1594, "K": 128.1741,
    "M": 131.1926, "F": 147.1766, "P": 97.1167, "S": 87.0782,
    "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE_SITES = {
    "D": (3.9, -1), "E": (4.3, -1), "H": (6.0, 1),
    "C": (8.3, -1), "K": (10.5, 1), "R": (12.5, 1),
}


def calculate_peptide_properties(sequence):
    """Return length, molecular weight, net charge (pH 7), mean hydrophobicity, pI."""
    seq = sequence.upper().strip()
    if not seq:
        return {"error": "empty sequence"}
    invalid = [aa for aa in seq if aa not in AA_MASSES]
    if invalid:
        return {"error": f"包含非标准氨基酸: {', '.join(sorted(set(invalid)))}"}

    length = len(seq)
    mass = sum(AA_MASSES[aa] for aa in seq) + 18.015

    ph = 7.0
    net_charge = 1 / (1 + 10 ** (ph - 9.6)) - 1 / (1 + 10 ** (9.6 - ph))
    for aa in seq:
        if aa in CHARGE_SITES:
            pka, sign = CHARGE_SITES[aa]
            if sign == 1:
                net_charge += 1 / (1 + 10 ** (ph - pka))
            else:
                net_charge -= 1 / (1 + 10 ** (pka - ph))

    hydrophobicity = sum(KYTE_DOOLITTLE[aa] for aa in seq) / length
    if net_charge > 0.1:
        pi = 7.0 + min(net_charge * 1.5, 4.0)
    elif net_charge < -0.1:
        pi = 7.0 - min(abs(net_charge) * 1.5, 4.0)
    else:
        pi = 7.0
    pi = max(3.0, min(11.0, pi))

    return {
        "length": length,
        "molecular_weight": mass,
        "net_charge": net_charge,
        "hydrophobicity": hydrophobicity,
        "isoelectric_point": pi,
    }


def render_property_dashboard(sequences_with_labels, key_prefix):
    """Shared table + radar + amino-acid composition view for generated sequences."""
    results = []
    errors = []
    for label, seq in sequences_with_labels:
        props = calculate_peptide_properties(seq)
        if "error" in props:
            errors.append((label, seq, props["error"]))
        else:
            props["setup"] = label
            props["sequence"] = seq.upper().strip()
            results.append(props)

    if errors:
        st.warning(f"⚠️ {len(errors)} 条序列包含非标准氨基酸，已跳过。")
        with st.expander("查看被跳过的序列"):
            for label, seq, err in errors:
                st.write(f"❌ {label}: {seq} → {err}")
    if not results:
        return

    st.subheader("📊 Property Summary")
    df_props = pd.DataFrame([
        {
            "Label": r["setup"],
            "Sequence": r["sequence"],
            "Length": r["length"],
            "Mol. Weight (Da)": round(r["molecular_weight"], 2),
            "Net Charge (pH 7)": round(r["net_charge"], 3),
            "Avg Hydrophobicity": round(r["hydrophobicity"], 3),
            "pI": round(r["isoelectric_point"], 2),
        }
        for r in results
    ])
    st.dataframe(df_props, use_container_width=True, hide_index=True)

    # Radar chart of normalized properties (first 20 sequences for readability)
    radar_results = results[:20]
    radar_rows = []
    for i, r in enumerate(radar_results):
        name = f"Peptide {i + 1}"
        radar_rows.extend([
            {"Peptide": name, "Property": "Mol. Weight", "Value": r["molecular_weight"] / 5000},
            {"Peptide": name, "Property": "Net Charge", "Value": (r["net_charge"] + 5) / 10},
            {"Peptide": name, "Property": "Hydrophobicity", "Value": (r["hydrophobicity"] + 5) / 10},
            {"Peptide": name, "Property": "pI", "Value": r["isoelectric_point"] / 14},
        ])
    df_radar = pd.DataFrame(radar_rows)
    st.subheader("📈 Normalized Property Radar Chart")
    fig_radar = px.line_polar(
        df_radar,
        r="Value",
        theta="Property",
        line_close=True,
        color="Peptide",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_radar.update_traces(fill="toself", opacity=0.15)
    st.plotly_chart(fig_radar, use_container_width=True)

    # Overall amino acid composition
    st.subheader("🧬 Overall Amino Acid Composition")
    all_seq = "".join(r["sequence"] for r in results)
    counts = pd.Series(list(all_seq)).value_counts()
    df_aa = pd.DataFrame({
        "Amino Acid": counts.index,
        "Count": counts.values,
        "Percentage": (counts.values / len(all_seq) * 100).round(1),
    })
    col_a, col_b = st.columns([2, 3])
    with col_a:
        st.dataframe(df_aa, use_container_width=True, hide_index=True)
    with col_b:
        fig_pie = px.pie(
            df_aa, values="Count", names="Amino Acid",
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with st.expander("📖 About these properties"):
        st.markdown(
            """
            - **Molecular Weight**: residue masses + H₂O
            - **Net Charge**: Henderson–Hasselbalch estimate at pH 7.0
            - **Avg Hydrophobicity**: Kyte–Doolittle scale average
            - **Isoelectric Point (pI)**: rough approximation from net charge at pH 7
            - **Radar Chart**: min–max normalized values for visual comparison
            """
        )


# ================= Load models & sidebar status =================
general_model, general_error = load_general_model()
conditional_bundle, conditional_error = load_conditional_model()

with st.sidebar:
    if general_model is not None:
        st.success("✅ General model loaded")
    else:
        st.warning("⚠️ General model not loaded")
    if conditional_bundle is not None:
        st.success(f"✅ Conditional model loaded (epoch {conditional_bundle[2]})")
    else:
        st.warning("⚠️ Conditional model not loaded")
    st.title("🧬 PGD-Diff")
    page = st.radio(
        "Select Module:",
        [
            "🎯 Broad-Spectrum Generation",
            "🎯 Tissue-Targeted Generation",
            "📊 Physicochemical Visualization",
            "📖 About Model",
            "📥 Dataset Download",
            "📞 Contact Us",
        ],
    )

# ================= Page 1: Broad-spectrum generation =================
if page == "🎯 Broad-Spectrum Generation":
    st.title("🎯 Broad-Spectrum Anticancer Peptide Generation")
    st.write("Choose a peptide length and the number of candidate sequences.")
    col1, col2 = st.columns(2)
    with col1:
        length = st.slider("Peptide Length", min_value=5, max_value=50, value=15, key="gen_len")
        num = st.slider("Number of Sequences", min_value=1, max_value=20, value=5, key="gen_num")
    with col2:
        seed = st.number_input("Random Seed", min_value=0, max_value=10**9, value=2026, key="gen_seed")

    if st.button("🚀 Generate Sequences"):
        if general_model is None:
            st.error(f"通用模型未加载: {general_error}")
        else:
            with st.spinner(f"Generating {num} sequences of length {length}..."):
                try:
                    sequences = generate_general_sequences(general_model, length, num, int(seed))
                except Exception as exc:
                    st.error(f"生成失败: {exc}")
                    sequences = None
            if sequences:
                st.session_state["general_output"] = {
                    "sequences": sequences, "length": int(length), "seed": int(seed)
                }
    result = st.session_state.get("general_output")
    if result:
        sequences = result["sequences"]
        st.success(f"Successfully generated {len(sequences)} sequences (seed {result['seed']}).")
        df_out = pd.DataFrame({
            "Sequence ID": [f"PGD_Diff_{i:04d}" for i in range(1, len(sequences) + 1)],
            "Length": [len(s) for s in sequences],
            "Amino Acid Sequence": sequences,
        })
        st.dataframe(df_out, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Download FASTA",
            data=sequences_to_fasta(sequences, "PGD_Diff"),
            file_name=f"PGD_Diff_len{result['length']}_n{len(sequences)}.fasta",
            mime="text/plain",
        )
        if st.checkbox("Show physicochemical properties", key="show_props_general"):
            render_property_dashboard(
                [(f"PGD_Diff_{i + 1}", s) for i, s in enumerate(sequences)],
                "general",
            )

# ================= Page 2: Tissue-targeted generation =================
elif page == "🎯 Tissue-Targeted Generation":
    st.title("🎯 Tissue-Targeted Anticancer Peptide Generation")
    st.write("Select a cancer tissue type and set the parameters for candidate sequences.")
    col1, col2 = st.columns(2)
    with col1:
        tissue = st.selectbox(
            "Select Cancer Tissue Type",
            TISSUES,
            format_func=lambda t: TISSUE_LABELS[t],
            key="cond_tissue",
        )
    with col2:
        length = st.slider("Peptide Length", min_value=5, max_value=50, value=20, key="cond_len")
    with col1:
        num = st.slider("Number of Sequences", min_value=1, max_value=20, value=5, key="cond_num")
    with col2:
        seed = st.number_input("Random Seed", min_value=0, max_value=10**9, value=42, key="cond_seed")

    if st.button("🚀 Generate Targeted Sequences"):
        if conditional_bundle is None:
            st.error(f"条件模型未加载: {conditional_error}")
        else:
            model_c, head_c, epoch_c = conditional_bundle
            with st.spinner(f"Generating {num} {TISSUE_LABELS[tissue]} sequences of length {length}..."):
                try:
                    sequences = generate_conditional_sequences(
                        model_c, head_c, tissue, length, num, int(seed)
                    )
                except Exception as exc:
                    st.error(f"生成失败: {exc}")
                    sequences = None
            if sequences:
                st.session_state["conditional_output"] = {
                    "sequences": sequences, "tissue": tissue, "length": int(length),
                    "seed": int(seed), "epoch": epoch_c,
                }
    result = st.session_state.get("conditional_output")
    if result:
        sequences = result["sequences"]
        tissue, epoch_c = result["tissue"], result["epoch"]
        st.success(
            f"Successfully generated {len(sequences)} sequences for "
            f"{TISSUE_LABELS[tissue]} (Prefix+MLP epoch {epoch_c}, seed {result['seed']})."
        )
        df_out = pd.DataFrame({
            "Sequence ID": [f"{tissue}_{i:04d}" for i in range(1, len(sequences) + 1)],
            "Tissue": TISSUE_LABELS[tissue],
            "Length": [len(s) for s in sequences],
            "Amino Acid Sequence": sequences,
        })
        st.dataframe(df_out, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Download FASTA",
            data=sequences_to_fasta(sequences, tissue),
            file_name=f"conditional_{tissue}_len{result['length']}_n{len(sequences)}.fasta",
            mime="text/plain",
        )
        if st.checkbox("Show physicochemical properties", key="show_props_cond"):
            render_property_dashboard(
                [(f"{tissue}_{i + 1}", s) for i, s in enumerate(sequences)],
                "conditional",
            )

# ================= Page 3: Physicochemical visualization =================
elif page == "📊 Physicochemical Visualization":
    st.title("📊 Physicochemical Property Visualization")
    st.write("Enter one or more peptide sequences (one per line).")
    user_seq = st.text_area(
        "Amino Acid Sequences (one per line, e.g., ACDEFGHIKLMNPQRSTVWY)",
        "ACDEFGHIKLMNPQRSTVWY\nKALGGGGIKVK",
        height=200,
    )
    if st.button("🔬 Analyze Sequences", type="primary"):
        lines = [line.strip() for line in user_seq.splitlines() if line.strip()]
        if not lines:
            st.warning("Please enter at least one peptide sequence.")
        else:
            render_property_dashboard(
                [(f"Input {i + 1}", seq) for i, seq in enumerate(lines)],
                "manual",
            )

# ================= Page 4: About model =================
elif page == "📖 About Model":
    st.title("📖 About PGD-Diff")
    st.markdown(
        """
        ### Model Overview
        **Prefix-Guided Dual-path Diffusion (PGD-Diff)** is a multimodal diffusion framework
        that combines a dual-path encoder with conditional prefix tuning.

        **1. Dual-Path Sequence and Structure Encoders**
        - Sequence modality: Transformer blocks with parallel global self-attention and local
          convolutions to capture long-range residue dependencies and local motif information.
        - Structure modality: a hybrid encoder combining equivariant Graph Neural Networks
          (EGNN) with global Transformers.

        **2. Generation Modes in This App**
        - **Broad-spectrum generation**: uses the frozen general generator
          `weights/generators/PGD-Diff.ckpt` (200 diffusion timesteps).
        - **Tissue-targeted generation**: keeps the general backbone frozen and injects
          tissue-specific per-layer K/V prefixes plus a terminal residual MLP
          (`weights/conditional/Prefix_MLP.pt`). Available tissues: Blood, Brain, Breast,
          Cervix, Liver, Lung, Prostate, Skin.
        """
    )
    st.subheader("Model Architecture")
    image_path = PROJECT_ROOT / "images" / "Figure 1.tif"
    if image_path.exists():
        st.image(str(image_path), caption="Architecture of the PGD-Diff Framework", width=800)
    else:
        st.info("Architecture figure not bundled in this checkout (expected at images/Figure 1.tif).")

# ================= Page 5: Dataset download =================
elif page == "📥 Dataset Download":
    st.title("📥 Dataset Download")
    st.write("Download training sets, checkpoint manifests and curated candidate peptides.")
    st.markdown("---")
    st.subheader("📊 Training Datasets")
    col1, col2 = st.columns(2)
    for col, fname, label, key in [
        (col1, "ACP.fasta", "📥 Download ACP Training Set (FASTA)", "dl_acp"),
        (col2, "nonACP.fasta", "📥 Download non-ACP Training Set (FASTA)", "dl_nonacp"),
    ]:
        fpath = PROJECT_ROOT / "data" / "source" / "fasta" / fname
        with col:
            if fpath.exists():
                st.download_button(label, data=fpath.read_text(encoding="utf-8"),
                                   file_name=fname, mime="text/plain", key=key)
            else:
                st.caption(f"⚠️ {fname} not found")

    st.markdown("---")
    st.subheader("🎯 Tissue-Conditioned Candidate Sets")
    st.write("Curated candidates generated by the Prefix + MLP model (one FASTA per tissue).")
    candidate_dir = PROJECT_ROOT / "data" / "08_candidates" / "Prefix_MLP"
    if candidate_dir.is_dir():
        cols = st.columns(3)
        files = sorted(candidate_dir.glob("*.fasta"))
        for idx, fpath in enumerate(files):
            with cols[idx % 3]:
                data = fpath.read_text(encoding="utf-8")
                count = data.count(">")
                st.download_button(
                    f"📥 {fpath.stem.capitalize()}",
                    data=data,
                    file_name=fpath.name,
                    mime="text/plain",
                    key=f"dl_cond_{fpath.stem}",
                )
                st.caption(f"{count} sequences")
    else:
        st.caption(f"⚠️ {candidate_dir} not found")

    st.markdown("---")
    st.subheader("📦 Reproducibility Manifest")
    manifest = PROJECT_ROOT / "weights" / "reproducibility" / "manifest.csv"
    if manifest.exists():
        st.download_button(
            "📥 Download checkpoint manifest (CSV)",
            data=manifest.read_bytes(),
            file_name="manifest.csv",
            mime="text/csv",
            key="dl_manifest",
        )
        st.dataframe(pd.read_csv(manifest), use_container_width=True)
    else:
        st.caption("⚠️ weights/reproducibility/manifest.csv not found")

# ================= Page 6: Contact =================
elif page == "📞 Contact Us":
    st.title("📞 Contact Us")
    st.markdown(
        "**Contact the PGD-Diff team** to share suggestions for improving the platform, "
        "or to contribute newly reported anticancer peptide sequences for future curation."
    )
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("👨‍🏫 Principal Investigator")
        photo = PROJECT_ROOT / "images" / "liangPic.png"
        if photo.is_file():
            st.image(str(photo), width=150)
        st.markdown(
            """
            **Professor Guizhao Liang**  
            College of Bioengineering, Chongqing University  

            **E-mail:** gzliang@cqu.edu.cn  
            **Tel:** (86)23-65102507  

            **Address:**  
            Room 519, College of Bioengineering, Chongqing University  
            No.174 Shazhengjie, Shapingba, Chongqing, 400044, China
            """
        )
    with col2:
        st.subheader("👨‍💻 Developer")
        photo = PROJECT_ROOT / "images" / "xiaoPic.jpg"
        if photo.is_file():
            st.image(str(photo), width=150)
        st.markdown(
            """
            **Xiao Liang**  
            Ph.D. Candidate, PGD-Diff Development  

            **E-mail:**  
            20241901014@stu.cqu.edu.cn  
            1187517465@qq.com  

            **Address:**  
            Room 509, College of Bioengineering, Chongqing University  
            No.174 Shazhengjie, Shapingba, Chongqing, 400044, China
            """
        )
    st.markdown("---")
    st.markdown(
        "*We welcome collaboration and feedback from the research community. "
        "If you have any questions or suggestions, please feel free to contact us.*"
    )
