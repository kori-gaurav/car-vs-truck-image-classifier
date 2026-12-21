"""Streamlit UI for the Car vs Truck Image Classification System."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from model_def import compute_gradcam, get_inference_transform, load_checkpoint

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "car_truck_model.pt"
METRICS_PATH = MODELS_DIR / "metrics.json"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"

CLASS_META = {
    "Car": {"emoji": "🚗", "color": "#2563EB", "bg": "#DBEAFE", "text": "#1E3A8A"},
    "Truck": {"emoji": "🚚", "color": "#D97706", "bg": "#FEF3C7", "text": "#78350F"},
}

st.set_page_config(
    page_title="Car vs Truck Classifier",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-header {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 55%, #1D4ED8 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-header h1 {
        margin: 0 0 0.25rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-header p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.96rem;
    }
    .pred-card {
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        border: 1px solid rgba(15, 23, 42, 0.08);
        margin-bottom: 0.9rem;
    }
    .pred-label {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .pred-sub {
        font-size: 0.92rem;
        margin-top: 0.3rem;
        opacity: 0.9;
    }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.78rem 0.5rem;
        text-align: center;
    }
    .kpi-title {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.2rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-value {
        font-size: 1.2rem;
        font-weight: 800;
        color: #0F172A;
        white-space: nowrap;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-ok { background: #DCFCE7; color: #166534; }
    .badge-warn { background: #FEE2E2; color: #991B1B; }
    .badge-car { background: #DBEAFE; color: #1E3A8A; }
    .badge-truck { background: #FEF3C7; color: #78350F; }
    .small-muted {
        color: #64748B;
        font-size: 0.84rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading classification model...")
def get_model_bundle(model_path_str: str, model_mtime: float):
    model_path = Path(model_path_str)
    if not model_path.is_file() or model_path.stat().st_size == 0:
        return None, None, None, f"Model file not found or empty: `{model_path}`"
    try:
        model, meta = load_checkpoint(model_path, device="cpu")
        transform = get_inference_transform(meta["img_size"])
        return model, meta, transform, None
    except Exception as exc:
        return None, None, None, f"Failed to load model from `{model_path}`: {exc}"


@st.cache_data(show_spinner=False)
def load_metrics(metrics_path_str: str, metrics_mtime: float) -> dict | None:
    metrics_path = Path(metrics_path_str)
    if not metrics_path.is_file():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(show_spinner=False)
def list_split_images(split: str, cls: str) -> list[Path]:
    folder = DATA_DIR / split / cls
    if not folder.is_dir():
        return []
    return sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    )


def predict_image(pil_img: Image.Image, model, meta: dict, transform) -> dict:
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    tensor = transform(rgb).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    classes = meta["classes"]
    pred_idx = int(np.argmax(probs))
    return {
        "label": classes[pred_idx],
        "pred_idx": pred_idx,
        "confidence": float(probs[pred_idx]),
        "probs": {classes[i]: float(probs[i]) for i in range(len(classes))},
        "latency_ms": latency_ms,
        "rgb_image": rgb,
    }


def make_gradcam_overlay(rgb_img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(rgb_img, dtype=np.float32) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * heat
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def render_prob_chart(probs: dict[str, float]) -> go.Figure:
    labels = list(probs.keys())
    values = [probs[c] * 100.0 for c in labels]
    colors = [CLASS_META.get(c, {"color": "#64748B"})["color"] for c in labels]
    display_labels = [f"{CLASS_META.get(c, {'emoji': ''})['emoji']} {c}" for c in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=display_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in values],
            textposition="auto",
            textfont=dict(size=13, color="#0F172A"),
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 105], title="Probability (%)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        height=170,
        margin=dict(l=10, r=20, t=10, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_kpi_card(title: str, value: str) -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-title">{title}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'</div>'
    )


def main() -> None:
    model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.is_file() else 0.0
    metrics_mtime = METRICS_PATH.stat().st_mtime if METRICS_PATH.is_file() else 0.0
    model, meta, transform, model_err = get_model_bundle(str(MODEL_PATH), model_mtime)
    metrics = load_metrics(str(METRICS_PATH), metrics_mtime)

    st.markdown(
        """
        <div class="hero-header">
            <h1>🚘 Car vs Truck Image Classifier</h1>
            <p>Upload any vehicle photo to classify it in real time with a transfer-learned MobileNet model trained on <code>archive.zip</code> (10,168 images).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None or meta is None:
        st.error(
            f"{model_err or f'Trained model not found at `{MODEL_PATH}`.'} "
            "Please run `python train.py` (and optionally `python finetune.py`) to train and save the model."
        )
        st.stop()

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Controls")
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.50,
            max_value=0.95,
            value=0.70,
            step=0.05,
            help="Predictions below this probability are flagged as uncertain.",
        )
        show_gradcam = st.toggle(
            "Show Focus Heatmap (Grad-CAM)",
            value=True,
            help="Highlights the image regions that most influenced the prediction.",
        )
        heatmap_alpha = st.slider(
            "Heatmap opacity",
            min_value=0.15,
            max_value=0.80,
            value=0.45,
            step=0.05,
            disabled=not show_gradcam,
        )

        st.divider()
        st.subheader("🧠 Model Summary")
        st.markdown(
            f"""
            - **Backbone:** `{meta['arch']}`
            - **Input size:** `{meta['img_size']} × {meta['img_size']} RGB`
            - **Classes:** `{' / '.join(meta['classes'])}`
            - **Device:** `CPU (PyTorch)`
            """
        )
        if metrics:
            vm = metrics["valid_metrics"]
            st.markdown(
                f"""
                - **Valid accuracy:** `{vm['accuracy']*100:.2f}%`
                - **Macro F1:** `{vm['macro_f1']*100:.2f}%`
                - **ROC-AUC:** `{vm['roc_auc']:.4f}`
                - **Model size:** `{metrics['checkpoint_size_mb']} MB`
                """
            )
        st.divider()
        st.subheader("📦 requirements.txt")
        if REQUIREMENTS_PATH.exists():
            req_text = REQUIREMENTS_PATH.read_text(encoding="utf-8")
            with st.expander("View packages", expanded=False):
                st.code(req_text, language="text")
            st.download_button(
                "⬇️ Download requirements.txt",
                data=req_text.encode("utf-8"),
                file_name="requirements.txt",
                mime="text/plain",
                width="stretch",
            )
        else:
            st.caption("`requirements.txt` not found.")

        st.divider()
        st.caption("Source dataset: `c:\\GAURAV INTERACT\\archive.zip`")

    tab_single, tab_batch, tab_perf, tab_data = st.tabs(
        ["🔍 Classify Image", "📂 Batch Classify", "📊 Model Performance", "🗂️ Dataset Explorer"]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE IMAGE CLASSIFICATION
    # ------------------------------------------------------------------
    with tab_single:
        left_col, right_col = st.columns([1.05, 1.0], gap="large")

        with left_col:
            input_mode = st.radio(
                "Choose image source",
                ["Upload image", "Use validation sample", "Camera snapshot"],
                horizontal=True,
            )

            active_image: Image.Image | None = None
            active_caption = ""
            ground_truth: str | None = None

            if input_mode == "Upload image":
                uploaded = st.file_uploader(
                    "Drop a Car or Truck image here",
                    type=["jpg", "jpeg", "png", "webp", "bmp"],
                    key="single_upload",
                )
                if uploaded is not None:
                    try:
                        with Image.open(uploaded) as raw_im:
                            active_image = ImageOps.exif_transpose(raw_im).copy()
                        active_caption = f"Uploaded: {uploaded.name}"
                    except (UnidentifiedImageError, OSError):
                        st.error(f"Could not read `{uploaded.name}` as a valid image.")

            elif input_mode == "Use validation sample":
                b1, b2, b3 = st.columns(3)
                pick_class = None
                if b1.button("🎲 Any", width="stretch"):
                    pick_class = random.choice(meta["classes"])
                if b2.button("🚗 Car", width="stretch"):
                    pick_class = "Car"
                if b3.button("🚚 Truck", width="stretch"):
                    pick_class = "Truck"

                if pick_class is not None or "sample_path" not in st.session_state:
                    chosen_cls = pick_class or random.choice(meta["classes"])
                    candidates = list_split_images("valid", chosen_cls)
                    if candidates:
                        st.session_state["sample_path"] = str(random.choice(candidates))
                        st.session_state["sample_label"] = chosen_cls

                if "sample_path" in st.session_state:
                    sp = Path(st.session_state["sample_path"])
                    if sp.exists():
                        with Image.open(sp) as raw_im:
                            active_image = raw_im.copy()
                        ground_truth = st.session_state.get("sample_label")
                        active_caption = f"Validation sample: valid/{ground_truth}/{sp.name}"
                    else:
                        st.warning("Validation images not found locally.")

            else:
                cam_file = st.camera_input("Take a photo of a vehicle")
                if cam_file is not None:
                    with Image.open(cam_file) as raw_im:
                        active_image = ImageOps.exif_transpose(raw_im).copy()
                    active_caption = "Camera snapshot"

            if active_image is not None:
                # Display preview (upscaled crisply if 128x128 so user can see clearly)
                orig_w, orig_h = active_image.size
                st.image(active_image, caption=f"{active_caption} ({orig_w}×{orig_h} px)", width="stretch")
            else:
                st.info("Upload a photo or switch to **Use validation sample** to test the model right away.")

        with right_col:
            st.subheader("Prediction Result")
            if active_image is None:
                st.markdown(
                    '<p class="small-muted">Waiting for an image input. Supported formats: JPG, JPEG, PNG, WEBP, BMP.</p>',
                    unsafe_allow_html=True,
                )
            else:
                res = predict_image(active_image, model, meta, transform)
                lbl = res["label"]
                conf = res["confidence"]
                style = CLASS_META.get(lbl, {"emoji": "🔎", "color": "#475569", "bg": "#F1F5F9", "text": "#0F172A"})
                is_confident = conf >= conf_threshold
                status_text = (
                    "High confidence prediction"
                    if is_confident
                    else f"Low confidence (below {conf_threshold*100:.0f}% threshold) — inspect manually"
                )

                gt_html = ""
                if ground_truth is not None:
                    if ground_truth == lbl:
                        gt_html = f'<span class="badge badge-ok">Ground truth: {ground_truth} ✓ Match</span>'
                    else:
                        gt_html = f'<span class="badge badge-warn">Ground truth: {ground_truth} ✗ Mismatch</span>'

                st.markdown(
                    f"""
                    <div class="pred-card" style="background:{style['bg']}; color:{style['text']}; border-left: 6px solid {style['color']};">
                        <div class="pred-label">{style['emoji']} {lbl} &nbsp;—&nbsp; {conf*100:.2f}%</div>
                        <div class="pred-sub">{status_text}</div>
                        <div style="margin-top:0.55rem;">{gt_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.plotly_chart(render_prob_chart(res["probs"]), width="stretch")

                m1, m2, m3 = st.columns(3)
                m1.markdown(render_kpi_card("Confidence", f"{conf*100:.2f}%"), unsafe_allow_html=True)
                m2.markdown(render_kpi_card("Latency", f"{res['latency_ms']:.1f} ms"), unsafe_allow_html=True)
                m3.markdown(render_kpi_card("Mode", res["rgb_image"].mode), unsafe_allow_html=True)
                st.write("")

                if show_gradcam:
                    st.markdown("#### 🔍 Model Focus (Grad-CAM)")
                    with st.spinner("Generating heatmap..."):
                        # Compute heatmap on a comfortable square preview resolution for sharp blending
                        rgb_orig = res["rgb_image"]
                        cam = compute_gradcam(model, rgb_orig, res["pred_idx"], meta["img_size"])
                        overlay = make_gradcam_overlay(rgb_orig, cam, alpha=heatmap_alpha)
                    g1, g2 = st.columns(2)
                    g1.image(rgb_orig, caption="Original", width="stretch")
                    g2.image(overlay, caption=f"Focus for '{lbl}'", width="stretch")
                    st.caption("Warm colors (red/yellow) highlight regions that contributed most strongly to the predicted class.")

    # ------------------------------------------------------------------
    # TAB 2: BATCH CLASSIFICATION
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Classify Multiple Images at Once")
        uploaded_files = st.file_uploader(
            "Select multiple vehicle images",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            key="batch_upload",
        )

        if not uploaded_files:
            st.info("Drag and drop 2 or more images to classify them in bulk and export results as CSV.")
        else:
            results = []
            images_cache = []
            prog = st.progress(0, text="Classifying images...")
            for idx, uf in enumerate(uploaded_files, start=1):
                try:
                    with Image.open(uf) as img:
                        pred = predict_image(img, model, meta, transform)
                except (UnidentifiedImageError, OSError):
                    st.warning(f"Skipping unreadable file: `{uf.name}`")
                    prog.progress(idx / len(uploaded_files), text=f"Processed {idx}/{len(uploaded_files)} images")
                    continue
                results.append(
                    {
                        "filename": uf.name,
                        "predicted_class": pred["label"],
                        "confidence_pct": round(pred["confidence"] * 100.0, 2),
                        "prob_car_pct": round(pred["probs"].get("Car", 0.0) * 100.0, 2),
                        "prob_truck_pct": round(pred["probs"].get("Truck", 0.0) * 100.0, 2),
                        "uncertain": pred["confidence"] < conf_threshold,
                        "latency_ms": round(pred["latency_ms"], 1),
                    }
                )
                images_cache.append((uf.name, pred["rgb_image"], pred))
                prog.progress(idx / len(uploaded_files), text=f"Processed {idx}/{len(uploaded_files)} images")
            prog.empty()

            if not results:
                st.error("None of the uploaded files could be decoded as valid images.")
            else:
                df_res = pd.DataFrame(results)
                cars_n = int((df_res["predicted_class"] == "Car").sum())
                trucks_n = int((df_res["predicted_class"] == "Truck").sum())
                unc_n = int(df_res["uncertain"].sum())
                avg_conf = float(df_res["confidence_pct"].mean())

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.markdown(render_kpi_card("Total Images", str(len(df_res))), unsafe_allow_html=True)
                c2.markdown(render_kpi_card("🚗 Cars", str(cars_n)), unsafe_allow_html=True)
                c3.markdown(render_kpi_card("🚚 Trucks", str(trucks_n)), unsafe_allow_html=True)
                c4.markdown(render_kpi_card("Avg Confidence", f"{avg_conf:.1f}%"), unsafe_allow_html=True)
                c5.markdown(render_kpi_card("Uncertain", str(unc_n)), unsafe_allow_html=True)

                st.write("")
                fc1, fc2 = st.columns([2, 1])
                with fc1:
                    class_filter = st.multiselect(
                        "Filter results by class",
                        options=meta["classes"],
                        default=meta["classes"],
                    )
                with fc2:
                    st.write("")
                    st.download_button(
                        "⬇️ Download CSV Report",
                        data=df_res.to_csv(index=False).encode("utf-8"),
                        file_name="car_truck_predictions.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                filtered_items = [
                    item for item in images_cache if item[2]["label"] in class_filter
                ]
                cols_per_row = 4
                for i in range(0, len(filtered_items), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for col, (fname, img_rgb, pred) in zip(row_cols, filtered_items[i : i + cols_per_row]):
                        with col:
                            lbl = pred["label"]
                            conf = pred["confidence"] * 100.0
                            badge_cls = "badge-car" if lbl == "Car" else "badge-truck"
                            emoji = CLASS_META.get(lbl, {"emoji": ""})["emoji"]
                            st.image(img_rgb, width="stretch")
                            warn = " ⚠️" if pred["confidence"] < conf_threshold else ""
                            st.markdown(
                                f'<div style="text-align:center;margin-top:-0.4rem;">'
                                f'<span class="badge {badge_cls}">{emoji} {lbl} ({conf:.1f}%){warn}</span><br>'
                                f'<span class="small-muted">{fname[:26]}</span></div>',
                                unsafe_allow_html=True,
                            )

                with st.expander("View full prediction table"):
                    st.dataframe(df_res, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: MODEL PERFORMANCE
    # ------------------------------------------------------------------
    with tab_perf:
        if metrics is None:
            st.warning("No `metrics.json` found. Run `python train.py` to generate evaluation metrics.")
        else:
            vm = metrics["valid_metrics"]
            classes = metrics["dataset"]["classes"]
            st.subheader("Held-out Validation Performance")

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.markdown(render_kpi_card("Accuracy", f"{vm['accuracy']*100:.2f}%"), unsafe_allow_html=True)
            k2.markdown(render_kpi_card("Balanced Acc", f"{vm['balanced_accuracy']*100:.2f}%"), unsafe_allow_html=True)
            k3.markdown(render_kpi_card("Macro F1", f"{vm['macro_f1']*100:.2f}%"), unsafe_allow_html=True)
            k4.markdown(render_kpi_card("Precision", f"{vm['precision_truck']*100:.2f}%"), unsafe_allow_html=True)
            k5.markdown(render_kpi_card("Recall", f"{vm['recall_truck']*100:.2f}%"), unsafe_allow_html=True)
            k6.markdown(render_kpi_card("ROC-AUC", f"{vm['roc_auc']:.4f}"), unsafe_allow_html=True)

            st.write("")
            g_col1, g_col2 = st.columns(2, gap="large")

            # Confusion Matrix
            with g_col1:
                cm_arr = np.array(metrics["confusion_matrix"])
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm_arr,
                        x=[f"Pred: {c}" for c in classes],
                        y=[f"True: {c}" for c in classes],
                        colorscale="Blues",
                        text=cm_arr,
                        texttemplate="%{text}",
                        textfont={"size": 18},
                        hovertemplate="%{y} | %{x}<br>Count: %{z}<extra></extra>",
                    )
                )
                fig_cm.update_layout(
                    title="Confusion Matrix (Validation Set)",
                    height=360,
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                st.plotly_chart(fig_cm, width="stretch")

            # ROC Curve
            with g_col2:
                roc = metrics["roc_curve"]
                fig_roc = go.Figure()
                fig_roc.add_trace(
                    go.Scatter(
                        x=roc["fpr"],
                        y=roc["tpr"],
                        mode="lines",
                        name=f"Model (AUC = {vm['roc_auc']:.4f})",
                        line=dict(color="#2563EB", width=3),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random baseline",
                        line=dict(color="#94A3B8", dash="dash"),
                    )
                )
                fig_roc.update_layout(
                    title="ROC Curve (Positive class: Truck)",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    height=360,
                    margin=dict(l=20, r=20, t=50, b=30),
                    legend=dict(x=0.55, y=0.08),
                )
                st.plotly_chart(fig_roc, width="stretch")

            g_col3, g_col4 = st.columns(2, gap="large")

            # Confidence histogram
            with g_col3:
                ch = metrics["confidence_hist"]
                edges = ch["bin_edges"]
                centers = [(edges[i] + edges[i + 1]) / 2 * 100 for i in range(len(edges) - 1)]
                fig_conf = go.Figure()
                fig_conf.add_trace(
                    go.Bar(x=centers, y=ch["correct"], name="Correct", marker_color="#16A34A")
                )
                fig_conf.add_trace(
                    go.Bar(x=centers, y=ch["incorrect"], name="Incorrect", marker_color="#DC2626")
                )
                fig_conf.update_layout(
                    barmode="stack",
                    title="Prediction Confidence Distribution",
                    xaxis_title="Max Predicted Probability (%)",
                    yaxis_title="Number of Validation Images",
                    height=340,
                    margin=dict(l=20, r=20, t=50, b=30),
                )
                st.plotly_chart(fig_conf, width="stretch")

            # Precision-Recall Curve
            with g_col4:
                prc = metrics["pr_curve"]
                fig_pr = go.Figure()
                fig_pr.add_trace(
                    go.Scatter(
                        x=prc["recall"],
                        y=prc["precision"],
                        mode="lines",
                        name=f"PR Curve (AP = {vm['pr_auc']:.4f})",
                        line=dict(color="#D97706", width=3),
                        fill="tozeroy",
                        fillcolor="rgba(217, 119, 6, 0.12)",
                    )
                )
                fig_pr.update_layout(
                    title="Precision-Recall Curve (Positive class: Truck)",
                    xaxis_title="Recall",
                    yaxis_title="Precision",
                    height=340,
                    margin=dict(l=20, r=20, t=50, b=30),
                    legend=dict(x=0.05, y=0.12),
                )
                st.plotly_chart(fig_pr, width="stretch")

            t1, t2 = st.columns(2, gap="large")
            with t1:
                st.markdown("#### Per-Class Classification Report")
                rep = metrics["classification_report"]
                rows = []
                for key in classes + ["macro avg", "weighted avg"]:
                    if key in rep:
                        rows.append(
                            {
                                "Class": key,
                                "Precision": f"{rep[key]['precision']*100:.2f}%",
                                "Recall": f"{rep[key]['recall']*100:.2f}%",
                                "F1-Score": f"{rep[key]['f1-score']*100:.2f}%",
                                "Support": int(rep[key]["support"]),
                            }
                        )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            with t2:
                st.markdown("#### 5-Fold Cross-Validation Tuning (Train Split)")
                cv_df = pd.DataFrame(metrics["cv_results"])
                cv_df["Selected"] = cv_df["C"].apply(lambda c: "⭐ Best" if c == metrics["best_C"] else "")
                st.dataframe(
                    cv_df.rename(
                        columns={
                            "cv_accuracy_mean": "CV Acc (mean)",
                            "cv_accuracy_std": "CV Acc (std)",
                            "cv_macro_f1_mean": "CV Macro-F1",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            # Fine-tuning history table/chart if present
            ft_hist = metrics.get("finetune_history")
            if ft_hist:
                st.markdown("#### Fine-Tuning Progress (LP-FT, Last 4 MobileNetV2 Blocks)")
                ft_df = pd.DataFrame(ft_hist)
                ft_df["train_acc_pct"] = (ft_df["train_acc"] * 100.0).round(2)
                st.dataframe(
                    ft_df[["epoch", "train_loss", "train_acc_pct", "seconds"]].rename(
                        columns={
                            "epoch": "Epoch",
                            "train_loss": "Train Loss",
                            "train_acc_pct": "Train Acc (%)",
                            "seconds": "Duration (s)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            # Error analysis gallery
            mis = metrics.get("misclassified_samples", [])
            if mis:
                st.markdown(
                    f"#### 🔎 Error Analysis: Most Confident Misclassifications "
                    f"({vm['total_errors']} total errors / {vm['total_valid']} valid images)"
                )
                cols_err = 4
                shown = mis[:12]
                for i in range(0, len(shown), cols_err):
                    rc = st.columns(cols_err)
                    for col, item in zip(rc, shown[i : i + cols_err]):
                        img_path = DATA_DIR / item["rel_path"]
                        with col:
                            if img_path.exists():
                                with Image.open(img_path) as mis_im:
                                    st.image(mis_im.copy(), width="stretch")
                            st.markdown(
                                f'<div style="text-align:center;margin-top:-0.4rem;">'
                                f'<span class="badge badge-warn">Pred: {item["pred_label"]} ({item["confidence"]*100:.1f}%)</span><br>'
                                f'<span class="small-muted">True: {item["true_label"]} · {Path(item["rel_path"]).name}</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    # ------------------------------------------------------------------
    # TAB 4: DATASET EXPLORER
    # ------------------------------------------------------------------
    with tab_data:
        st.subheader("Dataset Overview (`archive.zip`)")
        if metrics:
            ds = metrics["dataset"]
            d1, d2, d3, d4 = st.columns(4)
            d1.markdown(render_kpi_card("Total Images", f"{ds['total_images']:,}"), unsafe_allow_html=True)
            d2.markdown(
                render_kpi_card(
                    "Image Resolution",
                    next(iter(ds["sample_dimensions"].keys()), "128x128"),
                ),
                unsafe_allow_html=True,
            )
            d3.markdown(
                render_kpi_card(
                    "Corrupted Files",
                    str(len(ds.get("corrupted_train", [])) + len(ds.get("corrupted_valid", []))),
                ),
                unsafe_allow_html=True,
            )
            d4.markdown(
                render_kpi_card(
                    "Exact Hash Overlap",
                    str(ds.get("exact_hash_overlap_valid_in_train", 0)),
                ),
                unsafe_allow_html=True,
            )

            st.write("")
            classes = ds["classes"]
            fig_dist = go.Figure(
                data=[
                    go.Bar(
                        name="Train",
                        x=classes,
                        y=[ds["train_counts"][c] for c in classes],
                        marker_color="#2563EB",
                        text=[ds["train_counts"][c] for c in classes],
                        textposition="auto",
                    ),
                    go.Bar(
                        name="Valid",
                        x=classes,
                        y=[ds["valid_counts"][c] for c in classes],
                        marker_color="#D97706",
                        text=[ds["valid_counts"][c] for c in classes],
                        textposition="auto",
                    ),
                ]
            )
            fig_dist.update_layout(
                barmode="group",
                title="Class Distribution by Split",
                yaxis_title="Image Count",
                height=340,
                margin=dict(l=20, r=20, t=50, b=30),
            )
            st.plotly_chart(fig_dist, width="stretch")

            stage_txt = metrics.get("stage", "Linear probe")
            st.caption(
                f"Training metadata: `stage={stage_txt}`, `arch={metrics['arch']}`, "
                f"`img_size={metrics['img_size']}`, `flip_aug={metrics['flip_augmentation']}`, "
                f"`best_C={metrics['best_C']}`, `train_time={metrics['training_time_sec']}s`."
            )

        st.divider()
        st.markdown("#### Browse Random Dataset Samples")
        s1, s2, s3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        chosen_split = s1.selectbox("Split", ["valid", "train"])
        chosen_class = s2.selectbox("Class", meta["classes"])
        if s3.button("🔄 Refresh Samples", width="stretch"):
            st.session_state["explorer_seed"] = random.randint(1, 1_000_000)

        imgs = list_split_images(chosen_split, chosen_class)
        if not imgs:
            st.warning(f"No images found in `data/{chosen_split}/{chosen_class}`.")
        else:
            rng = random.Random(st.session_state.get("explorer_seed", 42))
            picked = rng.sample(imgs, min(8, len(imgs)))
            for i in range(0, len(picked), 4):
                row_cols = st.columns(4)
                for col, p in zip(row_cols, picked[i : i + 4]):
                    with Image.open(p) as raw_im:
                        im = raw_im.copy()
                    pred = predict_image(im, model, meta, transform)
                    is_ok = pred["label"] == chosen_class
                    badge_cls = "badge-ok" if is_ok else "badge-warn"
                    mark = "✓" if is_ok else "✗"
                    with col:
                        st.image(im, width="stretch")
                        st.markdown(
                            f'<div style="text-align:center;margin-top:-0.4rem;">'
                            f'<span class="badge {badge_cls}">{mark} {pred["label"]} ({pred["confidence"]*100:.1f}%)</span><br>'
                            f'<span class="small-muted">{p.name}</span></div>',
                            unsafe_allow_html=True,
                        )


if __name__ == "__main__":
    main()
