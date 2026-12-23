"""RetinaXAI Doctor-Facing Clinical Decision Support App.

Streamlit web application for interactive multi-task fundus image diagnosis,
Grad-CAM lesion localization, and clinical decision support.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root to path for imports
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np
from PIL import Image
import pandas as pd
import streamlit as st
import torch

from src.dataset import get_transforms
from src.gradcam import RetinaGradCAM
from src.lesion_localization import (
    extract_lesion_candidates,
    generate_fused_cam,
    overlay_lesion_detections,
)
from src.model import MultiTaskHeadWrapper, build_model
from src.utils import (
    DR_CLASSES,
    DME_CLASSES,
    apply_clahe,
    crop_retina_circle,
    get_clinical_assessment,
    preprocess_fundus_image,
    validate_fundus_image,
)

# Set page config
st.set_page_config(
    page_title="RetinaXAI | Clinical Decision Support",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_cached_model(checkpoint_path: str | None, backbone: str, device: str):
    """Cache model loading across streamlit reruns."""
    ckpt = checkpoint_path if (checkpoint_path and os.path.exists(checkpoint_path)) else None
    model = build_model(
        backbone_name=backbone,
        pretrained=(ckpt is None),
        checkpoint_path=ckpt,
        device=device,
    )
    model.eval()
    gradcam = RetinaGradCAM(model=model, device=device)
    return model, gradcam


def main():
    st.title("👁️ RetinaXAI: Explainable Multi-Task AI for Retinal Screening")
    st.markdown(
        "**Clinical Decision-Support System** for simultaneous grading of **Diabetic Retinopathy (DR)** "
        "and detection of **Diabetic Macular Edema (DME)** with lesion-level **Grad-CAM visual explainability**."
    )
    st.markdown("---")

    # Sidebar Controls
    st.sidebar.header("⚙️ Model Configuration")
    backbone = st.sidebar.selectbox("CNN Backbone", ["efficientnet_b3", "efficientnet_b0", "efficientnet_b2"], index=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.sidebar.info(f"Compute Hardware: **{device.upper()}**")

    # Checkpoint selection
    default_ckpt = project_root / "outputs" / "checkpoints" / "best_model.pth"
    ckpt_input = st.sidebar.text_input(
        "Checkpoint Path (.pth)",
        value=str(default_ckpt) if default_ckpt.exists() else "",
        help="Leave empty to use base pretrained weights.",
    )
    ckpt_path = ckpt_input if (ckpt_input and os.path.exists(ckpt_input)) else None

    # Clinical Triage Policy (Minimizing False Negatives)
    st.sidebar.header("🛡️ Clinical Triage Policy")
    triage_policy = st.sidebar.selectbox(
        "Sensitivity Setting",
        [
            "Safety-First / Screening (Ultra-Low False Negatives)",
            "Standard Clinical (Balanced)",
            "High Specificity (Confirmatory)",
        ],
        index=0,
        help="Screening mode lowers the referral threshold so subtle early lesions are not missed.",
    )

    if "Screening" in triage_policy:
        dr_threshold = 0.30
        dme_threshold = 0.35
        policy_label = "Ultra-Low False Negative Screening"
    elif "High Specificity" in triage_policy:
        dr_threshold = 0.60
        dme_threshold = 0.65
        policy_label = "High Specificity"
    else:
        dr_threshold = 0.45
        dme_threshold = 0.50
        policy_label = "Balanced Clinical"

    # Load model and GradCAM
    try:
        model, gradcam = load_cached_model(ckpt_path, backbone, device)
        st.sidebar.success("Model loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")
        return

    # Image Input Selection
    st.sidebar.header("📁 Image Source")
    input_mode = st.sidebar.radio("Choose Input Mode", ["Select Sample Image", "Upload Fundus Image"])

    uploaded_file = None
    sample_path = None
    selected_gt = None

    if input_mode == "Upload Fundus Image":
        uploaded_file = st.sidebar.file_uploader("Upload Retinal Image", type=["jpg", "jpeg", "png", "tif"])
    else:
        cohort = st.sidebar.radio("Select Cohort", ["Holdout Test Set (309 unseen)", "Training Set (1,239 images)"], index=0)
        
        if "Test" in cohort:
            sample_dir = project_root / "data" / "raw" / "IDRiD" / "Test" / "images"
            gt_csv = project_root / "data" / "raw" / "Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv"
        else:
            sample_dir = project_root / "data" / "raw" / "IDRiD" / "Train" / "images"
            gt_csv = project_root / "data" / "raw" / "Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv"

        gt_map = {}
        if gt_csv.exists():
            df_gt = pd.read_csv(gt_csv)
            for _, r in df_gt.iterrows():
                gt_map[str(r["Image name"]).strip()] = {
                    "dr": int(r["Retinopathy grade"]),
                    "dme": int(r["Risk of macular edema"]),
                    "class": str(r.get("class", "")),
                }

        if sample_dir.exists():
            sample_files = sorted(list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.png")))
            if sample_files:
                # Format options with ground-truth for transparency
                def format_sample(f_name: str) -> str:
                    if f_name in gt_map:
                        g = gt_map[f_name]
                        return f"{f_name} [GT: DR {g['dr']}, DME {g['dme']}]"
                    return f_name

                file_names = [f.name for f in sample_files]
                sample_choice = st.sidebar.selectbox("Choose sample", file_names, format_func=format_sample)
                sample_path = sample_dir / sample_choice
                selected_gt = gt_map.get(sample_choice)
                if selected_gt:
                    dme_text = "DME Present" if selected_gt['dme'] > 0 else "No DME"
                    st.sidebar.info(
                        f"**Official Ground Truth for {sample_choice}:**\n"
                        f"- **DR Severity:** Grade {selected_gt['dr']} ({DR_CLASSES.get(selected_gt['dr'], '')})\n"
                        f"- **DME Risk:** Risk {selected_gt['dme']} ({dme_text})"
                    )
            else:
                st.sidebar.warning("No sample images found in directory.")
        else:
            st.sidebar.warning("Selected image directory not found.")

    # Main Area
    col1, col2 = st.columns([1, 1.4])

    image_rgb = None
    image_title = "Fundus Image"

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        image_rgb = np.array(pil_img)
        image_title = uploaded_file.name
    elif sample_path is not None and os.path.exists(sample_path):
        pil_img = Image.open(sample_path).convert("RGB")
        image_rgb = np.array(pil_img)
        image_title = sample_path.name

    if image_rgb is None:
        st.info("👈 Please upload a retinal fundus image or select a sample from the sidebar to begin.")
        return

    # Retinal Fundus Validity Gate (OOD detection)
    is_valid_fundus, validation_msg = validate_fundus_image(image_rgb)
    if not is_valid_fundus:
        st.error(f"⚠️ **Invalid Image Detected:** {validation_msg}")
        st.warning(
            "The uploaded image does not match the optical characteristics of a color retinal fundus photograph. "
            "Please provide a standard dilated fundus camera image to perform automated DR/DME diagnosis."
        )
        with col1:
            st.subheader("📷 Uploaded Image")
            st.image(image_rgb, caption=f"Non-Fundus Input: {image_title}", use_container_width=True)
        return

    with col1:
        st.subheader("📷 Input Retinal Fundus")
        st.image(image_rgb, caption=f"Original: {image_title}", use_container_width=True)

        # Preprocessing preview tabs
        tab_bg, tab_clahe = st.tabs(["Ben Graham Enhancement", "CLAHE Enhancement"])
        with tab_bg:
            bg_preview = preprocess_fundus_image(image_rgb, method="ben_graham")
            st.image(bg_preview, caption="Normalized Color (Ben Graham)", use_container_width=True)
        with tab_clahe:
            clahe_preview = apply_clahe(crop_retina_circle(image_rgb))
            st.image(clahe_preview, caption="Contrast-Enhanced (CLAHE)", use_container_width=True)

    # Run Diagnosis
    with col2:
        st.subheader("🩺 Diagnostic Findings & Triage")

        # Inference computation
        transform = get_transforms("val", img_size=224)
        processed_rgb = preprocess_fundus_image(image_rgb, target_size=(224, 224), method="ben_graham")
        input_tensor = transform(processed_rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            dr_logits = outputs["dr_logits"]
            dme_logits = outputs["dme_logits"]

            dr_probs = torch.softmax(dr_logits, dim=1).cpu().numpy()[0]
            dme_prob = float(torch.sigmoid(dme_logits).cpu().numpy().item())

            # Cumulative disease referral risk: P(Any Retinopathy >= 1) = 1 - P(Grade 0)
            p_any_dr = float(1.0 - dr_probs[0])

            # Clinical Minimal False Negative Triage Rule
            if p_any_dr >= dr_threshold and int(np.argmax(dr_probs)) == 0:
                # Disease probability exceeds clinical screening threshold: flag most prominent lesion grade
                pred_dr = int(1 + np.argmax(dr_probs[1:]))
                dr_conf = float(dr_probs[pred_dr])
            else:
                pred_dr = int(np.argmax(dr_probs))
                dr_conf = float(dr_probs[pred_dr])

            pred_dme = 1 if dme_prob >= dme_threshold else 0
            dme_conf = dme_prob if pred_dme == 1 else (1.0 - dme_prob)

        assessment = get_clinical_assessment(
            dr_grade=pred_dr,
            dr_confidence=dr_conf,
            dme_status=pred_dme,
            dme_confidence=dme_conf,
            referral_risk=p_any_dr,
        )

        # Metric Badges (4 Columns for High Information Density)
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.metric("DR Severity", f"Grade {pred_dr}", f"{DR_CLASSES[pred_dr]}")
            st.progress(dr_conf, text=f"Grade {pred_dr}: {assessment['dr_confidence']}%")
        with mcol2:
            st.metric("DME Status", DME_CLASSES[pred_dme], f"{assessment['dme_confidence']}% conf")
            st.progress(dme_conf, text=f"Confidence: {assessment['dme_confidence']}%")
        with mcol3:
            st.metric("Referral Risk", f"{p_any_dr * 100:.1f}%", f"Threshold: {dr_threshold*100:.0f}%")
            st.progress(min(1.0, p_any_dr), text=f"Active Disease: {p_any_dr * 100:.1f}%")
        with mcol4:
            st.markdown(f"### Triage: <span style='color:{assessment['badge_color']}; font-weight:bold;'>{assessment['risk_level'].upper()}</span>", unsafe_allow_html=True)
            st.caption(f"Follow-up: **{assessment['urgency']}**")

        st.markdown("---")
        st.markdown("#### 📝 Clinical Findings")
        st.write(assessment["explanation"])

        st.markdown("#### 📋 Recommended Clinical Actions")
        for rec in assessment["recommendations"]:
            st.markdown(f"- {rec}")

    # Explainability & Lesion Localization Suite
    st.markdown("---")
    st.subheader("🔍 Explainable AI & Lesion Localization Suite")

    tab_gradcam, tab_lesions = st.tabs([
        "🔥 Standard Grad-CAM Heatmaps",
        "🎯 Weakly-Supervised Lesion Detection (Bounding Boxes & CCA)",
    ])

    with tab_gradcam:
        st.markdown(
            "Baseline Grad-CAM identifies the broad spatial regions influencing multi-task predictions "
            "for Diabetic Retinopathy severity and Diabetic Macular Edema."
        )

        cam_results = gradcam.generate_explanation(
            input_tensor=input_tensor,
            original_rgb=cv2.resize(image_rgb, (224, 224)),
            dr_class=pred_dr,
            dme_class=1,
        )

        cam_col1, cam_col2, cam_col3 = st.columns(3)
        with cam_col1:
            st.image(cv2.resize(image_rgb, (224, 224)), caption="Target Fundus Image", use_container_width=True)
        with cam_col2:
            st.image(cam_results["dr_overlay"], caption=f"DR Focus: {DR_CLASSES[pred_dr]} (Grade {pred_dr})", use_container_width=True)
        with cam_col3:
            st.image(cam_results["dme_overlay"], caption=f"DME Focus: {DME_CLASSES[pred_dme]} (Macula)", use_container_width=True)

        # Grad-CAM Visual Heatmap Legend
        st.markdown("##### 🎨 Grad-CAM Activation Heatmap Legend")
        st.markdown(
            """
            <div style="background: linear-gradient(to right, #000080 0%, #0000FF 20%, #00FFFF 40%, #00FF00 60%, #FFFF00 80%, #FF0000 100%); height: 18px; border-radius: 9px; margin-top: 8px; margin-bottom: 4px; box-shadow: 0 1px 3px rgba(0,0,0,0.2);"></div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; font-weight: 600; color: #4A5568;">
                <span>0.0 (Baseline / Normal Retina)</span>
                <span>0.25 (Vessel Context)</span>
                <span>0.50 (Moderate Activation)</span>
                <span>0.75 (High Attention)</span>
                <span>1.0 (Critical Lesion Hotspot)</span>
            </div>
            <div style="display: flex; gap: 20px; margin-top: 10px; font-size: 12px; flex-wrap: wrap;">
                <div><span style="color:#FF0000; font-weight:bold;">● Red / Orange</span>: Critical Pathological Hotspots (Microaneurysms, Hemorrhages, Hard Exudates, or Foveal Fluid).</div>
                <div><span style="color:#D69E2E; font-weight:bold;">● Yellow / Green</span>: Perilesional transition zones and secondary vascular features.</div>
                <div><span style="color:#3182CE; font-weight:bold;">● Blue / Navy</span>: Normal retinal parenchyma with minimal diagnostic contribution.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_lesions:
        st.markdown(
            "**Multi-Scale Grad-CAM++ with Connected Component Analysis (CCA):** Resolves individual lesion "
            "candidates (microaneurysms, hemorrhages, hard/soft exudates) by fusing multi-depth convolutional features "
            "and computing discrete bounding boxes without any pixel-level training labels."
        )

        orig_h, orig_w = image_rgb.shape[:2]
        dr_wrapper = MultiTaskHeadWrapper(model, target_task="dr")

        # Generate multi-scale fused Grad-CAM++
        with st.spinner("Localizing discrete retinal lesions via Multi-Scale Grad-CAM++..."):
            fused_cam = generate_fused_cam(
                model=dr_wrapper,
                input_tensor=input_tensor,
                target_class=pred_dr,
                target_size=(orig_h, orig_w),
                layer_weights=[0.20, 0.30, 0.50],
            )

            # Segmentation controls
            lcol_ctrl1, lcol_ctrl2 = st.columns(2)
            with lcol_ctrl1:
                min_thresh_input = st.slider(
                    "Adaptive Activation Cutoff Floor",
                    min_value=0.10,
                    max_value=0.50,
                    value=0.22,
                    step=0.02,
                    help="Minimum activation required for a region to be segmented as a lesion candidate.",
                )
            with lcol_ctrl2:
                min_area_input = st.slider(
                    "Minimum Lesion Area (Pixels)",
                    min_value=5,
                    max_value=100,
                    value=20,
                    step=5,
                    help="Filters out single-pixel noise artifacts.",
                )

            # Extract discrete candidates
            loc_results = extract_lesion_candidates(
                fused_cam=fused_cam,
                min_area=min_area_input,
                min_threshold=min_thresh_input,
                apply_circular_mask=True,
            )
            detected_lesions = loc_results["lesion_candidates"]
            num_detected = loc_results["num_lesions"]
            thresh_val = loc_results["threshold_value"]

            # Visual overlay
            bbox_overlay = overlay_lesion_detections(
                rgb_image=image_rgb,
                lesion_candidates=detected_lesions,
                fused_cam=fused_cam,
                alpha=0.30,
                box_color=(0, 255, 128),
                centroid_color=(255, 50, 50),
            )

            lcol1, lcol2, lcol3 = st.columns(3)
            with lcol1:
                st.image(image_rgb, caption=f"Original Input ({orig_w}x{orig_h})", use_container_width=True)
            with lcol2:
                st.image(cv2.resize(fused_cam, (orig_w, orig_h)), caption="Fused Grad-CAM++ Activation Map", use_container_width=True)
            with lcol3:
                st.image(bbox_overlay, caption=f"Detected Lesions ({num_detected} Blobs with BBoxes)", use_container_width=True)

            # Metric badges for lesion localization
            l_mcol1, l_mcol2, l_mcol3, l_mcol4 = st.columns(4)
            with l_mcol1:
                st.metric("Detected Lesions", f"{num_detected} Blobs")
            with l_mcol2:
                st.metric("Otsu Threshold", f"{thresh_val:.3f}")
            with l_mcol3:
                total_lesion_area = sum(c["area"] for c in detected_lesions)
                st.metric("Total Lesion Area", f"{total_lesion_area:,} px")
            with l_mcol4:
                peak_act = max((c["max_activation"] for c in detected_lesions), default=0.0)
                st.metric("Peak Lesion Attention", f"{peak_act * 100:.1f}%")

            # Structured Candidate Inventory Table
            if detected_lesions:
                st.markdown("#### 📋 Discrete Lesion Inventory")
                table_rows = []
                for c in detected_lesions:
                    x, y, bw, bh = c["bounding_box"]
                    cx, cy = c["centroid"]
                    table_rows.append({
                        "Lesion #": f"#{c['lesion_id']}",
                        "Centroid (X, Y)": f"({int(cx)}, {int(cy)})",
                        "Bounding Box (X, Y, W, H)": f"({x}, {y}, {bw}, {bh})",
                        "Area (pixels)": f"{c['area']:,}",
                        "Peak Activation": f"{c['max_activation'] * 100:.1f}%",
                        "Mean Activation": f"{c['mean_activation'] * 100:.1f}%",
                    })

                df_lesions = pd.DataFrame(table_rows)
                st.dataframe(df_lesions, use_container_width=True, hide_index=True)
            else:
                st.info("No significant lesion clusters detected above the activation threshold.")


if __name__ == "__main__":
    main()
