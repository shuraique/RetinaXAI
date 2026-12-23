"""RetinaXAI Clinical Medical Workstation Server.

High-performance Flask API backend serving:
1. Multi-Task EfficientNet-B3 Diabetic Retinopathy & Macular Edema Inference
2. Dual-Task Grad-CAM Attention Heatmaps
3. Multi-Scale Fused Grad-CAM++ & Lesion Bounding Box Extraction
4. Clinical Decision Support Triage Engine
5. IDRiD Sample Case Repository & Testing Cohort Ground Truths
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image

from src.dataset import get_transforms
from src.gradcam import RetinaGradCAM
from src.lesion_localization import (
    extract_lesion_candidates,
    extract_retina_tissue_mask,
    generate_fused_cam,
    overlay_lesion_detections,
)
from src.model import MultiTaskHeadWrapper, build_model
from src.utils import (
    DME_CLASSES,
    DR_CLASSES,
    apply_clahe,
    ben_graham_preprocessing,
    crop_retina_circle,
    get_clinical_assessment,
    preprocess_fundus_image,
    validate_fundus_image,
)

app = Flask(__name__, static_folder="web", static_url_path="")

# Global Model & Grad-CAM instances
MODEL: Optional[Any] = None
GRADCAM_ENGINE: Optional[RetinaGradCAM] = None
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = str(_PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth")
TEST_IMAGES_DIR = _PROJECT_ROOT / "data" / "raw" / "IDRiD" / "Test" / "images"
GROUNDTRUTHS_CSV = (
    _PROJECT_ROOT / "data" / "raw" / "Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv"
)

# Cached Ground Truth Dictionary
GT_LABELS: Dict[str, Dict[str, Any]] = {}


def load_ground_truths() -> None:
    """Load official IDRiD testing labels into memory if available."""
    global GT_LABELS
    if GROUNDTRUTHS_CSV.exists():
        try:
            df = pd.read_csv(GROUNDTRUTHS_CSV)
            # Standardize column names
            col_img = "Image name" if "Image name" in df.columns else df.columns[0]
            col_dr = "Retinopathy grade" if "Retinopathy grade" in df.columns else df.columns[1]
            col_dme = "Risk of macular edema " if "Risk of macular edema " in df.columns else (
                "Risk of macular edema" if "Risk of macular edema" in df.columns else df.columns[2]
            )
            for _, row in df.iterrows():
                img_name = str(row[col_img]).strip()
                dr_val = int(row[col_dr]) if not pd.isna(row[col_dr]) else 0
                dme_raw = int(row[col_dme]) if not pd.isna(row[col_dme]) else 0
                dme_binary = 1 if dme_raw > 0 else 0
                GT_LABELS[img_name] = {
                    "dr_grade": dr_val,
                    "dr_label": DR_CLASSES.get(dr_val, f"Grade {dr_val}"),
                    "dme_raw": dme_raw,
                    "dme_status": dme_binary,
                    "dme_label": DME_CLASSES.get(dme_binary, "No DME"),
                }
        except Exception as e:
            print(f"[!] Warning: Could not parse ground truth CSV: {e}")


def init_model() -> None:
    """Initialize the multi-task model and Grad-CAM engine once on startup."""
    global MODEL, GRADCAM_ENGINE
    ckpt = CHECKPOINT_PATH if os.path.exists(CHECKPOINT_PATH) else None
    print(f"[*] Initializing RetinaXAI Core on {DEVICE.upper()} (Checkpoint: {ckpt or 'ImageNet'})...")
    MODEL = build_model(
        backbone_name="efficientnet_b3",
        pretrained=(ckpt is None),
        checkpoint_path=ckpt,
        device=DEVICE,
    )
    MODEL.eval()
    GRADCAM_ENGINE = RetinaGradCAM(model=MODEL, device=DEVICE)
    load_ground_truths()
    print("[+] Model and Grad-CAM initialized successfully.")


def encode_image_to_base64(img_rgb: np.ndarray, format: str = "JPEG", quality: int = 90) -> str:
    """Convert RGB numpy array to base64 data URI string."""
    pil_img = Image.fromarray(img_rgb)
    buffered = io.BytesIO()
    if format.upper() == "JPEG":
        pil_img.save(buffered, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        pil_img.save(buffered, format="PNG")
        mime = "image/png"
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


# --------------------------------------------------------------------------
# API Routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve main medical imaging workstation UI."""
    return send_from_directory("web", "index.html")


@app.route("/api/status", methods=["GET"])
def get_status():
    """Return system readiness, hardware device, and model checkpoint info."""
    return jsonify({
        "status": "online",
        "system": "RetinaXAI Clinical Medical Workstation",
        "version": "2.4.0",
        "device": DEVICE.upper(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "model": "MultiTaskEfficientNet-B3 (PyTorch)",
        "checkpoint_loaded": os.path.exists(CHECKPOINT_PATH),
        "total_test_samples": len(list(TEST_IMAGES_DIR.glob("*.jpg"))) if TEST_IMAGES_DIR.exists() else 0,
    })


@app.route("/api/samples", methods=["GET"])
def list_samples():
    """Return curated sample cases spanning all clinical DR grades and DME states."""
    samples = []
    
    # Representative sample IDs from authentic IDRiD test set
    curated_cases = [
        {"id": "IDRiD_0001", "name": "Case 01 — Grade 2 Moderate NPDR + DME Present", "file": "IDRiD_0001.jpg"},
        {"id": "IDRiD_0004", "name": "Case 02 — Grade 2 Moderate NPDR (Microaneurysms/Exudates)", "file": "IDRiD_0004.jpg"},
        {"id": "IDRiD_0016", "name": "Case 03 — Grade 0 Healthy Retinal Parenchyma", "file": "IDRiD_0016.jpg"},
        {"id": "IDRiD_0028", "name": "Case 04 — Grade 0 Normal Fundus / Intact Macula", "file": "IDRiD_0028.jpg"},
        {"id": "IDRiD_0055", "name": "Case 05 — Grade 3 Severe NPDR with Macular Edema", "file": "IDRiD_0055.jpg"},
        {"id": "IDRiD_0100", "name": "Case 06 — Grade 4 Proliferative Diabetic Retinopathy", "file": "IDRiD_0100.jpg"},
        {"id": "IDRiD_0107", "name": "Case 07 — Grade 1 Mild NPDR (Early Microaneurysms)", "file": "IDRiD_0107.jpg"},
        {"id": "IDRiD_0130", "name": "Case 08 — Grade 3 Severe Ischemic Retinopathy", "file": "IDRiD_0130.jpg"},
    ]

    for case in curated_cases:
        gt_info = GT_LABELS.get(case["id"], {
            "dr_grade": "Unknown",
            "dr_label": "N/A",
            "dme_status": 0,
            "dme_label": "N/A",
        })
        samples.append({
            "id": case["id"],
            "title": case["name"],
            "filename": case["file"],
            "ground_truth": gt_info,
            "thumbnail_url": f"/api/sample-image/{case['file']}",
        })

    return jsonify({"samples": samples})


@app.route("/api/sample-image/<filename>", methods=["GET"])
def get_sample_image(filename: str):
    """Serve authentic test fundus scan."""
    safe_name = Path(filename).name
    img_path = TEST_IMAGES_DIR / safe_name
    if not img_path.exists():
        return jsonify({"error": "Image not found"}), 404
    return send_file(str(img_path), mimetype="image/jpeg")


@app.route("/api/analyze", methods=["POST"])
def analyze_image():
    """Execute complete multi-task clinical inference and explainability suite."""
    if MODEL is None or GRADCAM_ENGINE is None:
        init_model()

    original_rgb: Optional[np.ndarray] = None
    case_id = "Uploaded_Scan"
    gt_info = None

    # Handle sample ID selection or direct file upload
    if request.is_json:
        data = request.get_json()
        sample_file = data.get("sample_file") or data.get("filename")
        if sample_file:
            safe_name = Path(sample_file).name
            img_path = TEST_IMAGES_DIR / safe_name
            if not img_path.exists():
                return jsonify({"error": f"Sample image {safe_name} not found"}), 404
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                return jsonify({"error": "Failed to decode sample image"}), 400
            original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            case_id = Path(safe_name).stem
            gt_info = GT_LABELS.get(case_id)
            triage_policy = data.get("triage_policy", "screening")
        else:
            return jsonify({"error": "No image or sample_file specified"}), 400
    elif "file" in request.files:
        uploaded_file = request.files["file"]
        if uploaded_file.filename == "":
            return jsonify({"error": "Empty filename"}), 400
        file_bytes = uploaded_file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is None:
            return jsonify({"error": "Uploaded file is not a valid image"}), 400
        original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        case_id = Path(uploaded_file.filename).stem or "Uploaded_Scan"
        triage_policy = request.form.get("triage_policy", "screening")
    else:
        return jsonify({"error": "No image payload provided"}), 400

    orig_h, orig_w = original_rgb.shape[:2]

    # Validate Fundus optical chromatic signature
    is_valid_fundus, validation_msg = validate_fundus_image(original_rgb)

    if not is_valid_fundus:
        raw_b64 = encode_image_to_base64(original_rgb, quality=85)
        return jsonify({
            "case_id": case_id,
            "status": "invalid_image",
            "image_metadata": {
                "resolution": f"{orig_w} x {orig_h}",
                "is_valid_fundus": False,
                "validation_message": validation_msg,
                "field_of_view": "Non-Retinal Field / Invalid Scan",
            },
            "ground_truth": gt_info,
            "diagnosis": {
                "dr_grade": -1,
                "dr_label": "Invalid Image / Non-Fundus",
                "dr_confidence": 0.0,
                "dr_distribution": [
                    {"grade": i, "label": DR_CLASSES[i], "probability": 0.0}
                    for i in range(5)
                ],
                "dme_status": -1,
                "dme_label": "Diagnostic Staging Suspended",
                "dme_probability": 0.0,
                "referral_risk": 0.0,
            },
            "triage": {
                "risk_level": "Image Quality Reject",
                "urgency": "Diagnostic Staging Suspended",
                "badge_color": "#ef4444",
                "explanation": f"Automated AI staging suspended: The uploaded image failed retinal validity gatekeeping ({validation_msg}). Automated diagnostic inference is strictly restricted to valid retinal fundus photographs adhering to ISO 10940 standards.",
                "recommendations": [
                    "Upload a valid retinal fundus photograph with clear choroidal illumination.",
                    "Ensure adequate pupillary dilation and optical alignment without severe artifact or non-retinal subject matter.",
                    "Verify image file format and color profile."
                ],
                "policy": triage_policy,
            },
            "lesion_localization": {
                "num_lesions": 0,
                "otsu_cutoff": 0.0,
                "total_area_px": 0,
                "peak_attention_pct": 0.0,
                "type_breakdown": {},
                "candidates": [],
                "detected_lesions": [],
            },
            "images": {
                "original": raw_b64,
                "clahe": raw_b64,
                "ben_graham": raw_b64,
                "dr_gradcam": raw_b64,
                "dme_gradcam": raw_b64,
                "fused_cam_heatmap": raw_b64,
                "lesion_detections": raw_b64,
            },
        })

    # Preprocessing
    processed_rgb = preprocess_fundus_image(
        original_rgb,
        target_size=(224, 224),
        method="ben_graham",
    )
    clahe_rgb = apply_clahe(crop_retina_circle(original_rgb))
    clahe_resized = cv2.resize(clahe_rgb, (orig_w, orig_h))
    ben_graham_rgb = ben_graham_preprocessing(original_rgb)
    ben_graham_resized = cv2.resize(ben_graham_rgb, (orig_w, orig_h))

    # PyTorch Model Forward Pass
    transform = get_transforms("val", img_size=224)
    input_tensor = transform(processed_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = MODEL(input_tensor)
        dr_probs = torch.softmax(outputs["dr_logits"], dim=1).cpu().numpy()[0]
        dme_prob = float(torch.sigmoid(outputs["dme_logits"]).cpu().numpy().item())

    # Triage policy thresholds
    if triage_policy == "screening":
        dr_threshold, dme_threshold = 0.30, 0.35
    elif triage_policy == "balanced":
        dr_threshold, dme_threshold = 0.45, 0.45
    else:  # High specificity
        dr_threshold, dme_threshold = 0.60, 0.60

    p_any_dr = float(1.0 - dr_probs[0])
    if p_any_dr >= dr_threshold and int(np.argmax(dr_probs)) == 0:
        pred_dr = int(np.argmax(dr_probs[1:])) + 1
        dr_conf = float(dr_probs[pred_dr])
    else:
        pred_dr = int(np.argmax(dr_probs))
        dr_conf = float(dr_probs[pred_dr])

    pred_dme = 1 if dme_prob >= dme_threshold else 0
    dme_conf = dme_prob if pred_dme == 1 else (1.0 - dme_prob)

    # Clinical Decision Engine Assessment
    assessment = get_clinical_assessment(
        dr_grade=pred_dr,
        dr_confidence=dr_conf,
        dme_status=pred_dme,
        dme_confidence=dme_conf,
        referral_risk=p_any_dr,
    )

    # Extract accurate illuminated retinal tissue mask (excludes black margin and camera border artifacts)
    tissue_mask = extract_retina_tissue_mask(original_rgb, margin_erode_pct=0.035)

    # 1. Standard Grad-CAM (DR & DME)
    cam_results = GRADCAM_ENGINE.generate_explanation(
        input_tensor=input_tensor,
        original_rgb=original_rgb,
        dr_class=pred_dr,
        dme_class=1,
    )

    # Mask Grad-CAM overlays outside the illuminated retinal tissue
    dr_overlay = cam_results["dr_overlay"]
    dme_overlay = cam_results["dme_overlay"]
    dr_overlay[tissue_mask == 0] = original_rgb[tissue_mask == 0]
    dme_overlay[tissue_mask == 0] = original_rgb[tissue_mask == 0]

    # 2. Multi-Scale Fused Grad-CAM++
    dr_wrapper = MultiTaskHeadWrapper(MODEL, target_task="dr")
    fused_cam = generate_fused_cam(
        model=dr_wrapper,
        input_tensor=input_tensor,
        target_class=pred_dr,
        target_size=(orig_h, orig_w),
        layer_weights=[0.20, 0.30, 0.50],
    )

    # Mask CAM outside retinal tissue
    fused_cam_masked = fused_cam.copy()
    fused_cam_masked[tissue_mask == 0] = 0.0

    # 3. Discrete Lesion Extraction with Multi-Class Clinical Taxonomy & Explanations
    localization_results = extract_lesion_candidates(
        fused_cam=fused_cam_masked,
        rgb_image=original_rgb,
        min_area=20,
        max_area_ratio=0.15,
        min_threshold=0.25,
        tissue_mask=tissue_mask,
        apply_circular_mask=True,
    )
    detected_lesions = localization_results["lesion_candidates"]
    num_detected = localization_results["num_lesions"]
    thresh_val = localization_results["threshold_value"]

    # Render color-coded bounding box overlay strictly inside illuminated retinal tissue
    bbox_overlay = overlay_lesion_detections(
        rgb_image=original_rgb,
        lesion_candidates=detected_lesions,
        fused_cam=fused_cam_masked,
        tissue_mask=tissue_mask,
        alpha=0.30,
    )

    # Build Grad-CAM JET heatmap only
    fused_cam_uint8 = np.uint8(255 * np.clip(fused_cam_masked, 0.0, 1.0))
    heatmap_bgr = cv2.applyColorMap(fused_cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_rgb[tissue_mask == 0] = [0, 0, 0]

    # Compute lesion taxonomy summary counts
    type_counts: Dict[str, int] = {}
    for c in detected_lesions:
        t_name = c.get("name", "Lesion")
        type_counts[t_name] = type_counts.get(t_name, 0) + 1

    # Convert images to base64 for immediate front-end rendering
    images_payload = {
        "original": encode_image_to_base64(original_rgb, quality=85),
        "clahe": encode_image_to_base64(clahe_resized, quality=85),
        "ben_graham": encode_image_to_base64(ben_graham_resized, quality=85),
        "dr_gradcam": encode_image_to_base64(dr_overlay, quality=85),
        "dme_gradcam": encode_image_to_base64(dme_overlay, quality=85),
        "fused_cam_heatmap": encode_image_to_base64(heatmap_rgb, quality=85),
        "lesion_detections": encode_image_to_base64(bbox_overlay, quality=85),
    }

    # Format probability distribution
    dr_distribution = [
        {"grade": i, "label": DR_CLASSES[i], "probability": round(float(dr_probs[i]) * 100, 2)}
        for i in range(5)
    ]

    response_data = {
        "case_id": case_id,
        "image_metadata": {
            "resolution": f"{orig_w} x {orig_h}",
            "is_valid_fundus": is_valid_fundus,
            "validation_message": validation_msg,
            "field_of_view": "50° Digital Fundus Field",
        },
        "ground_truth": gt_info,
        "diagnosis": {
            "dr_grade": pred_dr,
            "dr_label": DR_CLASSES[pred_dr],
            "dr_confidence": round(float(dr_conf) * 100, 2),
            "dr_distribution": dr_distribution,
            "dme_status": pred_dme,
            "dme_label": DME_CLASSES[pred_dme],
            "dme_probability": round(float(dme_prob) * 100, 2),
            "referral_risk": round(float(p_any_dr) * 100, 2),
        },
        "triage": {
            "risk_level": assessment["risk_level"],
            "urgency": assessment["urgency"],
            "badge_color": assessment["badge_color"],
            "explanation": assessment["explanation"],
            "recommendations": assessment["recommendations"],
            "policy": triage_policy,
        },
        "lesion_localization": {
            "num_lesions": num_detected,
            "otsu_cutoff": thresh_val,
            "total_area_px": sum(c["area"] for c in detected_lesions),
            "peak_attention_pct": round(float(max((c["max_activation"] for c in detected_lesions), default=0.0)) * 100, 1),
            "type_breakdown": type_counts,
            "candidates": detected_lesions,
        },
        "images": images_payload,
    }

    return jsonify(response_data)


if __name__ == "__main__":
    init_model()
    port = int(os.environ.get("PORT", 5000))
    print(f"[*] RetinaXAI Medical Workstation server running at: http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
