"""Standalone Test Script for Weakly-Supervised Lesion Localization.

Compares:
1. Standard Single-Layer Grad-CAM
2. Multi-Scale Fused Grad-CAM++
3. Discrete Lesion Candidate Segmentation & Bounding Box Extraction

Outputs comparison figure to outputs/figures/lesion_localization_comparison.png.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

from src.dataset import get_transforms
from src.gradcam import RetinaGradCAM
from src.lesion_localization import (
    extract_lesion_candidates,
    generate_fused_cam,
    overlay_lesion_detections,
)
from src.model import MultiTaskHeadWrapper, build_model
from src.utils import DR_CLASSES, DME_CLASSES, apply_clahe, crop_retina_circle, preprocess_fundus_image


def parse_args():
    parser = argparse.ArgumentParser(description="Test Weakly-Supervised Lesion Localization")
    parser.add_argument(
        "--image",
        type=str,
        default=str(_PROJECT_ROOT / "data" / "raw" / "IDRiD" / "Test" / "images" / "IDRiD_0004.jpg"),
        help="Path to input fundus image.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(_PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth"),
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_PROJECT_ROOT / "outputs" / "figures" / "lesion_localization_comparison.png"),
        help="Path to save comparison visualization.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="efficientnet_b3",
        help="Model backbone architecture.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Input image resolution for inference.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Running on device: {device.upper()}")

    image_path = Path(args.image)
    if not image_path.exists():
        # Fallback to any available test image if default is missing
        test_dir = _PROJECT_ROOT / "data" / "raw" / "IDRiD" / "Test" / "images"
        if test_dir.exists():
            imgs = list(test_dir.glob("*.jpg"))
            if imgs:
                image_path = imgs[0]
                print(f"[!] Target image not found, defaulting to fallback: {image_path.name}")
            else:
                raise FileNotFoundError(f"No test images found in {test_dir}")
        else:
            raise FileNotFoundError(f"Image not found at {args.image}")

    print(f"[*] Loading image: {image_path.name}")
    pil_img = Image.open(image_path).convert("RGB")
    original_rgb = np.array(pil_img)
    orig_h, orig_w = original_rgb.shape[:2]

    # Load model
    ckpt = args.checkpoint if os.path.exists(args.checkpoint) else None
    print(f"[*] Loading model (checkpoint: {ckpt or 'pretrained ImageNet weights'})...")
    model = build_model(
        backbone_name=args.backbone,
        pretrained=(ckpt is None),
        checkpoint_path=ckpt,
        device=device,
    )
    model.eval()

    # Preprocessing and model inference
    transform = get_transforms("val", img_size=args.img_size)
    processed_rgb = preprocess_fundus_image(original_rgb, target_size=(args.img_size, args.img_size), method="ben_graham")
    input_tensor = transform(processed_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        dr_probs = torch.softmax(outputs["dr_logits"], dim=1).cpu().numpy()[0]
        dme_prob = float(torch.sigmoid(outputs["dme_logits"]).cpu().numpy().item())
        pred_dr = int(np.argmax(dr_probs))
        pred_dme = 1 if dme_prob >= 0.50 else 0

    print(f"[+] Prediction: DR Grade {pred_dr} ({DR_CLASSES[pred_dr]} - {dr_probs[pred_dr]*100:.1f}%), DME {pred_dme} ({DME_CLASSES[pred_dme]} - {dme_prob*100:.1f}%)")

    # Create retina aperture mask for clean visualizations
    retina_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    cv2.circle(retina_mask, (orig_w // 2, orig_h // 2), int(min(orig_h, orig_w) * 0.48), 255, -1)
    norm_orig_rgb = original_rgb.astype(np.float32) / 255.0

    # 1. Old Vanilla Grad-CAM (Single deep layer)
    print("[*] Generating Vanilla Grad-CAM (single late layer)...")
    old_gradcam_engine = RetinaGradCAM(model=model, device=device)
    vanilla_cam = old_gradcam_engine.generate_heatmap(input_tensor=input_tensor, task="dr", target_class=pred_dr)
    vanilla_cam_resized = cv2.resize(vanilla_cam, (orig_w, orig_h))
    vanilla_cam_resized[retina_mask == 0] = 0.0
    vanilla_overlay = show_cam_on_image(norm_orig_rgb, vanilla_cam_resized, use_rgb=True)
    vanilla_overlay[retina_mask == 0] = original_rgb[retina_mask == 0]

    # 2. New Multi-Scale Fused Grad-CAM++
    print("[*] Generating Multi-Scale Fused Grad-CAM++ (3 depths: early + mid + deep)...")
    dr_wrapper = MultiTaskHeadWrapper(model, target_task="dr")
    fused_cam = generate_fused_cam(
        model=dr_wrapper,
        input_tensor=input_tensor,
        target_class=pred_dr,
        target_size=(orig_h, orig_w),
        layer_weights=[0.20, 0.30, 0.50],
    )
    fused_cam_masked = fused_cam.copy()
    fused_cam_masked[retina_mask == 0] = 0.0
    fused_overlay = show_cam_on_image(norm_orig_rgb, fused_cam_masked, use_rgb=True)
    fused_overlay[retina_mask == 0] = original_rgb[retina_mask == 0]

    # 3. Discrete Lesion Candidate Extraction (Adaptive Otsu + CCA)
    print("[*] Extracting discrete lesion candidates via Otsu thresholding & Connected Components...")
    localization_results = extract_lesion_candidates(
        fused_cam=fused_cam_masked,
        min_area=20,
        min_threshold=0.22,
        apply_circular_mask=True,
    )
    num_lesions = localization_results["num_lesions"]
    lesions = localization_results["lesion_candidates"]
    binary_mask = localization_results["binary_mask"]
    thresh_val = localization_results["threshold_value"]

    print(f"[+] Localized {num_lesions} discrete lesion candidates (Otsu cutoff: {thresh_val:.3f}):")
    for cand in lesions[:8]:  # Print first 8
        print(f"    - Lesion #{cand['lesion_id']}: BBox={cand['bounding_box']}, Area={cand['area']}px, Peak Act={cand['max_activation']}")

    # Render bounding box overlay
    lesion_bbox_overlay = overlay_lesion_detections(
        rgb_image=original_rgb,
        lesion_candidates=lesions,
        fused_cam=fused_cam_masked,
        alpha=0.30,
        box_color=(0, 255, 128),
        centroid_color=(255, 50, 50),
    )

    # 4. Generate Multi-Panel Comparison Figure
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clahe_rgb = apply_clahe(crop_retina_circle(original_rgb))
    clahe_rgb = cv2.resize(clahe_rgb, (orig_w, orig_h))

    fig, axes = plt.subplots(1, 5, figsize=(25, 5.2), dpi=160)

    axes[0].imshow(original_rgb)
    axes[0].set_title(f"1. Original Fundus ({image_path.name})", fontsize=11, fontweight="bold", pad=8)
    axes[0].axis("off")

    axes[1].imshow(clahe_rgb)
    axes[1].set_title("2. Contrast-Enhanced (CLAHE)", fontsize=11, fontweight="bold", pad=8)
    axes[1].axis("off")

    axes[2].imshow(vanilla_overlay)
    axes[2].set_title("3. Baseline Grad-CAM\n(Single Deep Layer - Blurred)", fontsize=11, fontweight="bold", pad=8)
    axes[2].axis("off")

    axes[3].imshow(fused_overlay)
    axes[3].set_title("4. Multi-Scale Grad-CAM++\n(Fused 3 Depths - Sharp)", fontsize=11, fontweight="bold", pad=8)
    axes[3].axis("off")

    axes[4].imshow(lesion_bbox_overlay)
    axes[4].set_title(f"5. Localized Lesions ({num_lesions} Blobs)\n[BBoxes + Centroids]", fontsize=11, fontweight="bold", pad=8)
    axes[4].axis("off")

    plt.suptitle(
        f"RetinaXAI Weakly-Supervised Lesion Localization | Prediction: {DR_CLASSES[pred_dr]} ({dr_probs[pred_dr]*100:.1f}%) | Detected Lesions: {num_lesions}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    print(f"\n[SUCCESS] Comparison figure successfully saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
