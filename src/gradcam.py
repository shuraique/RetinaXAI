"""RetinaXAI Grad-CAM Explainability Module.

Generates lesion-aware visual attention heatmaps for Diabetic Retinopathy
and Diabetic Macular Edema heads, overlaying them on retinal fundus images.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.model import MultiTaskEfficientNet, MultiTaskHeadWrapper
from src.utils import apply_clahe, crop_retina_circle


class RetinaGradCAM:
    """Grad-CAM generator supporting multi-task heads on retinal fundus images."""

    def __init__(self, model: MultiTaskEfficientNet, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.model.eval()

        # Isolate target conv layer
        self.target_layers = self.model.get_gradcam_target_layer()

        # Create task-specific wrapped models
        self.dr_wrapped = MultiTaskHeadWrapper(self.model, target_task="dr")
        self.dme_wrapped = MultiTaskHeadWrapper(self.model, target_task="dme")

        self.dr_cam = GradCAM(model=self.dr_wrapped, target_layers=self.target_layers)
        self.dme_cam = GradCAM(model=self.dme_wrapped, target_layers=self.target_layers)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        task: str = "dr",
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Compute Grad-CAM heatmap for a given task and class.

        Args:
            input_tensor: Normalized image tensor of shape (1, 3, H, W).
            task: 'dr' or 'dme'.
            target_class: Specific target class index (default: highest predicted class).

        Returns:
            Normalized 2D grayscale heatmap float array in range [0, 1].
        """
        targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
        cam_engine = self.dr_cam if task == "dr" else self.dme_cam

        grayscale_cam = cam_engine(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0, :]

    def generate_explanation(
        self,
        input_tensor: torch.Tensor,
        original_rgb: np.ndarray,
        dr_class: Optional[int] = None,
        dme_class: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Generate Grad-CAM heatmaps and RGB overlays for both DR and DME tasks.

        Args:
            input_tensor: (1, 3, H, W) normalized tensor.
            original_rgb: (H, W, 3) uint8 RGB image.
            dr_class: Target DR grade class index.
            dme_class: Target DME class index (1 for DME present).

        Returns:
            Dictionary containing raw heatmaps and overlaid RGB images.
        """
        h, w = original_rgb.shape[:2]

        # Normalized float image for overlay function [0, 1]
        norm_rgb = original_rgb.astype(np.float32) / 255.0

        # DR Heatmap & Overlay
        dr_map = self.generate_heatmap(input_tensor, task="dr", target_class=dr_class)
        dr_map_resized = cv2.resize(dr_map, (w, h))
        dr_overlay = show_cam_on_image(norm_rgb, dr_map_resized, use_rgb=True)

        # DME Heatmap & Overlay (focus on class 1: DME present)
        target_dme_class = 1 if dme_class is None else dme_class
        dme_map = self.generate_heatmap(input_tensor, task="dme", target_class=target_dme_class)
        dme_map_resized = cv2.resize(dme_map, (w, h))
        dme_overlay = show_cam_on_image(norm_rgb, dme_map_resized, use_rgb=True)

        return {
            "dr_heatmap": dr_map_resized,
            "dr_overlay": dr_overlay,
            "dme_heatmap": dme_map_resized,
            "dme_overlay": dme_overlay,
        }


def save_clinical_explanation_figure(
    original_rgb: np.ndarray,
    dr_overlay: np.ndarray,
    dme_overlay: np.ndarray,
    clinical_info: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Save a multi-panel visual explanation panel formatted for clinical decision support.

    Panels:
    1. Original Fundus Image
    2. CLAHE Preprocessed Image (vessel and lesion enhancement)
    3. DR Attention Map (microaneurysms, hemorrhages)
    4. DME Attention Map (macular center, exudates)
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clahe_rgb = apply_clahe(crop_retina_circle(original_rgb))
    clahe_rgb = cv2.resize(clahe_rgb, (original_rgb.shape[1], original_rgb.shape[0]))

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), dpi=150)

    axes[0].imshow(original_rgb)
    axes[0].set_title("1. Original Fundus", fontsize=12, fontweight="bold", pad=8)
    axes[0].axis("off")

    axes[1].imshow(clahe_rgb)
    axes[1].set_title("2. Contrast-Enhanced (CLAHE)", fontsize=12, fontweight="bold", pad=8)
    axes[1].axis("off")

    dr_label = clinical_info.get("dr_label", "DR")
    dr_conf = clinical_info.get("dr_confidence", 0)
    axes[2].imshow(dr_overlay)
    axes[2].set_title(f"3. DR Focus: {dr_label} ({dr_conf}%)", fontsize=12, fontweight="bold", pad=8)
    axes[2].axis("off")

    dme_label = clinical_info.get("dme_label", "DME")
    dme_conf = clinical_info.get("dme_confidence", 0)
    axes[3].imshow(dme_overlay)
    axes[3].set_title(f"4. DME Focus: {dme_label} ({dme_conf}%)", fontsize=12, fontweight="bold", pad=8)
    axes[3].axis("off")

    risk_level = clinical_info.get("risk_level", "Unknown")
    urgency = clinical_info.get("urgency", "")
    plt.suptitle(
        f"RetinaXAI Multi-Task Diagnosis | Clinical Triage Risk: {risk_level.upper()} [{urgency}]",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return out_path
