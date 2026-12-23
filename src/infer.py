"""RetinaXAI Clinical Inference Pipeline.

Runs multi-task predictions for Diabetic Retinopathy severity and Diabetic Macular Edema,
computes Grad-CAM explainability heatmaps, and outputs clinical decision support reports.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import torch

from src.dataset import get_transforms
from src.gradcam import RetinaGradCAM, save_clinical_explanation_figure
from src.model import MultiTaskEfficientNet, build_model
from src.utils import get_clinical_assessment, preprocess_fundus_image


class RetinaXAIInferenceEngine:
    """Inference and decision support runner for RetinaXAI."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        backbone_name: str = "efficientnet_b3",
        device: str = "auto",
        img_size: int = 224,
        preprocessing_method: str = "ben_graham",
    ) -> None:
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.img_size = img_size
        self.preprocessing_method = preprocessing_method
        self.transform = get_transforms("val", img_size=img_size)

        # Load model
        pretrained_backbone = checkpoint_path is None
        self.model = build_model(
            backbone_name=backbone_name,
            pretrained=pretrained_backbone,
            checkpoint_path=checkpoint_path,
            device=self.device,
        )
        self.model.eval()

        # Initialize Grad-CAM
        self.gradcam = RetinaGradCAM(model=self.model, device=self.device)

    def predict(
        self,
        image_input: Union[str, Path, np.ndarray],
        generate_cam: bool = True,
        output_cam_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Run complete inference and clinical assessment on a fundus image.

        Args:
            image_input: Filepath to fundus image, or RGB numpy array.
            generate_cam: Whether to generate and save Grad-CAM visualization.
            output_cam_path: Target path for Grad-CAM figure.

        Returns:
            Dictionary with predictions, probabilities, clinical assessment, and Grad-CAM paths.
        """
        # Read raw image
        if isinstance(image_input, (str, Path)):
            path_str = str(image_input)
            bgr = cv2.imread(path_str)
            if bgr is None:
                raise ValueError(f"Could not load image from {path_str}")
            original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image_id = Path(path_str).stem
        else:
            original_rgb = image_input.copy()
            image_id = "fundus_sample"

        # Preprocess image
        processed_rgb = preprocess_fundus_image(
            original_rgb,
            target_size=(self.img_size, self.img_size),
            method=self.preprocessing_method,
        )

        # Convert to tensor
        input_tensor = self.transform(processed_rgb).unsqueeze(0).to(self.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.model(input_tensor)
            dr_logits = outputs["dr_logits"]
            dme_logits = outputs["dme_logits"]

            dr_probs = torch.softmax(dr_logits, dim=1).cpu().numpy()[0]
            dme_prob = torch.sigmoid(dme_logits).cpu().numpy().item()

            pred_dr_class = int(np.argmax(dr_probs))
            dr_conf = float(dr_probs[pred_dr_class])

            pred_dme_class = 1 if dme_prob >= 0.5 else 0
            dme_conf = dme_prob if pred_dme_class == 1 else (1.0 - dme_prob)

        # Clinical Decision Support Engine
        assessment = get_clinical_assessment(
            dr_grade=pred_dr_class,
            dr_confidence=dr_conf,
            dme_status=pred_dme_class,
            dme_confidence=dme_conf,
        )

        # Add all class probabilities
        assessment["dr_probabilities"] = {f"grade_{i}": round(float(p), 4) for i, p in enumerate(dr_probs)}
        assessment["dme_probability"] = round(float(dme_prob), 4)
        assessment["image_id"] = image_id

        # Generate Grad-CAM Explainability
        if generate_cam:
            cam_explanations = self.gradcam.generate_explanation(
                input_tensor=input_tensor,
                original_rgb=cv2.resize(original_rgb, (self.img_size, self.img_size)),
                dr_class=pred_dr_class,
                dme_class=1,  # Highlight macular risk
            )

            if output_cam_path is None:
                output_cam_path = Path("outputs/gradcam_samples") / f"{image_id}_gradcam.png"

            saved_path = save_clinical_explanation_figure(
                original_rgb=cv2.resize(original_rgb, (self.img_size, self.img_size)),
                dr_overlay=cam_explanations["dr_overlay"],
                dme_overlay=cam_explanations["dme_overlay"],
                clinical_info=assessment,
                output_path=output_cam_path,
            )
            assessment["gradcam_figure"] = str(saved_path)

        return assessment


def print_clinical_report(result: Dict[str, Any]) -> None:
    """Pretty-print the clinical report card to console."""
    sep = "=" * 70
    print("\n" + sep)
    print(" " * 20 + "RETINAXAI CLINICAL REPORT")
    print(sep)
    print(f" Image ID          : {result.get('image_id', 'N/A')}")
    print(f" DR Diagnosis      : Grade {result['dr_grade']} - {result['dr_label']} ({result['dr_confidence']}%)")
    print(f" DME Diagnosis     : {result['dme_label']} ({result['dme_confidence']}%)")
    print(f" Clinical Risk     : {result['risk_level'].upper()} [{result['urgency']}]")
    print("-" * 70)
    print(" CLINICAL FINDINGS :")
    print(f" {result['explanation']}")
    print("-" * 70)
    print(" RECOMMENDED ACTIONS:")
    for idx, rec in enumerate(result["recommendations"], 1):
        print(f"  {idx}. {rec}")
    if "gradcam_figure" in result:
        print("-" * 70)
        print(f" Grad-CAM Visual   : {result['gradcam_figure']}")
    print(sep + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RetinaXAI Clinical Inference")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input fundus image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--backbone", type=str, default="efficientnet_b3", help="Backbone model name")
    parser.add_argument("--output_cam", type=str, default=None, help="Path to save Grad-CAM figure")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--json", action="store_true", help="Print raw JSON output")

    args = parser.parse_args()

    engine = RetinaXAIInferenceEngine(
        checkpoint_path=args.checkpoint,
        backbone_name=args.backbone,
        device=args.device,
    )

    result = engine.predict(
        image_input=args.image_path,
        generate_cam=True,
        output_cam_path=args.output_cam,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_clinical_report(result)


if __name__ == "__main__":
    main()
