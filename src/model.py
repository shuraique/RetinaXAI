"""RetinaXAI Multi-Task EfficientNet Architecture.

Shared convolutional backbone for simultaneous Diabetic Retinopathy (5-class)
and Diabetic Macular Edema (binary) detection, with Grad-CAM hook support.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import timm
import torch
import torch.nn as nn


class MultiTaskEfficientNet(nn.Module):
    """Multi-Task Deep Learning model for joint DR severity and DME prediction.

    Uses an EfficientNet backbone (e.g., EfficientNet-B3) pretrained on ImageNet
    as a shared feature extractor, with dual specialized prediction heads.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b3",
        pretrained: bool = True,
        num_dr_classes: int = 5,
        dropout_rate: float = 0.3,
    ) -> None:
        """Initialize MultiTaskEfficientNet.

        Args:
            backbone_name: Name of timm model (e.g. 'efficientnet_b0', 'efficientnet_b3').
            pretrained: Whether to load ImageNet pre-trained weights.
            num_dr_classes: Number of DR severity classes (default: 5).
            dropout_rate: Dropout probability for classification heads.
        """
        super().__init__()
        self.backbone_name = backbone_name
        self.num_dr_classes = num_dr_classes

        # Create backbone without classification head (num_classes=0 outputs pooled feature vector)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=dropout_rate,
        )

        # Retrieve feature dimension
        self.num_features = self.backbone.num_features

        # Shared projection & regularizer
        self.dropout = nn.Dropout(p=dropout_rate)

        # Head 1: Diabetic Retinopathy (5 classes: 0=No DR to 4=PDR)
        self.dr_head = nn.Sequential(
            nn.Linear(self.num_features, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(256, num_dr_classes),
        )

        # Head 2: Diabetic Macular Edema (Binary: 0=No DME, 1=DME Present)
        self.dme_head = nn.Sequential(
            nn.Linear(self.num_features, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(128, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pass input through backbone to obtain global pooled representation."""
        feats = self.backbone(x)  # Shape: (B, num_features)
        return feats

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for multi-task predictions.

        Args:
            x: Retinal image batch tensor of shape (B, 3, H, W).

        Returns:
            Dictionary with:
            - 'dr_logits': Raw logits for DR severity of shape (B, 5).
            - 'dme_logits': Raw logit for DME detection of shape (B,).
            - 'features': Pooled feature embeddings of shape (B, num_features).
        """
        features = self.extract_features(x)
        features_dropped = self.dropout(features)

        dr_logits = self.dr_head(features_dropped)
        dme_logits = self.dme_head(features_dropped).squeeze(-1)

        return {
            "dr_logits": dr_logits,
            "dme_logits": dme_logits,
            "features": features,
        }

    def get_gradcam_target_layer(self) -> List[nn.Module]:
        """Return the optimal final convolutional layer for Grad-CAM visualization."""
        if hasattr(self.backbone, "conv_head"):
            return [self.backbone.conv_head]
        elif hasattr(self.backbone, "act2"):
            return [self.backbone.act2]
        elif hasattr(self.backbone, "blocks"):
            return [self.backbone.blocks[-1]]
        else:
            # Fallback to the last child module with conv
            convs = [m for m in self.backbone.modules() if isinstance(m, nn.Conv2d)]
            if convs:
                return [convs[-1]]
            raise AttributeError("Unable to automatically detect final Conv2d layer in backbone.")


class MultiTaskHeadWrapper(nn.Module):
    """Wrapper module enabling Grad-CAM tools to isolate a specific task head.

    Grad-CAM packages typically expect a model that maps (B, C, H, W) -> (B, num_classes).
    This wrapper isolates either the DR head or DME head.
    """

    def __init__(self, model: MultiTaskEfficientNet, target_task: str = "dr") -> None:
        super().__init__()
        self.model = model
        self.target_task = target_task.lower()
        if self.target_task not in ["dr", "dme"]:
            raise ValueError(f"target_task must be 'dr' or 'dme', got: {target_task}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if self.target_task == "dr":
            return out["dr_logits"]
        else:
            # For DME, convert binary logit to 2-class logits [logit_0, logit_1]
            logit_1 = out["dme_logits"].unsqueeze(-1)
            logit_0 = -logit_1
            return torch.cat([logit_0, logit_1], dim=-1)


def build_model(
    backbone_name: str = "efficientnet_b3",
    pretrained: bool = True,
    num_dr_classes: int = 5,
    dropout_rate: float = 0.3,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> MultiTaskEfficientNet:
    """Instantiate and optionally load checkpoint weights for MultiTaskEfficientNet."""
    model = MultiTaskEfficientNet(
        backbone_name=backbone_name,
        pretrained=pretrained,
        num_dr_classes=num_dr_classes,
        dropout_rate=dropout_rate,
    )
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {checkpoint_path}")

    model.to(device)
    return model
