"""RetinaXAI Weakly-Supervised Lesion Localization Module.

Implements advanced Grad-CAM++ algorithms and multi-layer feature fusion
to localize fine-grained retinal lesions (e.g. microaneurysms, hemorrhages,
hard/soft exudates) from the trained MultiTaskEfficientNet classifier.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import MultiTaskEfficientNet, MultiTaskHeadWrapper


class GradCAMPlusPlus:
    """Grad-CAM++ (Chattopadhay et al., 2018) implementation with hook-based gradient extraction.

    Grad-CAM++ addresses key limitations of standard Grad-CAM:
    1. Multiple occurrences: Standard Grad-CAM averages gradients uniformly across
       the feature map via GAP, which dilutes weights when multiple distinct lesions
       appear in different retinal quadrants. Grad-CAM++ uses a pixel-wise weighted
       combination of positive gradients.
    2. Precise localization: Higher-order derivatives (2nd and 3rd order) weight each
       spatial location individually according to its non-linear contribution to the score.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        """Initialize Grad-CAM++ hooks.

        Args:
            model: PyTorch model (e.g. MultiTaskHeadWrapper or nn.Module).
            target_layer: Target convolutional layer to extract feature maps and gradients from.
        """
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.hook_handles: List[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on target convolutional layer."""
        def forward_hook(module: nn.Module, input: Any, output: torch.Tensor) -> None:
            # Capture feature activations A^k: shape (B, C, H, W)
            self.activations = output.detach()

        def backward_hook(module: nn.Module, grad_input: Any, grad_output: Tuple[torch.Tensor, ...]) -> None:
            # Capture output gradients dY/dA^k: shape (B, C, H, W)
            self.gradients = grad_output[0].detach()

        h_fwd = self.target_layer.register_forward_hook(forward_hook)
        h_bwd = self.target_layer.register_full_backward_hook(backward_hook)
        self.hook_handles = [h_fwd, h_bwd]

    def remove_hooks(self) -> None:
        """Clean up hook handles to prevent memory leaks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Compute Grad-CAM++ heatmap for the input tensor and target class.

        Args:
            input_tensor: Input image tensor of shape (1, 3, H, W).
            target_class: Target class index. If None, highest predicted class is used.

        Returns:
            Normalized 2D float heatmap in range [0, 1] with shape (H_feat, W_feat).
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)  # (1, num_classes)
        if target_class is None:
            target_class = int(output.argmax(dim=-1).item())

        score = output[0, target_class]
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Failed to capture activations or gradients. Ensure layer hook executed.")

        # A^k: Feature maps of shape (1, C, H, W)
        # g^k = dY^c / dA^k: Gradients of shape (1, C, H, W)
        A = self.activations
        g = self.gradients

        # -------------------------------------------------------------------------
        # Grad-CAM++ Weight Computation Formula:
        #
        # In Vanilla Grad-CAM:
        #   w_k^c = (1 / Z) * sum_{i,j} (dY^c / dA_{i,j}^k)
        #   -> Problem: Standard average pooling gives uniform weight to all pixels,
        #      washing out multiple separate lesion instances and small punctate spots.
        #
        # In Grad-CAM++:
        #   w_k^c = sum_{i,j} alpha_{i,j}^{kc} * ReLU(dY^c / dA_{i,j}^k)
        #   where alpha_{i,j}^{kc} is a spatial weight derived from 2nd and 3rd order derivatives:
        #   alpha_{i,j}^{kc} = (g^2) / [ 2*(g^2) + sum_{a,b}(A_{a,b} * g^3) + eps ]
        # -------------------------------------------------------------------------

        # Step 1: 1st, 2nd, and 3rd powers of first-order gradients
        # Non-zero gradient elements represent active directional evidence for target class.
        g_2 = torch.pow(g, 2)
        g_3 = torch.pow(g, 3)

        # Step 2: Spatial denominator sum: sum_{a,b} A_{a,b}^k * (g_{a,b}^k)^3
        # This penalizes/normalizes channels where huge activations overwhelm smaller, sharp activations.
        spatial_sum = torch.sum(A * g_3, dim=(2, 3), keepdim=True)

        # Step 3: Compute spatial weighting alpha_{i,j}^{kc}
        # A small epsilon (1e-7) prevents division by zero in zero-gradient or flat regions.
        eps = 1e-7
        denom = 2.0 * g_2 + spatial_sum
        denom = torch.where(denom != 0.0, denom, torch.full_like(denom, eps))
        alpha = g_2 / denom

        # Step 4: Alpha-weighted positive gradient accumulation
        # In Vanilla Grad-CAM, negative gradients are averaged in during GAP unless filtered after.
        # Grad-CAM++ applies ReLU directly to gradients to isolate exclusively POSITIVE evidence.
        positive_gradients = F.relu(g)
        weights = torch.sum(alpha * positive_gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Step 5: Linear combination of feature maps weighted by w_k^c
        cam = torch.sum(weights * A, dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # Discard negative contributions

        # Normalize CAM to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


def grad_cam_plusplus(
    model: nn.Module,
    target_layer: Union[nn.Module, List[nn.Module]],
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """Drop-in functional Grad-CAM++ generator.

    Args:
        model: PyTorch model or task head wrapper (e.g. MultiTaskHeadWrapper).
        target_layer: Target conv layer (or list containing the layer) to hook.
        input_tensor: (1, 3, H, W) normalized image tensor.
        target_class: Target class index. If None, uses model's argmax prediction.

    Returns:
        2D numpy array heatmap float in range [0, 1].
    """
    layer = target_layer[0] if isinstance(target_layer, (list, tuple)) else target_layer
    cam_engine = GradCAMPlusPlus(model=model, target_layer=layer)
    try:
        heatmap = cam_engine(input_tensor=input_tensor, target_class=target_class)
    finally:
        cam_engine.remove_hooks()
    return heatmap


def get_multiscale_target_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Extract multi-scale convolutional layers across different depths of the EfficientNet backbone.

    Depth Stages Extracted:
    1. Early Stage (e.g. Block 2): Low-level spatial resolution (~64x64 for 512x512 input),
       capturing microvascular details, tiny punctate microaneurysms, and fine lesion edges.
    2. Mid Stage (e.g. Block 4): Mid-level feature representations (~32x32), capturing
       exudate clusters, blot hemorrhages, and focal edema patches.
    3. Deep Stage (conv_head): Semantic context (~16x16), provides global class discrimination
       and suppresses false-positive vascular artifacts.

    Args:
        model: MultiTaskEfficientNet or MultiTaskHeadWrapper instance.

    Returns:
        List of tuples: (stage_name, layer_module).
    """
    # Unwrap MultiTaskHeadWrapper if passed
    underlying_model = model.model if hasattr(model, "model") else model
    backbone = underlying_model.backbone if hasattr(underlying_model, "backbone") else underlying_model

    layers: List[Tuple[str, nn.Module]] = []

    if hasattr(backbone, "blocks") and len(backbone.blocks) >= 6:
        # Block 2 (Stage 3): Early-mid resolution
        layers.append(("early_stage", backbone.blocks[2][-1]))
        # Block 4 (Stage 5): Mid-deep resolution
        layers.append(("mid_stage", backbone.blocks[4][-1]))
    elif hasattr(backbone, "blocks") and len(backbone.blocks) >= 3:
        layers.append(("early_stage", backbone.blocks[0][-1]))
        layers.append(("mid_stage", backbone.blocks[len(backbone.blocks) // 2][-1]))

    # Final deepest conv layer
    if hasattr(backbone, "conv_head"):
        layers.append(("deep_stage", backbone.conv_head))
    elif hasattr(backbone, "act2"):
        layers.append(("deep_stage", backbone.act2))
    elif hasattr(backbone, "blocks"):
        layers.append(("deep_stage", backbone.blocks[-1][-1]))
    else:
        # Fallback to last conv module
        convs = [m for m in backbone.modules() if isinstance(m, nn.Conv2d)]
        if convs:
            layers.append(("deep_stage", convs[-1]))

    return layers


def fuse_multiscale_cams(
    cam_maps: List[np.ndarray],
    target_size: Tuple[int, int],
    layer_weights: Optional[List[float]] = None,
) -> np.ndarray:
    """Fuse multi-scale Grad-CAM++ activation maps into a single high-resolution lesion map.

    Fusion Choice & Rationale:
    -------------------------
    1. Bilinear Upsampling to Unified Spatial Grid (target_size: H x W):
       Each raw CAM has a different spatial resolution (e.g., 64x64, 32x32, 16x16).
       We bilinearly interpolate all CAMs up to the full image dimensions (H, W).

    2. Normalized Weighted Linear Combination:
       - Deep layer (weight ~0.50): Provides high semantic confidence and acts as a global
         gate that suppresses non-lesion background textures.
       - Mid layer (weight ~0.30): Captures localized lesion groups (exudates, cotton wool spots).
       - Early layer (weight ~0.20): Restores sharp boundaries and fine-grained localization
         for tiny microaneurysms and dot hemorrhages.
       Equation:
         CAM_fused = (w_early * CAM_early + w_mid * CAM_mid + w_deep * CAM_deep) / sum(w)

    3. Min-Max Re-normalization:
       Ensures the fused activation distribution spans [0, 1] cleanly for downstream thresholding.

    Args:
        cam_maps: List of 2D numpy arrays [CAM_early, CAM_mid, CAM_deep].
        target_size: Desired output dimensions as (height, width).
        layer_weights: Importance weights for each layer (defaults to [0.2, 0.3, 0.5]).

    Returns:
        2D numpy array float heatmap in range [0, 1] of shape target_size.
    """
    if not cam_maps:
        raise ValueError("cam_maps list cannot be empty.")

    h, w = target_size
    num_maps = len(cam_maps)

    if layer_weights is None:
        if num_maps == 3:
            layer_weights = [0.2, 0.3, 0.5]
        elif num_maps == 2:
            layer_weights = [0.35, 0.65]
        else:
            layer_weights = [1.0 / num_maps] * num_maps

    if len(layer_weights) != num_maps:
        raise ValueError(f"Length of layer_weights ({len(layer_weights)}) must match cam_maps ({num_maps})")

    # Normalize weights so they sum to 1.0
    norm_weights = np.array(layer_weights, dtype=np.float32)
    norm_weights /= np.sum(norm_weights)

    fused_map = np.zeros((h, w), dtype=np.float32)

    for cam, weight in zip(cam_maps, norm_weights):
        # Resize CAM map to full resolution (w, h for OpenCV)
        cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        fused_map += weight * cam_resized

    # Final normalization to [0, 1]
    f_min, f_max = np.min(fused_map), np.max(fused_map)
    if f_max - f_min > 1e-8:
        fused_map = (fused_map - f_min) / (f_max - f_min)
    else:
        fused_map = np.zeros_like(fused_map)

    return fused_map


def generate_fused_cam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    target_size: Optional[Tuple[int, int]] = None,
    layer_weights: Optional[List[float]] = None,
) -> np.ndarray:
    """Complete pipeline: Extract multi-scale Grad-CAM++ maps and fuse them.

    Args:
        model: MultiTaskEfficientNet or MultiTaskHeadWrapper instance.
        input_tensor: (1, 3, H, W) normalized input tensor.
        target_class: Target class index.
        target_size: Desired (height, width) tuple. Defaults to (H, W) of input_tensor.
        layer_weights: Optional custom weights per scale.

    Returns:
        2D numpy array fused CAM in range [0, 1].
    """
    if target_size is None:
        target_size = (input_tensor.shape[2], input_tensor.shape[3])

    named_layers = get_multiscale_target_layers(model)
    cam_maps: List[np.ndarray] = []

    for name, layer in named_layers:
        cam = grad_cam_plusplus(
            model=model,
            target_layer=layer,
            input_tensor=input_tensor,
            target_class=target_class,
        )
        cam_maps.append(cam)

    fused_cam = fuse_multiscale_cams(
        cam_maps=cam_maps,
        target_size=target_size,
        layer_weights=layer_weights,
    )
    return fused_cam


# ============================================================================
# CLINICAL LESION TAXONOMY & SEVERITY COLOR SYSTEM
# ============================================================================
LESION_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "hard_exudate": {
        "name": "Hard Exudate",
        "code": "HEX",
        "color_rgb": (234, 179, 8),       # Golden Yellow
        "color_hex": "#eab308",
        "severity": "High (Macular Threat)",
        "severity_grade": 3,
        "description": "Dense, waxy, highly-reflective lipid and lipoprotein precipitates with distinct sharp borders.",
        "pathophysiology": "Chronic vascular hyperpermeability and breakdown of the inner blood-retinal barrier in the outer plexiform layer.",
        "vision_threat": "Direct risk of central visual acuity loss if located within 500 µm of the foveal center (Diabetic Macular Edema).",
        "clinical_action": "Perform high-resolution Optical Coherence Tomography (OCT) to quantify central subfield retinal thickness.",
    },
    "hemorrhage": {
        "name": "Intraretinal Hemorrhage",
        "code": "HEM",
        "color_rgb": (239, 68, 68),       # Crimson Red
        "color_hex": "#ef4444",
        "severity": "Moderate / High Risk",
        "severity_grade": 3,
        "description": "Rupture of decompensated capillaries resulting in intraretinal blood accumulation (dot/blot in deep layers or flame-shaped in nerve fiber layer).",
        "pathophysiology": "Advanced microvascular leakage and progressive capillary basement membrane breakdown.",
        "vision_threat": "Indicates active widespread retinal ischemia; multiple hemorrhages across quadrants signify progression toward severe non-proliferative DR.",
        "clinical_action": "Evaluate multi-quadrant hemorrhage distribution (4-2-1 rule) and schedule 3-4 month dilated fundus follow-up.",
    },
    "microaneurysm": {
        "name": "Microaneurysm",
        "code": "MA",
        "color_rgb": (245, 158, 11),      # Amber / Orange
        "color_hex": "#f59e0b",
        "severity": "Mild Risk",
        "severity_grade": 1,
        "description": "Focal, discrete, punctate dilation of retinal capillary wall appearing as tiny dark-red circular spots.",
        "pathophysiology": "Loss of intramural pericytes and focal weakening of capillary walls; the hallmark earliest clinical sign of Diabetic Retinopathy.",
        "vision_threat": "Low immediate vision threat if isolated; serves as a critical prognostic indicator of active diabetic microangiopathy.",
        "clinical_action": "Optimize systemic glycemic control (HbA1c < 7.0%) and schedule 6-month dilated examination to monitor aneurysm turnover.",
    },
    "cotton_wool_spot": {
        "name": "Cotton Wool Spot",
        "code": "CWS",
        "color_rgb": (6, 182, 212),       # Cyan / Ice Blue
        "color_hex": "#06b6d4",
        "severity": "Severe Ischemia",
        "severity_grade": 3,
        "description": "Fluffy, pale, whitish-gray superficial patch with feathered, ill-defined margins.",
        "pathophysiology": "Focal arteriolar precapillary occlusion causing interruption of axoplasmic transport (axostasis) within the retinal nerve fiber layer.",
        "vision_threat": "Marker of significant focal retinal tissue hypoxia and capillary non-perfusion.",
        "clinical_action": "High-urgency retinal assessment; monitor closely for rapid transition into proliferative disease.",
    },
    "neovascularization": {
        "name": "Neovascular Complex",
        "code": "NV",
        "color_rgb": (217, 70, 239),      # Magenta / Purple
        "color_hex": "#d946ef",
        "severity": "Critical (Proliferative DR)",
        "severity_grade": 4,
        "description": "Abnormal, fragile, tortuous new capillary network on the optic disc (NVD) or retinal surface (NVE).",
        "pathophysiology": "Severe retinal ischemia triggering massive vascular endothelial growth factor (VEGF) release, driving disordered angiogenesis.",
        "vision_threat": "Critical risk of catastrophic vitreous hemorrhage, preretinal fibrosis, and tractional retinal detachment.",
        "clinical_action": "Urgent vitreoretinal referral (< 2 weeks) for Panretinal Photocoagulation (PRP) and intravitreal anti-VEGF injections.",
    },
}


def compute_retinal_quadrant(cx: float, cy: float, img_w: int, img_h: int) -> str:
    """Determine the anatomical retinal quadrant of a lesion centroid."""
    mid_x, mid_y = img_w / 2.0, img_h / 2.0
    dx, dy = cx - mid_x, cy - mid_y
    dist_from_center = np.sqrt(dx**2 + dy**2)
    radius_norm = dist_from_center / (min(img_w, img_h) * 0.48)

    if radius_norm < 0.25:
        return "Central Macular Subfield (High Sensitivity Zone)"
    elif dx >= 0 and dy < 0:
        return "Superior Temporal Quadrant"
    elif dx < 0 and dy < 0:
        return "Superior Nasal Quadrant"
    elif dx >= 0 and dy >= 0:
        return "Inferior Temporal Quadrant"
    else:
        return "Inferior Nasal Quadrant"


def classify_and_explain_lesion(
    roi_rgb: np.ndarray,
    area_px: int,
    aspect_ratio: float,
    circularity: float,
    peak_activation: float,
    centroid: Tuple[float, float],
    img_w: int,
    img_h: int,
) -> Dict[str, Any]:
    """Classify a localized lesion candidate into its clinical subtype and generate medical explanations."""
    if roi_rgb.size == 0:
        type_key = "microaneurysm"
    else:
        # Convert to HSV and LAB color spaces for optical reflectance analysis
        hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB)

        mean_l = float(np.mean(lab[:, :, 0]))      # Luminance
        mean_r = float(np.mean(roi_rgb[:, :, 0]))
        mean_g = float(np.mean(roi_rgb[:, :, 1]))
        mean_b = float(np.mean(roi_rgb[:, :, 2]))
        mean_s = float(np.mean(hsv[:, :, 1]))      # Saturation

        quadrant = compute_retinal_quadrant(centroid[0], centroid[1], img_w, img_h)

        # 1. Bright Highly-Reflective Lesions (Hard Exudates vs Cotton Wool Spots)
        if mean_l > 115 and mean_r > 130 and (mean_r + mean_g) > 230:
            if mean_s > 60 and mean_r > mean_g * 1.10:
                type_key = "hard_exudate"
            else:
                type_key = "cotton_wool_spot"
        # 2. Elongated / Tortuous New Vessels (Neovascularization)
        elif (aspect_ratio > 2.2 or circularity < 0.25) and area_px > 1200 and peak_activation > 0.40:
            type_key = "neovascularization"
        # 3. Dark / Hyporeflective Blood Lesions (Microaneurysms vs Hemorrhages)
        elif area_px < 650 and circularity > 0.45:
            type_key = "microaneurysm"
        else:
            type_key = "hemorrhage"

    tax = LESION_TAXONOMY[type_key]
    quadrant = compute_retinal_quadrant(centroid[0], centroid[1], img_w, img_h)

    return {
        "type_key": type_key,
        "name": tax["name"],
        "code": tax["code"],
        "severity": tax["severity"],
        "severity_grade": tax["severity_grade"],
        "color_rgb": tax["color_rgb"],
        "color_hex": tax["color_hex"],
        "quadrant": quadrant,
        "description": tax["description"],
        "pathophysiology": tax["pathophysiology"],
        "vision_threat": tax["vision_threat"],
        "clinical_action": tax["clinical_action"],
    }


def extract_retina_tissue_mask(
    rgb_image: np.ndarray,
    margin_erode_pct: float = 0.035,
    min_intensity_threshold: int = 18,
) -> np.ndarray:
    """Extract an accurate binary mask of illuminated retinal fundus tissue.

    Eliminates camera housing background, outer black margins, and artificial 
    high-gradient perimeter transition rings.

    Args:
        rgb_image: (H, W, 3) uint8 RGB fundus image.
        margin_erode_pct: Percentage of min(H, W) to erode from the aperture edge.
        min_intensity_threshold: Grayscale pixel threshold to separate fundus from black margin.

    Returns:
        (H, W) uint8 binary mask (255 for valid retinal tissue, 0 for outside/background).
    """
    h, w = rgb_image.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    # Threshold dark background
    _, thresh = cv2.threshold(gray, min_intensity_threshold, 255, cv2.THRESH_BINARY)

    # Isolate largest connected contour (illuminated retina)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [largest], -1, 255, thickness=-1)
    else:
        # Fallback to centered circle if contour search fails
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w // 2, h // 2), int(min(h, w) * 0.45), 255, -1)

    # Erode border margin to completely exclude perimeter artifacts and black background
    if margin_erode_pct > 0.0:
        k_size = max(5, int(round(min(h, w) * margin_erode_pct)))
        if k_size % 2 == 0:
            k_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        mask = cv2.erode(mask, kernel)

    return mask


def extract_lesion_candidates(
    fused_cam: np.ndarray,
    rgb_image: Optional[np.ndarray] = None,
    min_area: int = 15,
    max_area_ratio: float = 0.15,
    min_threshold: float = 0.22,
    tissue_mask: Optional[np.ndarray] = None,
    apply_circular_mask: bool = True,
) -> Dict[str, Any]:
    """Segment, classify, and explain all discrete retinal lesion candidates.

    Process:
    1. Multi-scale fused Grad-CAM++ thresholding with ROI-restricted adaptive Otsu.
    2. 8-connectivity Connected Component Analysis (CCA) extracting geometry & centroids.
    3. Strict tissue validation: completely discards any blob outside the true retinal tissue.
    4. Multi-spectral optical analysis (Luminance, Saturation, Green-channel contrast, Circularity).
    5. Clinical lesion classification (Hard Exudate, Hemorrhage, Microaneurysm, CWS, Neovascularization).
    6. Generation of individual pathophysiology and vision threat explanations.

    Args:
        fused_cam: 2D float heatmap in range [0, 1] of shape (H, W).
        rgb_image: Original uint8 RGB fundus image of shape (H, W, 3).
        min_area: Minimum pixel area to filter single-pixel noise.
        max_area_ratio: Maximum area fraction to filter diffuse background.
        min_threshold: Minimum activation cutoff floor in [0, 1].
        tissue_mask: Optional precomputed binary tissue mask.
        apply_circular_mask: Whether to enforce strict tissue masking.

    Returns:
        Structured dictionary containing lesion count, candidate metadata, explanations, and binary mask.
    """
    h, w = fused_cam.shape[:2]
    total_pixels = h * w

    # Step 1: Obtain or compute true illuminated retinal tissue mask
    if tissue_mask is not None:
        retina_mask = tissue_mask
    elif rgb_image is not None and apply_circular_mask:
        retina_mask = extract_retina_tissue_mask(rgb_image, margin_erode_pct=0.035)
    else:
        retina_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(retina_mask, (w // 2, h // 2), int(min(h, w) * 0.45), 255, -1)

    # Scale CAM to uint8 [0, 255] and mask strictly to retina
    cam_uint8 = np.uint8(255 * np.clip(fused_cam, 0.0, 1.0))
    if apply_circular_mask:
        cam_uint8 = cv2.bitwise_and(cam_uint8, cam_uint8, mask=retina_mask)

    blurred = cv2.GaussianBlur(cam_uint8, (3, 3), 0.8)

    # Step 2: Adaptive Otsu Binarization computed only on inside-retina pixels
    retina_pixels = blurred[retina_mask > 0]
    if retina_pixels.size > 0:
        otsu_val, _ = cv2.threshold(retina_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        otsu_val = int(min_threshold * 255)

    effective_thresh = max(otsu_val, int(min_threshold * 255))
    _, binary_mask = cv2.threshold(blurred, effective_thresh, 255, cv2.THRESH_BINARY)
    if apply_circular_mask:
        binary_mask = cv2.bitwise_and(binary_mask, binary_mask, mask=retina_mask)

    # Step 3: Morphological filtering (remove isolated noise, fill small holes)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    # Step 4: Connected Component Analysis
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    lesion_candidates: List[Dict[str, Any]] = []
    max_area_pixels = total_pixels * max_area_ratio

    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        box_w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        box_h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[label_id][0]), float(centroids[label_id][1])

        if area < min_area or area > max_area_pixels:
            continue

        # Strictly verify the candidate is inside valid illuminated retinal tissue
        int_cx = max(0, min(w - 1, int(round(cx))))
        int_cy = max(0, min(h - 1, int(round(cy))))
        if retina_mask[int_cy, int_cx] == 0:
            continue

        # Check RGB background brightness to guarantee not outside the eye
        if rgb_image is not None:
            roi_rgb = rgb_image[max(0, y):min(h, y + box_h), max(0, x):min(w, x + box_w)]
            if roi_rgb.size > 0 and float(np.mean(roi_rgb)) < 18.0:
                continue
        else:
            roi_rgb = np.zeros((box_h, box_w, 3), dtype=np.uint8)

        blob_mask = (labels == label_id)
        blob_activations = fused_cam[blob_mask]
        max_act = float(np.max(blob_activations)) if blob_activations.size > 0 else 0.0
        mean_act = float(np.mean(blob_activations)) if blob_activations.size > 0 else 0.0

        # Morphological descriptors
        aspect_ratio = float(max(box_w, box_h)) / float(max(1, min(box_w, box_h)))
        perimeter = float(2 * (box_w + box_h))
        circularity = float(4.0 * np.pi * area) / float(max(1.0, perimeter ** 2))

        # Classify lesion type and generate clinical explanation
        classification = classify_and_explain_lesion(
            roi_rgb=roi_rgb,
            area_px=area,
            aspect_ratio=aspect_ratio,
            circularity=circularity,
            peak_activation=max_act,
            centroid=(cx, cy),
            img_w=w,
            img_h=h,
        )

        lesion_candidates.append({
            "lesion_id": len(lesion_candidates) + 1,
            "bounding_box": (x, y, box_w, box_h),
            "centroid": (round(cx, 2), round(cy, 2)),
            "area": area,
            "max_activation": round(max_act, 4),
            "mean_activation": round(mean_act, 4),
            "circularity": round(circularity, 3),
            "aspect_ratio": round(aspect_ratio, 2),
            **classification,
        })

    # Sort lesions by severity grade (highest first) and then by peak activation
    lesion_candidates.sort(key=lambda item: (item["severity_grade"], item["max_activation"]), reverse=True)
    # Re-index IDs cleanly 1..N after sorting
    for idx, cand in enumerate(lesion_candidates):
        cand["lesion_id"] = idx + 1

    return {
        "num_lesions": len(lesion_candidates),
        "lesion_candidates": lesion_candidates,
        "binary_mask": binary_mask,
        "threshold_value": round(float(effective_thresh / 255.0), 4),
    }


def overlay_lesion_detections(
    rgb_image: np.ndarray,
    lesion_candidates: List[Dict[str, Any]],
    fused_cam: Optional[np.ndarray] = None,
    tissue_mask: Optional[np.ndarray] = None,
    alpha: float = 0.30,
) -> np.ndarray:
    """Render localized lesion candidate bounding boxes, centroids, and severity color-tags.

    Args:
        rgb_image: Original uint8 RGB image of shape (H, W, 3).
        lesion_candidates: List of classified candidate dicts from extract_lesion_candidates.
        fused_cam: Optional 2D float CAM [0, 1] to blend underneath boxes.
        tissue_mask: Optional precomputed binary tissue mask.
        alpha: CAM overlay blending factor.

    Returns:
        Overlaid uint8 RGB image with color-coded lesion boundaries and labels.
    """
    canvas = rgb_image.copy()
    h, w = canvas.shape[:2]

    # Dynamic scale factor based on image resolution
    scale_factor = max(1.0, w / 800.0)
    box_thickness = max(1, int(round(2 * scale_factor)))
    circle_radius = max(2, int(round(3.5 * scale_factor)))
    font_scale = max(0.38, 0.42 * scale_factor)
    text_thickness = max(1, int(round(1.5 * scale_factor)))

    # Compute or use tissue mask
    if tissue_mask is None:
        retina_mask = extract_retina_tissue_mask(rgb_image, margin_erode_pct=0.035)
    else:
        retina_mask = tissue_mask

    # If fused CAM provided, blend JET colormap strictly underneath illuminated retina
    if fused_cam is not None:
        cam_resized = cv2.resize(fused_cam.astype(np.float32), (w, h))
        cam_resized[retina_mask == 0] = 0.0

        cam_uint8 = np.uint8(255 * np.clip(cam_resized, 0.0, 1.0))
        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        
        mask_3d = (retina_mask > 0)
        canvas = canvas.astype(np.float32)
        canvas[mask_3d] = (
            (1.0 - alpha) * canvas[mask_3d] + alpha * heatmap_rgb.astype(np.float32)[mask_3d]
        )
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    # Draw each detected lesion candidate in its specific severity color
    for lesion in lesion_candidates:
        x, y, bw, bh = lesion["bounding_box"]
        cx, cy = int(lesion["centroid"][0]), int(lesion["centroid"][1])
        lid = lesion["lesion_id"]
        code = lesion.get("code", "LES")
        box_color = lesion.get("color_rgb", (0, 255, 128))

        # 1. Bounding box with severity color
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), box_color, box_thickness)

        # 2. Centroid point with white border
        cv2.circle(canvas, (cx, cy), circle_radius + 1, (255, 255, 255), -1)
        cv2.circle(canvas, (cx, cy), circle_radius, box_color, -1)

        # 3. Label tag with code: e.g. "#1 [HEX]" or "#2 [MA]"
        label = f"#{lid} [{code}]"
        offset_y = max(int(18 * scale_factor), y - int(6 * scale_factor))
        
        # Black text shadow for maximum contrast
        cv2.putText(
            canvas,
            label,
            (x, offset_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            text_thickness + 2,
            cv2.LINE_AA,
        )
        # Colored foreground text
        cv2.putText(
            canvas,
            label,
            (x, offset_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            box_color,
            text_thickness,
            cv2.LINE_AA,
        )

    return canvas


