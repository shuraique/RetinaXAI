"""RetinaXAI Dataset Loader and Preprocessing Pipeline.

Provides the PyTorch RetinalDataset class, data augmentation transforms,
IDRiD dataset CSV parsing, and a synthetic fundus generator for testing.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from src.utils import preprocess_fundus_image

# ImageNet normalization standard for EfficientNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    split: str = "train",
    img_size: int = 224,
) -> T.Compose:
    """Get augmentation and normalization transforms for fundus images."""
    if split == "train":
        return T.Compose([
            T.ToPILImage(),
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=20),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class RetinalDataset(Dataset):
    """PyTorch Dataset for multi-task DR severity and DME classification.

    Compatible with IDRiD (Indian Diabetic Retinopathy Image Dataset) structure
    as well as custom CSV formats.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Union[str, Path],
        transform: Optional[Callable] = None,
        preprocessing_method: str = "ben_graham",
        img_size: int = 224,
        cache_in_memory: bool = True,
    ) -> None:
        """Initialize RetinalDataset.

        Args:
            df: DataFrame containing image IDs and labels.
            image_dir: Path to directory containing images.
            transform: Optional torchvision transforms.
            preprocessing_method: Method for fundus enhancement ('ben_graham', 'clahe', 'resize_only').
            img_size: Target square image resolution (e.g. 224 or 300).
            cache_in_memory: Whether to cache preprocessed 224x224 RGB images in RAM to accelerate training.
        """
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform or get_transforms("val", img_size=img_size)
        self.preprocessing_method = preprocessing_method
        self.img_size = img_size
        self.cache_in_memory = cache_in_memory
        self._cache: Dict[str, np.ndarray] = {}

        # Standardize column names
        self._standardize_columns()

    def _standardize_columns(self) -> None:
        """Map common IDRiD and custom column variations to standard names."""
        cols = {c.strip().lower(): c for c in self.df.columns}

        # Find image name column
        img_col = None
        for candidate in ["image name", "image_name", "image_id", "filename", "id"]:
            if candidate in cols:
                img_col = cols[candidate]
                break
        if not img_col:
            img_col = self.df.columns[0]
        self.df["img_id_std"] = self.df[img_col].astype(str)

        # Find DR grade column (0-4)
        dr_col = None
        for candidate in ["retinopathy grade", "dr_grade", "dr", "dr_level", "grade"]:
            if candidate in cols:
                dr_col = cols[candidate]
                break
        if not dr_col:
            raise ValueError(f"Could not identify DR grade column in: {list(self.df.columns)}")
        self.df["dr_std"] = self.df[dr_col].astype(int)

        # Find DME risk column (0/1 or 0, 1, 2)
        dme_col = None
        for candidate in ["risk of macular edema", "dme_risk", "dme", "macular_edema", "edema"]:
            if candidate in cols:
                dme_col = cols[candidate]
                break
        if dme_col:
            # In IDRiD: 0 = No DME, 1 = Mild DME risk, 2 = Clinically significant DME.
            # Convert to binary: >0 is DME Present (1), 0 is No DME (0).
            self.df["dme_std"] = (self.df[dme_col].astype(int) > 0).astype(int)
        else:
            # If DME not present, default to 0
            self.df["dme_std"] = 0

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, img_id: str) -> Path:
        """Find the image file handling various extensions (.jpg, .png, .tif)."""
        # If ID already has extension
        p = self.image_dir / img_id
        if p.exists():
            return p

        for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG", ".tif", ".TIF"]:
            cand = self.image_dir / f"{img_id}{ext}"
            if cand.exists():
                return cand

        # Also search subdirectories
        matches = list(self.image_dir.rglob(f"{img_id}*"))
        if matches:
            return matches[0]

        raise FileNotFoundError(f"Image {img_id} not found in {self.image_dir}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Union[str, int]]]:
        row = self.df.iloc[idx]
        img_id = row["img_id_std"]
        dr_label = int(row["dr_std"])
        dme_label = int(row["dme_std"])

        img_path = self._resolve_image_path(img_id)

        # Preprocess fundus image (cached in memory if enabled)
        if self.cache_in_memory and img_id in self._cache:
            processed_rgb = self._cache[img_id]
        else:
            processed_rgb = preprocess_fundus_image(
                str(img_path),
                target_size=(self.img_size, self.img_size),
                method=self.preprocessing_method,
            )
            if self.cache_in_memory:
                self._cache[img_id] = processed_rgb

        # Apply augmentation / ToTensor / Normalize
        image_tensor = self.transform(processed_rgb)

        dr_tensor = torch.tensor(dr_label, dtype=torch.long)
        dme_tensor = torch.tensor(dme_label, dtype=torch.float32)

        meta = {
            "image_id": img_id,
            "dr_grade": dr_label,
            "dme_status": dme_label,
            "path": str(img_path),
        }

        return image_tensor, dr_tensor, dme_tensor, meta


def get_dataloaders(
    csv_path: Union[str, Path],
    image_dir: Union[str, Path],
    test_csv_path: Optional[Union[str, Path]] = None,
    test_image_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 16,
    val_split: float = 0.15,
    test_split: float = 0.15,
    img_size: int = 224,
    preprocessing_method: str = "ben_graham",
    num_workers: int = 0,
    random_state: int = 42,
    cache_in_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Create train, validation, and test DataLoaders.

    If test_csv_path is provided, splits csv_path into train/val and uses test_csv_path
    as the dedicated holdout test set. Otherwise splits a single unified CSV into 3 sets.
    """
    if test_csv_path and Path(test_csv_path).exists():
        train_val_df = pd.read_csv(csv_path)
        test_df = pd.read_csv(test_csv_path)
        test_img_dir = Path(test_image_dir) if test_image_dir else Path(image_dir)

        # Split train_val_df into train and validation
        strat_col = None
        for cand in ["dr_grade", "Retinopathy grade", "dr"]:
            if cand in train_val_df.columns:
                strat_col = cand
                break

        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_split,
            random_state=random_state,
            stratify=train_val_df[strat_col] if strat_col else None,
        )
    else:
        df = pd.read_csv(csv_path)
        test_img_dir = Path(image_dir)

        # Train / Val / Test split stratified by DR grade
        strat_col = None
        for cand in ["dr_grade", "Retinopathy grade", "dr"]:
            if cand in df.columns:
                strat_col = cand
                break

        train_val_df, test_df = train_test_split(
            df,
            test_size=test_split,
            random_state=random_state,
            stratify=df[strat_col] if strat_col else None,
        )

        adjusted_val_ratio = val_split / (1.0 - test_split)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=adjusted_val_ratio,
            random_state=random_state,
            stratify=train_val_df[strat_col] if strat_col else None,
        )

    train_ds = RetinalDataset(
        train_df,
        image_dir=image_dir,
        transform=get_transforms("train", img_size=img_size),
        preprocessing_method=preprocessing_method,
        img_size=img_size,
        cache_in_memory=cache_in_memory,
    )
    val_ds = RetinalDataset(
        val_df,
        image_dir=image_dir,
        transform=get_transforms("val", img_size=img_size),
        preprocessing_method=preprocessing_method,
        img_size=img_size,
        cache_in_memory=cache_in_memory,
    )
    test_ds = RetinalDataset(
        test_df,
        image_dir=test_img_dir,
        transform=get_transforms("val", img_size=img_size),
        preprocessing_method=preprocessing_method,
        img_size=img_size,
        cache_in_memory=cache_in_memory,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def create_dummy_dataset(output_dir: Union[str, Path] = "data/raw", num_samples: int = 40) -> Path:
    """Generate a synthetic retinal fundus dataset for smoke-testing and verification.

    Creates realistic circular retinal images with simulated optic discs, blood vessels,
    microaneurysms, and exudates, paired with standard IDRiD-style labels.
    """
    out_dir = Path(output_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    records = []
    np.random.seed(42)

    for i in range(1, num_samples + 1):
        img_name = f"IDRiD_{i:03d}.jpg"
        img_path = images_dir / img_name

        # Create fundus background: dark canvas with reddish-orange retinal circle
        canvas = np.zeros((300, 300, 3), dtype=np.uint8)
        center = (150, 150)
        radius = 135

        # Base fundus disc (orange-reddish gradient)
        cv2.circle(canvas, center, radius, (20, 75, 180), -1)  # BGR
        cv2.circle(canvas, center, radius - 15, (25, 95, 205), -1)

        # Optic disc (bright yellowish circle on nasal side)
        od_center = (95, 150)
        cv2.circle(canvas, od_center, 18, (140, 230, 245), -1)

        # Retinal blood vessels branching from optic disc
        for angle in np.linspace(-np.pi / 2, np.pi / 2, 5):
            end_x = int(od_center[0] + 100 * np.cos(angle))
            end_y = int(od_center[1] + 80 * np.sin(angle))
            cv2.line(canvas, od_center, (end_x, end_y), (10, 25, 90), 2)

        # Assign DR grade (0 to 4) and DME status (0 or 1)
        dr_grade = (i - 1) % 5
        dme_status = 1 if (dr_grade >= 2 and i % 2 == 0) else 0

        # Simulate DR lesions: microaneurysms (tiny dark red dots)
        if dr_grade >= 1:
            num_lesions = dr_grade * 6
            for _ in range(num_lesions):
                lx = int(center[0] + np.random.randint(-80, 80))
                ly = int(center[1] + np.random.randint(-80, 80))
                cv2.circle(canvas, (lx, ly), np.random.randint(1, 4), (5, 10, 50), -1)

        # Simulate DME lesions: hard exudates (bright yellowish lipid clusters near fovea)
        if dme_status == 1:
            macula_center = (185, 150)
            for _ in range(8):
                ex = int(macula_center[0] + np.random.randint(-20, 20))
                ey = int(macula_center[1] + np.random.randint(-20, 20))
                cv2.circle(canvas, (ex, ey), np.random.randint(2, 5), (180, 240, 255), -1)

        # Slight Gaussian blur to mimic camera optics
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        cv2.imwrite(str(img_path), canvas)

        records.append({
            "Image name": f"IDRiD_{i:03d}",
            "Retinopathy grade": dr_grade,
            "Risk of macular edema": dme_status,
        })

    csv_path = out_dir / "labels.csv"
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"Generated synthetic fundus dataset with {num_samples} images at {out_dir}")
    return csv_path
