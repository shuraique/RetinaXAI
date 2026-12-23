"""Script to download the IDRiD dataset from Kaggle and verify raw files.

Runs:
    kaggle datasets download -d mohamedabdalkader/indian-diabetic-retinopathy-image-dataset-idrid -p data/raw --unzip

And then inspects and prints the directory structure and groundtruth CSVs.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
import pandas as pd

# Force UTF-8 output on Windows consoles if supported
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_kaggle_cmd() -> list[str]:
    """Resolve the kaggle command line invocation."""
    # Check if kaggle binary is on PATH
    kaggle_path = shutil.which("kaggle")
    if kaggle_path:
        return [kaggle_path]

    # Check next to current python interpreter (e.g. .venv/Scripts/kaggle)
    py_dir = Path(sys.executable).parent
    for ext in [".exe", ""]:
        candidate = py_dir / f"kaggle{ext}"
        if candidate.exists():
            return [str(candidate)]

    # Fallback to python -m kaggle
    return [sys.executable, "-m", "kaggle"]


def download_dataset(target_dir: Path) -> None:
    """Download and unzip the dataset using kaggle CLI."""
    target_dir.mkdir(parents=True, exist_ok=True)
    kaggle_cmd = get_kaggle_cmd()
    
    cmd = kaggle_cmd + [
        "datasets",
        "download",
        "-d",
        "mohamedabdalkader/indian-diabetic-retinopathy-image-dataset-idrid",
        "-p",
        str(target_dir),
        "--unzip",
    ]

    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    print("Download and unzip completed successfully.\n")


def print_folder_structure(target_dir: Path, max_depth: int = 3) -> None:
    """Print directory tree and inspect contents."""
    print("=" * 70)
    print(f"Folder structure for: {target_dir.resolve()}")
    print("=" * 70)

    for root, dirs, files in os.walk(target_dir):
        rel_path = Path(root).relative_to(target_dir)
        depth = len(rel_path.parts)
        if depth > max_depth:
            continue

        indent = "  " * depth
        folder_name = rel_path.name if rel_path.name else str(target_dir.name)
        file_count = len(files)
        dir_count = len(dirs)
        
        # Count image formats
        img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        n_imgs = sum(1 for f in files if Path(f).suffix.lower() in img_exts)
        n_csvs = sum(1 for f in files if Path(f).suffix.lower() == ".csv")

        info_parts = []
        if n_imgs > 0:
            info_parts.append(f"{n_imgs} images")
        if n_csvs > 0:
            info_parts.append(f"{n_csvs} CSV files")
        if dir_count > 0:
            info_parts.append(f"{dir_count} subfolders")
        if not info_parts and file_count > 0:
            info_parts.append(f"{file_count} files")

        summary_str = f" ({', '.join(info_parts)})" if info_parts else ""
        print(f"{indent}|-- {folder_name}/{summary_str}")


def inspect_groundtruth_csvs(target_dir: Path) -> None:
    """Find and validate groundtruth CSV files."""
    print("\n" + "=" * 70)
    print("Groundtruth CSV Inspection & Validation")
    print("=" * 70)

    csv_files = list(target_dir.rglob("*.csv"))
    if not csv_files:
        print("WARNING: No CSV files found in data/raw!")
        return

    expected_cols = ["Image name", "Retinopathy grade", "Risk of macular edema"]

    for csv_path in sorted(csv_files):
        rel = csv_path.relative_to(target_dir)
        print(f"\n[CSV] {rel}")
        try:
            df = pd.read_csv(csv_path)
            # Drop purely empty columns / unnamed columns often created by trailing commas
            valid_cols = [c for c in df.columns if not c.startswith("Unnamed")]
            df = df[valid_cols]

            print(f"  Rows: {len(df)}, Columns ({len(df.columns)}): {list(df.columns)}")
            
            # Check for expected columns
            matches = {exp: (exp in df.columns) for exp in expected_cols}
            all_present = all(matches.values())
            print(f"  Expected columns present ({all_present}):")
            for col, present in matches.items():
                status = "[FOUND]" if present else "[MISSING]"
                print(f"    - '{col}': {status}")

            print("  First 3 rows:")
            print(df.head(3).to_string(index=False))

            if "Retinopathy grade" in df.columns:
                print(f"  Retinopathy grade distribution:\n{df['Retinopathy grade'].value_counts().sort_index().to_dict()}")
            if "Risk of macular edema" in df.columns:
                print(f"  Risk of macular edema distribution:\n{df['Risk of macular edema'].value_counts().sort_index().to_dict()}")
        except Exception as e:
            print(f"  Failed to read {csv_path}: {e}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"

    print(f"Project root: {project_root}")
    print(f"Target raw directory: {raw_dir}")

    # Step 1: Download dataset
    download_dataset(raw_dir)

    # Step 2: Print folder structure
    print_folder_structure(raw_dir)

    # Step 3: Inspect Groundtruths CSVs
    inspect_groundtruth_csvs(raw_dir)


if __name__ == "__main__":
    main()
