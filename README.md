<div align="center">

<img src="retinaxai-01-hero.svg" alt="RetinaXAI: an animated scan of a stylised retina" width="100%"/>

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![EfficientNet](https://img.shields.io/badge/Backbone-EfficientNet--B3-brightgreen.svg)](https://github.com/huggingface/pytorch-image-models)
[![XAI](https://img.shields.io/badge/Explainability-Grad--CAM-yellow.svg)](https://github.com/jacobgil/pytorch-grad-cam)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

</div>

<img src="retinaxai-02-titlecard.svg" alt="RetinaXAI: explainable screening for DR and DME" width="100%"/>

<table>
<tr>
<td width="50%"><img src="retinaxai-03-poster-screen.svg" alt="Screen" width="100%"/></td>
<td width="50%"><img src="retinaxai-04-poster-explain.svg" alt="Explain" width="100%"/></td>
</tr>
<tr>
<td width="50%"><img src="retinaxai-05-poster-triage.svg" alt="Triage" width="100%"/></td>
<td width="50%"><img src="retinaxai-06-poster-languages.svg" alt="Six languages" width="100%"/></td>
</tr>
</table>

<img src="retinaxai-07-header-about.svg" alt="About" width="100%"/>

**RetinaXAI** is an Explainable Multi-Task Deep Learning decision-support platform designed for comprehensive diabetic eye screening. It processes color retinal fundus photographs to simultaneously classify **Diabetic Retinopathy (DR)** severity across 5 clinical grades and detect the presence of **Diabetic Macular Edema (DME)**, accompanied by **lesion-aware Grad-CAM heatmaps** and an actionable clinical triage report.

> **Note:** RetinaXAI is an academic decision-support project. It is not a certified medical device and does not replace an ophthalmologist's examination.

Diabetic Retinopathy (DR) and Diabetic Macular Edema (DME) are the leading causes of preventable blindness among working-age adults globally. Over 537 million people live with diabetes, and approximately 1 in 3 develops retinopathy. Over **80% of vision loss is preventable** with timely detection and intervention.

### Core Gaps in Existing AI Models
1. **Single-Disease Focus**: Most prior research classifies DR alone, ignoring macular edema (DME)—even though DME is the primary driver of rapid central vision impairment.
2. **Black-Box Predictions**: Standard deep neural networks do not explain why a patient is graded severe vs. mild, impeding clinical adoption by ophthalmologists.
3. **Absence of Actionable Clinical Outputs**: Raw class probabilities lack risk stratification, urgency timelines, and targeted clinical recommendations for non-specialist clinicians.


<img src="retinaxai-08-divider.svg" alt="" width="100%"/>

<img src="retinaxai-09-header-architecture.svg" alt="Architecture" width="100%"/>

- **Shared Multi-Task Backbone**: An EfficientNet (e.g., EfficientNet-B3) pretrained on ImageNet extracts shared representations of retinal vasculature, microaneurysms, and exudates.
- **Dual Diagnostic Heads**:
  - **DR Head**: 5-class ordinal classification (No DR, Mild NPDR, Moderate NPDR, Severe NPDR, Proliferative DR).
  - **DME Head**: Binary detection (No DME vs. DME Present).
- **Grad-CAM Explainability Layer**: Generates task-specific visual activation maps that highlight lesions (hemorrhages, exudates, neovascularization) driving the model's decisions.
- **Clinical Decision Engine**: Stratifies cases into **Low / Medium / High Risk**, provides natural-language clinical findings, and delivers actionable ophthalmology referral recommendations.
- **Doctor-Facing Web App**: Interactive Streamlit interface designed for clinical workflows.


<img src="retinaxai-10-pipeline.svg" alt="Pipeline from fundus image to clinical report" width="100%"/>

<img src="retinaxai-11-gradcam.svg" alt="Illustration of Grad-CAM heatmaps" width="100%"/>

<img src="retinaxai-12-header-structure.svg" alt="Folder structure" width="100%"/>

```text
retinaxai/
├── .venv/                         # Virtual environment (PyTorch, timm, OpenCV, Grad-CAM, Streamlit)
├── data/
│   ├── raw/                       # Downloaded IDRiD dataset images and CSV labels
│   └── processed/                 # Processed & cached fundus images
├── src/
│   ├── __init__.py                # Package declaration
│   ├── utils.py                   # Ben Graham preprocessing, CLAHE, metrics (QWK, AUC), clinical engine
│   ├── dataset.py                 # PyTorch RetinalDataset, IDRiD parser, synthetic sample generator
│   ├── model.py                   # MultiTaskEfficientNet architecture & Grad-CAM task head wrapper
│   ├── gradcam.py                 # Dual-task Grad-CAM heatmap generator & multi-panel visualizer
│   ├── train.py                   # Multi-task training loop with joint loss, QWK tracking & checkpointing
│   ├── infer.py                   # Single/batch inference pipeline + Clinical Decision Support report
│   ├── app.py                     # Interactive Streamlit doctor-facing clinical decision support app
│   ├── server.py                  # Medical imaging workstation server
│   └── web/                       # Workstation front end
├── notebooks/
│   └── 01_eda.ipynb               # Exploratory Data Analysis & retinal preprocessing visualizer
├── outputs/
│   ├── checkpoints/               # Saved model weights (best_model.pth, last_model.pth)
│   ├── figures/                   # Training loss curves, QWK trajectories, and metrics
│   └── gradcam_samples/           # Generated Grad-CAM visual explanation panels
├── requirements.txt               # Project dependencies
├── .gitignore                     # Git exclusion rules
└── README.md                      # Complete project documentation
```


<img src="retinaxai-08-divider.svg" alt="" width="100%"/>

<img src="retinaxai-13-header-setup.svg" alt="Setup" width="100%"/>

### 1. Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 (64-bit)
- Optional: NVIDIA GPU with CUDA support for accelerated training

### 2. Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
cd retinaxai
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
cd retinaxai
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Libraries included:
- `torch`, `torchvision`: Deep learning framework and tensor operations
- `timm`: Pretrained EfficientNet backbones
- `scikit-learn`: Quadratic Weighted Kappa, ROC-AUC, classification metrics, dataset splitting
- `pandas`, `numpy`: Data manipulation and numerical operations
- `opencv-python`, `pillow`: Fundus image circle cropping, Ben Graham normalization, and CLAHE
- `grad-cam`: Gradient-weighted Class Activation Mapping
- `matplotlib`, `seaborn`: Visualization and clinical report plotting
- `streamlit`: Doctor-facing interactive web application
- `tqdm`: Training and inference progress monitoring


<img src="retinaxai-08-divider.svg" alt="" width="100%"/>

<img src="retinaxai-14-header-dataset.svg" alt="Dataset" width="100%"/>

RetinaXAI is built natively around the benchmark **IDRiD (Indian Diabetic Retinopathy Image Dataset)**:
- **Challenge**: Diabetic Retinopathy: Segmentation and Grading
- **Classes**:
  - Retinopathy Grade: `0` (Normal), `1` (Mild), `2` (Moderate), `3` (Severe), `4` (PDR)
  - Risk of Macular Edema: `0` (No DME), `1` (Mild risk), `2` (Clinically significant DME) $\rightarrow$ binary mapped as `0` vs. `>0`

### Expected Directory Layout
Place the extracted IDRiD files into `data/raw/`:
```text
retinaxai/data/raw/
├── images/
│   ├── IDRiD_001.jpg
│   ├── IDRiD_002.jpg
│   └── ...
└── labels.csv
```

The CSV must contain at least:
- Image identifier column (`Image name` or `image_id`)
- DR grade column (`Retinopathy grade` or `dr_grade`)
- DME column (`Risk of macular edema` or `dme`)

> **Note**: If `data/raw/labels.csv` is not present, running `src/train.py --dry_run` or `notebooks/01_eda.ipynb` will **automatically generate a synthetic fundus dataset** with simulated retinal circles, optic discs, blood vessels, microaneurysms, and exudates so you can test the entire pipeline immediately!


<img src="retinaxai-15-grades.svg" alt="Illustration of the five DR grades" width="100%"/>

<img src="retinaxai-16-header-run.svg" alt="How to run" width="100%"/>

Ensure the virtual environment is activated (`.\.venv\Scripts\activate` on Windows).

### 1. Training the Multi-Task Model (`src/train.py`)

#### Quick Dry-Run Verification (Synthetic Sample):
```powershell
python src/train.py --dry_run
```
*Generates test fundus images, executes 1 complete training & evaluation cycle, computes QWK & F1, saves `best_model.pth`, and plots loss curves in `outputs/figures/`.*

#### Full Training on IDRiD Dataset:
```powershell
python src/train.py --data_dir data/raw --epochs 25 --batch_size 16 --lr 3e-4 --backbone efficientnet_b3 --preprocessing ben_graham
```

Key Arguments:
- `--data_dir`: Path to folder containing `labels.csv` and `images/`
- `--backbone`: Backbone architecture (`efficientnet_b0`, `efficientnet_b2`, `efficientnet_b3`)
- `--epochs`: Number of training iterations (default: `15`)
- `--batch_size`: Batch size (default: `8` or `16`)
- `--dr_weight`, `--dme_weight`: Joint loss weighting factors $\lambda_{DR}$ and $\lambda_{DME}$
- `--preprocessing`: Retinal image normalization (`ben_graham`, `clahe`, or `resize_only`)
- `--device`: `auto`, `cuda`, or `cpu`

Outputs saved:
- `outputs/checkpoints/best_model.pth`: Checkpoint with highest composite validation score
- `outputs/figures/training_curves.png`: Multi-panel loss and QWK trajectory curves
- `outputs/figures/training_metrics.json`: Full epoch metrics log

---

### 2. Clinical Inference & Grad-CAM Generation (`src/infer.py`)

Run inference on any retinal fundus image:
```powershell
python src/infer.py --image_path data/raw/images/IDRiD_001.jpg --checkpoint outputs/checkpoints/best_model.pth
```

Output Clinical Report Card printed to console:
```text
======================================================================
                    RETINAXAI CLINICAL REPORT
======================================================================
 Image ID          : IDRiD_001
 DR Diagnosis      : Grade 3 - Severe NPDR (91.4%)
 DME Diagnosis     : DME Present (88.7%)
 Clinical Risk     : HIGH [Urgent (< 2-4 weeks)]
----------------------------------------------------------------------
 CLINICAL FINDINGS :
 Severe non-proliferative diabetic retinopathy detected with critical
 retinal ischemia. Extensive intraretinal hemorrhages in multiple quadrants.
 Diabetic Macular Edema (DME) detected. Hard exudates and fluid accumulation
 in close proximity to the fovea, threatening central visual acuity.
----------------------------------------------------------------------
 RECOMMENDED ACTIONS:
  1. Immediate referral to a Vitreoretinal Specialist for detailed fluorescein
     angiography (FFA) or Optical Coherence Tomography (OCT).
  2. Evaluate for intravitreal anti-VEGF injections (e.g., Aflibercept,
     Ranibizumab) or focal macular laser photocoagulation.
  3. Intensive glycemic control (target HbA1c < 7.0%) and strict blood pressure
     management under endocrinologist guidance.
----------------------------------------------------------------------
 Grad-CAM Visual   : outputs/gradcam_samples/IDRiD_001_gradcam.png
======================================================================
```

Grad-CAM multi-panel visual saved in `outputs/gradcam_samples/IDRiD_001_gradcam.png` containing:
1. Raw Retinal Fundus
2. Contrast-Enhanced CLAHE (Vessel & Lesion Accentuation)
3. DR Attention Heatmap (Focus on microaneurysms/hemorrhages)
4. DME Attention Heatmap (Focus on fovea/macular exudates)

---

### 3. Clinical Medical Imaging Workstation (`src/server.py` & `src/web/`)

Launch the medical workstation web application:
```powershell
python src/server.py
```
*Accessible at `http://localhost:5000`*

Features:
- **Medical Imaging Viewport**: High-resolution zoom, pan, fit-to-screen, and split-comparison tools.
- **Multi-Layer Diagnostic Selector**: Real-time switching between Raw Fundus, CLAHE Contrast-Enhanced, Ben Graham Color Normalization, DR Grad-CAM, DME Grad-CAM, Multi-Scale Fused CAM++, and Discrete Lesion Bounding Boxes.
- **Precision Opacity Blend Slider**: Dynamic alpha blending of activation heatmaps directly onto retinal parenchyma.
- **Multilingual Localization & RTL Support**: Native instant localization across 6 languages (English, Hindi, Nepali, Tamil, Arabic, Urdu) with full bidirectional layout mirroring.
- **Safety-First Triage Engine**: Policy switching (Screening, Balanced, Specificity) with cumulative referral risk tracking.
- **Discrete Lesion Quantification**: 8-connected component analysis reporting exact bounding boxes `(X, Y, W, H)`, centroids, pixel areas, and peak attention percentages.
- **Printable Clinical Ophthalmic Report**: One-click print / PDF export with hospital header, diagnostic breakdown, and specialist signature line.

---

### 4. Alternative / Legacy Streamlit Application (`src/app.py`)

If you prefer the Streamlit dashboard:
```powershell
streamlit run src/app.py
```
*Accessible at `http://localhost:8501`*

---

### 5. Exploratory Data Analysis (`notebooks/01_eda.ipynb`)

Launch Jupyter to explore data distributions and fundus preprocessing:
```powershell
jupyter notebook notebooks/01_eda.ipynb
```
*Visualizes label distributions, class proportions, DR vs DME co-occurrence heatmaps, and side-by-side filtering comparisons.*


<img src="retinaxai-17-header-triage.svg" alt="Triage rubric" width="100%"/>

<img src="retinaxai-18-risk.svg" alt="Three triage levels" width="100%"/>

| DR Severity Grade | DME Status | Clinical Risk Level | Urgency / Follow-Up | Clinical Actions |
| :--- | :--- | :--- | :--- | :--- |
| **Grade 0**: No DR | No DME | 🟢 **LOW RISK** | Routine (12 months) | Annual comprehensive dilated eye examination. Maintain optimal glycemic and BP control. |
| **Grade 1**: Mild NPDR | No DME | 🟡 **MEDIUM RISK** | Moderate (3–6 months) | Dilated fundus examination in 3-6 months. Optimize HbA1c (<7.0%). Daily Amsler grid self-check. |
| **Grade 2**: Moderate NPDR | No DME | 🟡 **MEDIUM RISK** | Moderate (3–6 months) | Retinal follow-up in 3-6 months. Manage serum lipids, blood pressure, and renal function. |
| **Grade 3**: Severe NPDR | Any | 🔴 **HIGH RISK** | Urgent (< 2–4 weeks) | Immediate retina specialist referral. High risk of rapid progression to proliferative disease. |
| **Grade 4**: Proliferative DR | Any | 🔴 **HIGH RISK** | Urgent (< 2–4 weeks) | Urgent vitreoretinal referral. Evaluate for Panretinal Photocoagulation (PRP) and vitrectomy. |
| Any Grade (0–4) | **DME Present** | 🔴 **HIGH RISK** | Urgent (< 2–4 weeks) | Urgent retina specialist referral. Assess for intravitreal Anti-VEGF injections / macular laser. |


<img src="retinaxai-08-divider.svg" alt="" width="100%"/>

<img src="retinaxai-19-header-metrics.svg" alt="Evaluation metrics" width="100%"/>

- **Quadratic Weighted Kappa (QWK)**: Measures agreement between predicted and true DR grades, penalizing larger ordinal grading errors quadratically (the benchmark metric in clinical DR trials).
- **Multi-Task Loss**: Joint objective $\mathcal{L}_{total} = \lambda_{DR} \mathcal{L}_{CE} + \lambda_{DME} \mathcal{L}_{BCE}$.
- **Area Under ROC Curve (ROC-AUC)**: Evaluates DME discrimination sensitivity vs. specificity.
- **F1 Score, Sensitivity, and Specificity**: Tracks diagnostic balance across minority severe classes.


<img src="retinaxai-20-header-team.svg" alt="Team" width="100%"/>

- **Project**: RetinaXAI (Explainable AI-Based Detection of DR & DME)
- **Institution**: Anjuman Institute of Technology & Management (AITM), Department of Computer Science & Engineering
- **Guide**: Mr. Affan
- **Team Members**: Shahzan (2AB23CD011), Shuraiq (2AB23CD018), Rayan (2AB23CD022), Raqi (2AB23CD021)


<img src="retinaxai-21-footer.svg" alt="RetinaXAI. Thanks for visiting." width="100%"/>
