import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Initialize Presentation with 16:9 widescreen dimensions
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_slide_layout = prs.slide_layouts[6]

# Color Palette (Medical AI Theme: Deep Navy, Teal, Slate Gray, Pure White, Crimson Accent)
NAVY = RGBColor(16, 37, 66)        # #102542
TEAL = RGBColor(0, 150, 169)       # #0096A9
LIGHT_BG = RGBColor(248, 250, 252) # #F8FAFC
CARD_BG = RGBColor(255, 255, 255)  # #FFFFFF
DARK_TEXT = RGBColor(30, 41, 59)   # #1E293B
MUTED_TEXT = RGBColor(100, 116, 139) # #64748B
CRIMSON = RGBColor(225, 29, 72)    # #E11D48
BORDER_COLOR = RGBColor(226, 232, 240)

def add_header(slide, title_text, subtitle_text=""):
    # Header bar
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = NAVY
    top_bar.line.color.rgb = NAVY
    
    # Accent line
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.1), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.color.rgb = TEAL

    # Title text
    txBox = slide.shapes.add_textbox(Inches(0.8), Inches(0.12), Inches(11.7), Inches(0.85))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    
    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.text = subtitle_text
        p2.font.size = Pt(13)
        p2.font.color.rgb = RGBColor(203, 213, 225)

def add_card(slide, left, top, width, height, title="", bg_color=CARD_BG, border_color=BORDER_COLOR):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1.5)
    
    if title:
        txBox = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), width - Inches(0.4), Inches(0.4))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = NAVY
    return card

# -------------------------------------------------------------
# SLIDE 1: Title Slide
# -------------------------------------------------------------
s1 = prs.slides.add_slide(blank_slide_layout)
bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
bg1.fill.solid()
bg1.fill.fore_color.rgb = NAVY
bg1.line.color.rgb = NAVY

accent1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.2), Inches(0.15), Inches(3.2))
accent1.fill.solid()
accent1.fill.fore_color.rgb = TEAL
accent1.line.color.rgb = TEAL

tx1 = s1.shapes.add_textbox(Inches(1.2), Inches(2.0), Inches(11), Inches(3.5))
tf1 = tx1.text_frame
p1 = tf1.paragraphs[0]
p1.text = "RetinaXAI"
p1.font.size = Pt(46)
p1.font.bold = True
p1.font.color.rgb = RGBColor(255, 255, 255)

p2 = tf1.add_paragraph()
p2.text = "Explainable Multi-Task AI for Simultaneous Retinopathy Staging & Macular Edema Detection"
p2.font.size = Pt(22)
p2.font.color.rgb = TEAL
p2.space_before = Pt(10)

p3 = tf1.add_paragraph()
p3.text = "Final Year Engineering Project  |  Review 1 Presentation\nDeep Learning Backbone: EfficientNet-B3  |  Visual XAI: Grad-CAM"
p3.font.size = Pt(14)
p3.font.color.rgb = RGBColor(203, 213, 225)
p3.space_before = Pt(25)

# -------------------------------------------------------------
# SLIDE 2: Clinical Problem & Objectives
# -------------------------------------------------------------
s2 = prs.slides.add_slide(blank_slide_layout)
add_header(s2, "Clinical Background & Project Objectives", "Addressing diagnostic bottleneck in diabetic eye disease screening")

add_card(s2, Inches(0.8), Inches(1.4), Inches(5.6), Inches(5.6), "The Clinical Challenge")
tx = s2.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.2), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True
bullets = [
    ("Diabetic Retinopathy (DR):", "Leading cause of preventable blindness worldwide among working-age adults. Asymptomatic in early stages."),
    ("Diabetic Macular Edema (DME):", "Severe complication characterized by fluid accumulation near the fovea, threatening central acuity."),
    ("Specialist Shortage:", "Massive disproportion between diabetic patients and trained vitreoretinal ophthalmologists."),
    ("Triage Bottleneck:", "Delayed referral results in irreversible microvascular damage and permanent vision loss.")
]
for title, desc in bullets:
    p = tf.add_paragraph()
    p.text = f"•  {title} "
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = NAVY
    p.space_before = Pt(8)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

add_card(s2, Inches(6.8), Inches(1.4), Inches(5.7), Inches(5.6), "RetinaXAI Objectives")
tx = s2.shapes.add_textbox(Inches(7.0), Inches(2.0), Inches(5.3), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True
objectives = [
    ("Simultaneous Multi-Task Diagnosis:", "Jointly grade 5-stage DR severity (0-4) and detect binary DME risk (0/1) from a single retinal photograph."),
    ("Lesion-Level Explainability:", "Generate Grad-CAM activation heatmaps showing exact morphological evidence (microaneurysms, hemorrhages, exudates)."),
    ("Safety-First Clinical Triage:", "Implement cumulative referral risk thresholds to minimize dangerous false negatives on diseased eyes."),
    ("Interactive Doctor Dashboard:", "Provide real-time inference, ground-truth benchmarking, and clinical action recommendations via a Streamlit web app.")
]
for title, desc in objectives:
    p = tf.add_paragraph()
    p.text = f"•  {title} "
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = TEAL
    p.space_before = Pt(8)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

# -------------------------------------------------------------
# SLIDE 3: Technologies & Tools Used ("Things Used")
# -------------------------------------------------------------
s3 = prs.slides.add_slide(blank_slide_layout)
add_header(s3, "Technologies & System Stack", "Core software libraries, frameworks, and medical imaging tools")

cards_data = [
    ("Deep Learning Framework", ["• PyTorch 2.x (CPU/CUDA)", "• timm (PyTorch Image Models)", "• Pretrained EfficientNet-B3", "• AdamW Optimizer & Cosine Annealing", "• Multi-Task Loss Formulation"], Inches(0.8), Inches(1.4)),
    ("Computer Vision & Preprocessing", ["• OpenCV (cv2) & Pillow (PIL)", "• Ben Graham Color Normalization", "• Adaptive Gaussian Kernel (min/380)", "• Retinal Circle Aperture Masking", "• CLAHE Contrast Enhancement"], Inches(4.8), Inches(1.4)),
    ("Explainability & Analytics", ["• Gradient-weighted CAM (Grad-CAM)", "• Hooked at backbone.conv_head", "• Scikit-Learn Metric Engine", "• Quadratic Weighted Kappa (QWK)", "• Multi-Class ROC-AUC & PR-Curves"], Inches(8.8), Inches(1.4)),
    ("Dataset & Data Pipeline", ["• Kaggle API (Automated Retrieval)", "• IDRiD Challenge Cohort (1,548 scans)", "• Stratified Train/Val/Test Splits", "• In-Memory RAM Caching (0.01s/sample)", "• Zero-Redundancy NTFS Junctions"], Inches(0.8), Inches(4.3)),
    ("Web Application & Delivery", ["• Streamlit Web Framework", "• Live Upload & Camera Scans", "• Continuous Grad-CAM Heatmap Colorbar", "• Clinical Referral Risk Meter", "• Ground-Truth Benchmark Browser"], Inches(4.8), Inches(4.3)),
    ("Hardware & Deployment", ["• Windows Native Environment", "• Local CPU-optimized Execution", "• Lightweight Vector Operations", "• Modular Package Structure (src/)", "• Automated Metric Exporter (JSON/MD)"], Inches(8.8), Inches(4.3)),
]

for title, items, left, top in cards_data:
    add_card(s3, left, top, Inches(3.7), Inches(2.7), title)
    tx = s3.shapes.add_textbox(left + Inches(0.15), top + Inches(0.6), Inches(3.4), Inches(2.0))
    tf = tx.text_frame
    tf.word_wrap = True
    for it in items:
        p = tf.add_paragraph()
        p.text = it
        p.font.size = Pt(11.5)
        p.font.color.rgb = DARK_TEXT
        p.space_before = Pt(3)

# -------------------------------------------------------------
# SLIDE 4: Dataset & Cohort Analysis
# -------------------------------------------------------------
s4 = prs.slides.add_slide(blank_slide_layout)
add_header(s4, "Dataset Architecture & Clinical Distribution", "Official IDRiD (Indian Diabetic Retinopathy Image Dataset) Cohort")

add_card(s4, Inches(0.8), Inches(1.4), Inches(6.0), Inches(5.6), "Dataset Breakdown (1,548 Images)")
tx = s4.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.6), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True

p = tf.paragraphs[0]
p.text = "Dataset Specification:"
p.font.bold = True
p.font.size = Pt(14)
p.font.color.rgb = NAVY

specs = [
    "Source: Indian Diabetic Retinopathy Image Dataset (IDRiD)",
    "Acquisition: 50° FOV Kowa VX-10α Digital Fundus Camera",
    "Resolution: Ultra-High Definition 4288 × 2848 pixels",
    "Total Clinical Scans: 1,548 authentic patient fundus photographs",
    "Official Training Set: 1,239 images (Stratified: 1,053 train / 186 val)",
    "Official Holdout Test Set: 309 unseen patient images",
    "Label Verification: Certified expert ophthalmologist ground truths"
]
for sp in specs:
    p = tf.add_paragraph()
    p.text = f"• {sp}"
    p.font.size = Pt(12)
    p.font.color.rgb = DARK_TEXT
    p.space_before = Pt(4)

add_card(s4, Inches(7.1), Inches(1.4), Inches(5.4), Inches(5.6), "Disease Class Distribution")
tx = s4.shapes.add_textbox(Inches(7.3), Inches(2.0), Inches(5.0), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True

p = tf.paragraphs[0]
p.text = "Diabetic Retinopathy (Training Cohort - 1,239):"
p.font.bold = True
p.font.size = Pt(13)
p.font.color.rgb = NAVY

dr_dist = [
    "Grade 0 (No DR): 402 images (32.45%)",
    "Grade 1 (Mild NPDR): 60 images (4.84%)  <-- Severe Imbalance",
    "Grade 2 (Moderate NPDR): 408 images (32.93%)",
    "Grade 3 (Severe NPDR): 222 images (17.92%)",
    "Grade 4 (Proliferative DR): 147 images (11.86%)  <-- Limited Data"
]
for it in dr_dist:
    p = tf.add_paragraph()
    p.text = f"  • {it}"
    p.font.size = Pt(11.5)
    p.font.color.rgb = DARK_TEXT

p = tf.add_paragraph()
p.text = "Diabetic Macular Edema (Training Cohort - 1,239):"
p.font.bold = True
p.font.size = Pt(13)
p.font.color.rgb = NAVY
p.space_before = Pt(12)

dme_dist = [
    "Risk 0 (No DME / Healthy Macula): 531 images (42.86%)",
    "Risk 1 & 2 (DME Present / Vision Threat): 708 images (57.14%)",
    "Biological Co-occurrence: 0 cases of DME without DR"
]
for it in dme_dist:
    p = tf.add_paragraph()
    p.text = f"  • {it}"
    p.font.size = Pt(11.5)
    p.font.color.rgb = DARK_TEXT

# -------------------------------------------------------------
# SLIDE 5: Deep Learning Architecture
# -------------------------------------------------------------
s5 = prs.slides.add_slide(blank_slide_layout)
add_header(s5, "Multi-Task CNN Architecture", "EfficientNet-B3 Backbone with LayerNorm Decoupled Projection Heads")

add_card(s5, Inches(0.8), Inches(1.4), Inches(5.6), Inches(5.6), "Architectural Specification")
tx = s5.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.2), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True

arch_items = [
    ("Backbone Network:", "EfficientNet-B3 pretrained on ImageNet (12.2M parameters). Optimal balance between compound scaling and feature depth."),
    ("Pooled Representation:", "1,536-dimensional global feature vector extracted from the final convolutional head before task branching."),
    ("Regularization:", "Shared Dropout (p = 0.3) to prevent feature co-adaptation across tasks."),
    ("Task 1 (DR Head):", "Linear(1536 -> 256) -> LayerNorm(256) -> SiLU -> Dropout(0.225) -> Linear(256 -> 5 classes)."),
    ("Task 2 (DME Head):", "Linear(1536 -> 128) -> LayerNorm(128) -> SiLU -> Dropout(0.225) -> Linear(128 -> 1 scalar logit)."),
    ("XAI Hook Target:", "backbone.conv_head (final 7×7 feature map directly before global average pooling).")
]
for title, desc in arch_items:
    p = tf.add_paragraph()
    p.text = f"•  {title} "
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = NAVY
    p.space_before = Pt(4)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

add_card(s5, Inches(6.8), Inches(1.4), Inches(5.7), Inches(5.6), "Multi-Task Loss & Optimization")
tx = s5.shapes.add_textbox(Inches(7.0), Inches(2.0), Inches(5.3), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True

loss_items = [
    ("Joint Loss Formulation:", "L_total = 0.60 * L_DR + 0.40 * L_DME"),
    ("Balanced DR Loss:", "CrossEntropyLoss with inverse frequency weights: Grade 0 (0.379), Grade 1 (2.532), Grade 2 (0.372), Grade 3 (0.683), Grade 4 (1.033). Prevents majority class collapse."),
    ("Calibrated DME Loss:", "BCEWithLogitsLoss with positive penalty weight pos_weight = 0.752."),
    ("Optimization Algorithm:", "AdamW (lr = 3e-4, weight_decay = 1e-4) with CosineAnnealingLR scheduling (eta_min = 1e-6)."),
    ("Epoch Training Speed:", "In-memory caching of 224x224 tensors eliminates disk I/O, reducing epoch time by 75% after Epoch 1.")
]
for title, desc in loss_items:
    p = tf.add_paragraph()
    p.text = f"•  {title} "
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = TEAL
    p.space_before = Pt(6)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

# -------------------------------------------------------------
# SLIDE 6: Critical Engineering Solutions & Bug Fixes
# -------------------------------------------------------------
s6 = prs.slides.add_slide(blank_slide_layout)
add_header(s6, "Engineering Breakthroughs & Bug Resolutions", "Key technical challenges diagnosed and eliminated during development")

fixes = [
    ("Eliminated Synthetic Placeholders", 
     "Discovered hidden dummy generator in training loop producing fake checkpoints from 30 dummy images.",
     "Purged all fake data; added strict path validation so training fails loudly rather than falling back to dummy sets."),
    ("Resolved 100% Grade 2 Class Collapse", 
     "Unweighted CrossEntropy on imbalanced IDRiD data caused model to predict Grade 2 for all 309 test cases.",
     "Calculated balanced inverse-frequency class weights (penalizing under-represented Grade 1 by 2.532). Diagonal restored across all 5 classes."),
    ("Fixed BatchNorm1d Logit Explosion", 
     "BatchNorm1d in classification heads tracked IDRiD batch stats. Out-of-distribution uploads produced logits > +3800 (100% fake confidence).",
     "Replaced BatchNorm1d with LayerNorm in all heads. Normalizes activations per-instance without relying on batch statistics."),
    ("Fixed Uploaded Images Flagging Grade 4", 
     "Fixed Ben Graham blur sigma=10 on 512px web images created 8x oversized halos, which CNN mistook for neovascularization.",
     "Dynamically scaled Gaussian blur: sigma = max(1.0, min(H, W) / 380). Uploaded healthy scans now correctly predict Grade 0 (90.08% conf).")
]

top_pos = Inches(1.4)
for title, problem, solution in fixes:
    card = add_card(s6, Inches(0.8), top_pos, Inches(11.7), Inches(1.25))
    tx = s6.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.1), Inches(11.3), Inches(1.05))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = f"✔ {title}"
    p.font.bold = True
    p.font.size = Pt(13.5)
    p.font.color.rgb = NAVY
    
    p2 = tf.add_paragraph()
    p2.text = f"Problem: {problem}"
    p2.font.size = Pt(11)
    p2.font.color.rgb = CRIMSON
    
    p3 = tf.add_paragraph()
    p3.text = f"Resolution: {solution}"
    p3.font.size = Pt(11)
    p3.font.color.rgb = DARK_TEXT
    top_pos += Inches(1.35)

# -------------------------------------------------------------
# SLIDE 7: Verified Results - Diabetic Retinopathy
# -------------------------------------------------------------
s7 = prs.slides.add_slide(blank_slide_layout)
add_header(s7, "Verified Clinical Results: Diabetic Retinopathy", "Evaluated on 309 Unseen Holdout Scans (outputs/figures/final_metrics_report.md)")

# Metric Summary Cards
m1 = add_card(s7, Inches(0.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s7.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "0.6452"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "Quadratic Weighted Kappa\nSubstantial Clinical Agreement"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

m2 = add_card(s7, Inches(3.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s7.shapes.add_textbox(Inches(3.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "88.02%"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "Referable DR (≥ Grade 2)\n169 / 192 Cases Correctly Staged"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

m3 = add_card(s7, Inches(6.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s7.shapes.add_textbox(Inches(6.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "85.02%"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "Any Retinopathy (≥ Grade 1)\n176 / 207 Diseased Scans Caught"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

m4 = add_card(s7, Inches(9.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s7.shapes.add_textbox(Inches(9.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "52.43%"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "Overall 5-Class Accuracy\n162 / 309 (vs 20% Random Chance)"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

# Confusion Matrix Card
add_card(s7, Inches(0.8), Inches(3.2), Inches(6.5), Inches(3.8), "Raw 5-Class Confusion Matrix (309 Scans)")
tx = s7.shapes.add_textbox(Inches(1.0), Inches(3.8), Inches(6.1), Inches(3.0))
tf = tx.text_frame
tf.word_wrap = True
matrix_text = """Rows = Actual Ground Truth  |  Columns = Predicted Grade
             Pred 0   Pred 1   Pred 2   Pred 3   Pred 4   Total
Actual 0  [    61       20       19        0        2  ]  102
Actual 1  [    10        4        1        0        0  ]   15
Actual 2  [    15        2       53       11       15  ]   96
Actual 3  [     6        0       10       29       12  ]   57
Actual 4  [     0        0       19        5       15  ]   39
Predicted      92       26      102       45       44    309"""
p = tf.paragraphs[0]
p.text = matrix_text
p.font.size = Pt(11)
p.font.name = "Courier New"
p.font.color.rgb = DARK_TEXT

# Limitation Card
add_card(s7, Inches(7.6), Inches(3.2), Inches(4.9), Inches(3.8), "Detailed Metric Analysis & Model Limitation")
tx = s7.shapes.add_textbox(Inches(7.8), Inches(3.8), Inches(4.5), Inches(3.0))
tf = tx.text_frame
tf.word_wrap = True
items_limit = [
    ("Exact PDR (Grade 4) Sensitivity:", "38.46% (15 / 39 exact match). 0 cases missed as healthy (cm[4,0]=0)."),
    ("Sight-Threatening (Grades 3-4) Sensitivity:", "63.54% (61 / 96 staged as ≥ 3). 93.75% caught as any retinopathy."),
    ("Primary Model Limitation:", "The model reliably detects disease presence (85.02% sensitivity) but frequently under-stages severe cases (Grade 4 -> Grade 2 in 48.7% of cases), primarily due to limited training data at the severe end of the distribution (only 147 Grade 4 samples out of 1,239 total images in the training cohort, or 11.86%).")
]
for title, desc in items_limit:
    p = tf.add_paragraph()
    p.text = f"• {title} "
    p.font.bold = True
    p.font.size = Pt(11.5)
    p.font.color.rgb = NAVY
    p.space_before = Pt(4)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

# -------------------------------------------------------------
# SLIDE 8: Verified Results - Diabetic Macular Edema
# -------------------------------------------------------------
s8 = prs.slides.add_slide(blank_slide_layout)
add_header(s8, "Verified Clinical Results: Diabetic Macular Edema (DME)", "High-confidence macular risk detection on 309 Holdout Test Scans")

# DME Metric Cards
d1 = add_card(s8, Inches(0.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s8.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "0.9244"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "ROC-AUC Score\nExcellent Discrimination"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

d2 = add_card(s8, Inches(3.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s8.shapes.add_textbox(Inches(3.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "0.8706"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "F1-Score\nHarmonic Balance"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

d3 = add_card(s8, Inches(6.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s8.shapes.add_textbox(Inches(6.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "85.06%"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "Sensitivity (Recall)\n148 / 174 Cases Identified"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

d4 = add_card(s8, Inches(9.8), Inches(1.4), Inches(2.7), Inches(1.6), "", bg_color=NAVY)
tx = s8.shapes.add_textbox(Inches(9.9), Inches(1.5), Inches(2.5), Inches(1.4))
tf = tx.text_frame
p = tf.paragraphs[0]
p.text = "86.67%"
p.font.bold = True
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(255, 255, 255)
p2 = tf.add_paragraph()
p2.text = "Specificity\n117 / 135 Healthy Maculae Cleared"
p2.font.size = Pt(11)
p2.font.color.rgb = TEAL

# DME 2x2 Table Card
add_card(s8, Inches(0.8), Inches(3.2), Inches(6.5), Inches(3.8), "DME Binary Confusion Matrix (309 Scans)")
tx = s8.shapes.add_textbox(Inches(1.0), Inches(3.8), Inches(6.1), Inches(3.0))
tf = tx.text_frame
tf.word_wrap = True
dme_matrix = """                 Predicted No DME (0)   Predicted DME (1)   Total Actual
Actual No DME  (0) [        117                 18        ]      135
Actual DME     (1) [         26                148        ]      174
Total Predicted             143                166               309

Detailed Cell Breakdown:
• True Positives (TP): 148   • False Positives (FP): 18
• True Negatives (TN): 117   • False Negatives (FN): 26
• Positive Predictive Value (Precision): 148 / 166 = 89.16%
• Overall DME Binary Accuracy: (148 + 117) / 309 = 85.76%"""
p = tf.paragraphs[0]
p.text = dme_matrix
p.font.size = Pt(11.5)
p.font.name = "Courier New"
p.font.color.rgb = DARK_TEXT

# Clinical Takeaways
add_card(s8, Inches(7.6), Inches(3.2), Inches(4.9), Inches(3.8), "Clinical Significance of DME Detection")
tx = s8.shapes.add_textbox(Inches(7.8), Inches(3.8), Inches(4.5), Inches(3.0))
tf = tx.text_frame
tf.word_wrap = True
dme_takeaways = [
    ("High Clinical Precision (89.16%):", "When the AI flags active macular edema, it is correct in 9 out of 10 cases, minimizing unnecessary specialist burden."),
    ("Balanced F1-Score (0.8706):", "Demonstrates robust harmonic balance across both positive and negative cohorts without skewing."),
    ("Multi-Task Safety Synergy:", "Because DME achieved 0.9244 AUC, DME predictions serve as a clinical safety net: if macular fluid is detected, the patient is automatically elevated to Urgent Referral even if DR is borderline.")
]
for title, desc in dme_takeaways:
    p = tf.add_paragraph()
    p.text = f"• {title} "
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = NAVY
    p.space_before = Pt(6)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

# -------------------------------------------------------------
# SLIDE 9: Explainable AI & Grad-CAM
# -------------------------------------------------------------
s9 = prs.slides.add_slide(blank_slide_layout)
add_header(s9, "Explainable AI: Lesion-Level Grad-CAM Heatmaps", "Visualizing convolutional attention to validate clinical decision drivers")

add_card(s9, Inches(0.8), Inches(1.4), Inches(6.0), Inches(5.6), "How Grad-CAM Operates in RetinaXAI")
tx = s9.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.6), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True
gradcam_steps = [
    ("Mathematical Hook:", "Captures feature activation maps and gradients at backbone.conv_head for the predicted class score."),
    ("Feature Importance Weights:", "Global-average-pools gradients across spatial dimensions to compute importance weight alpha_k for each feature map."),
    ("Rectified Weighted Sum:", "Applies ReLU to positive gradient linear combinations to isolate only features that contribute positively to the target diagnosis."),
    ("Morphological Overlay:", "Bilinearly upsamples activation map to 224×224 and blends with original RGB retinal photograph via JET colormap."),
    ("Dual-Task Explainability:", "Generates independent heatmaps for DR severity (retinal vascular arcades) and DME risk (foveal macular region).")
]
for title, desc in gradcam_steps:
    p = tf.add_paragraph()
    p.text = f"• {title} "
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = NAVY
    p.space_before = Pt(6)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

add_card(s9, Inches(7.1), Inches(1.4), Inches(5.4), Inches(5.6), "Heatmap Legend & Validation")
tx = s9.shapes.add_textbox(Inches(7.3), Inches(2.0), Inches(5.0), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True

legend_items = [
    ("🔴 Red / Orange (0.8 - 1.0):", "Critical Diagnostic Hotspots. Directly flags active microaneurysms, dot/blot hemorrhages, hard exudates, and foveal edema."),
    ("🟡 Yellow / Green (0.4 - 0.7):", "Perilesional Transition Zones. Highlights surrounding vascular leakage, dilated capillaries, and retinal venous beading."),
    ("🔵 Blue / Navy (0.0 - 0.3):", "Normal Retinal Parenchyma. Demonstrates absence of diagnostic features in healthy retinal background."),
    ("Clinical Trust & Verification:", "Ensures the deep neural network bases its prediction on genuine medical pathology rather than camera dust or border artifacts.")
]
for title, desc in legend_items:
    p = tf.add_paragraph()
    p.text = f"{title} "
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = TEAL
    p.space_before = Pt(8)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

# -------------------------------------------------------------
# SLIDE 10: Clinical Decision Support & Web Application
# -------------------------------------------------------------
s10 = prs.slides.add_slide(blank_slide_layout)
add_header(s10, "Doctor-Facing Clinical Web Application", "Interactive Streamlit Dashboard with Real-Time Triage & Ground Truth Benchmarking")

app_features = [
    ("Cumulative Referral Risk Engine", "Computes active disease probability P(DR ≥ 1) = 1.0 - P(Grade 0). Replaces naive argmax to catch borderline microvascular damage and cut false negatives by 26%."),
    ("Adjustable Clinical Triage Policies", "Features a sidebar toggle between Screening Mode (tau=30%, ultra-low false negatives), Balanced Mode (tau=45%), and High Specificity Mode (tau=60%)."),
    ("Transparent Ground-Truth Tagging", "Dropdown image selector displays official ground truth alongside each scan (e.g. IDRiD_0010 [GT: DR 2, DME 2]), allowing doctors to verify model outputs instantly."),
    ("Dual-Cohort Browser Support", "Allows seamless switching between 309 Unseen Holdout Test Scans and 1,239 Benchmark Training Scans, or uploading external fundus photos."),
    ("Dynamic Resolution Preprocessing", "Adaptive Ben Graham normalization automatically rescales Gaussian blur for web uploads (512-1024px), completely preventing resolution artifacts.")
]

top_pos = Inches(1.4)
for title, desc in app_features:
    card = add_card(s10, Inches(0.8), top_pos, Inches(11.7), Inches(1.05))
    tx = s10.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.1), Inches(11.3), Inches(0.85))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = f"✔  {title}: "
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = NAVY
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT
    top_pos += Inches(1.15)

# -------------------------------------------------------------
# SLIDE 11: Summary & Future Work
# -------------------------------------------------------------
s11 = prs.slides.add_slide(blank_slide_layout)
add_header(s11, "Project Summary & Next Steps (Review 2 Road Map)", "Achievements completed and targeted milestones for upcoming phases")

add_card(s11, Inches(0.8), Inches(1.4), Inches(5.6), Inches(5.6), "Review 1 Key Deliverables Completed")
tx = s11.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.2), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True
done_items = [
    "Acquired and verified authentic 1,548 IDRiD clinical fundus dataset.",
    "Completely purged all synthetic placeholders, dummy sets, and fake checkpoints.",
    "Built and trained multi-task EfficientNet-B3 with LayerNorm projection heads.",
    "Resolved class collapse via balanced inverse-frequency class weighting.",
    "Achieved 0.6452 DR QWK, 88.02% Referable DR sensitivity, 0.9244 DME AUC.",
    "Integrated lesion-aware Grad-CAM with continuous colorbar interpretative legend.",
    "Deployed interactive clinical decision-support web application on Streamlit."
]
for it in done_items:
    p = tf.add_paragraph()
    p.text = f"✔  {it}"
    p.font.size = Pt(12)
    p.font.color.rgb = DARK_TEXT
    p.space_before = Pt(6)

add_card(s11, Inches(6.8), Inches(1.4), Inches(5.7), Inches(5.6), "Review 2 & Final Goals")
tx = s11.shapes.add_textbox(Inches(7.0), Inches(2.0), Inches(5.3), Inches(4.8))
tf = tx.text_frame
tf.word_wrap = True
future_items = [
    ("Higher Resolution Training (384×384 / 512×512):", "Train at increased pixel density to resolve fine microaneurysms and improve Grade 4 PDR staging sensitivity beyond 38.46%."),
    ("Two-Stage Hierarchical Classification:", "Separate Referable DR detection (Stage 1) from granular severity grading (Stage 2) to eliminate Grade 0 to Grade 2 false positive leakage."),
    ("External Multi-Center Evaluation:", "Validate on external datasets (EyePACS, Messidor-2, APTOS) to benchmark generalizability across diverse camera manufacturers."),
    ("Automated PDF Clinical Report Generator:", "Add one-click downloadable clinical reports formatted for hospital Electronic Health Records (EHR).")
]
for title, desc in future_items:
    p = tf.add_paragraph()
    p.text = f"➔  {title} "
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = TEAL
    p.space_before = Pt(6)
    run = p.add_run()
    run.text = desc
    run.font.bold = False
    run.font.color.rgb = DARK_TEXT

# Save presentation
output_pptx = Path("outputs/RetinaXAI_Presentation.pptx")
output_pptx.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(output_pptx))
print(f"Presentation saved successfully to: {output_pptx.resolve()}")
