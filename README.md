# Multi-Level Political Meme Classification System
**Tamil & Malayalam | Amrita School of Computing | Batch ID 7**

---

## Project Overview

A multimodal AI system that classifies political memes across **5 dimensions**:

| Dimension | Labels |
|-----------|--------|
| Sentiment | Positive / Negative / Neutral |
| Political Stance | Pro-Government / Opposition / Neutral |
| Misinformation | Factual / Misleading / Fake News |
| Target Demographic | Youth / General Public / Rural / Urban / Elderly |
| Topic Category | Economy / Governance / Healthcare / Infrastructure / Election / Social |

---

## Architecture

```
Meme Image  ──► ViT-base ──────────────────► img_features [768]
                                                    │
                              Cross-Modal Attention │
                                                    │
Meme Text   ──► MuRIL ────────────────────► text_features [768]
                                                    │
                              Fusion (concat + MLP) │
                                                    ▼
                                         fused [512]
                                              │
                    ┌─────────────────────────┼──────────────────────────┐
                    ▼         ▼               ▼          ▼               ▼
               Sentiment  Stance      Misinformation  Demographic     Topic
               Head(3)    Head(3)       Head(3)        Head(5)        Head(6)
```

**Why MuRIL?**
MuRIL (Multilingual Representations for Indian Languages) is trained specifically on Indian languages including Tamil and Malayalam — it significantly outperforms mBERT and XLM-R for Dravidian languages.

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare your dataset

**Option A — DravidianLangTech TSV format (text-only)**
```bash
# Convert Tamil training data
python prepare_dataset.py dravidian \
  --tsv tamil_train.tsv \
  --lang tamil \
  --imgdir data/images/tamil \
  --out data/tamil_converted.json

# Convert Malayalam training data
python prepare_dataset.py dravidian \
  --tsv malayalam_train.tsv \
  --lang malayalam \
  --imgdir data/images/malayalam \
  --out data/malayalam_converted.json

# Merge both
python prepare_dataset.py merge \
  --tamil data/tamil_converted.json \
  --malayalam data/malayalam_converted.json \
  --out data/merged.json

# Split into train/val/test (80/10/10)
python prepare_dataset.py split \
  --input data/merged.json \
  --outdir data/annotations
```

**Option B — Your own images + text files**
```bash
# Put image files in data/images/
# Put matching .txt files alongside each image
python prepare_dataset.py folder \
  --dir data/raw/tamil \
  --lang tamil \
  --out data/tamil_converted.json
```

**Option C — Test the pipeline immediately with synthetic data**
```bash
python prepare_dataset.py sample --n 100
# Creates data/annotations/train.json, val.json, test.json
```

### 3. Check dataset statistics
```bash
python prepare_dataset.py stats --input data/annotations/train.json
```

### 4. Train the model
```bash
# Full training (20 epochs, batch size 16)
python train.py --mode train

# Custom settings
python train.py --mode train --epochs 30 --batch 8

# Evaluate on val set
python train.py --mode eval --ckpt checkpoints/best_model.pt
```

### 5. Run inference
```bash
python train.py --mode predict \
  --ckpt checkpoints/best_model.pt \
  --text "இந்த அரசு மக்களை மறந்துவிட்டது!" \
  --image data/images/meme_001.jpg \
  --lang tamil
```

---

## Dataset Format

Each `train.json`, `val.json`, `test.json` is a list of:

```json
{
  "id": "tm_001",
  "image_path": "tm_001.jpg",
  "text": "இந்த அரசு மக்களை மறந்துவிட்டது!",
  "language": "tamil",
  "labels": {
    "sentiment":      "Negative",
    "stance":         "Opposition",
    "misinformation": "Misleading",
    "demographic":    "General Public",
    "topic":          "Governance"
  }
}
```

Place all images in `data/images/`.

---

## File Structure

```
meme_classifier/
├── train.py              ← Main training pipeline
├── prepare_dataset.py    ← Dataset conversion & splitting
├── requirements.txt      ← Python dependencies
├── README.md
├── data/
│   ├── images/           ← All meme images go here
│   └── annotations/
│       ├── train.json    ← 80% of data
│       ├── val.json      ← 10% of data
│       └── test.json     ← 10% of data
└── checkpoints/          ← Saved model checkpoints (auto-created)
```

---

## Training Tips for Local GPU

| Setting | Value | Reason |
|---------|-------|--------|
| Batch size | 16 (8 if <8GB VRAM) | MuRIL + ViT are large |
| LR (encoders) | 2e-6 | Fine-tuning pre-trained layers |
| LR (heads) | 2e-5 | New classification layers |
| Epochs | 20–30 | Convergence typically by epoch 15 |
| Mixed precision | Enabled by default | Saves VRAM, speeds training |

For **8GB VRAM** (e.g. RTX 3070): use `--batch 8`
For **16GB+ VRAM** (e.g. RTX 3090, A100): use `--batch 32`

---

## Expected Results (Target)

| Dimension | Target F1 |
|-----------|-----------|
| Sentiment | 0.82+ |
| Stance | 0.78+ |
| Misinformation | 0.75+ |
| Demographic | 0.70+ |
| Topic | 0.80+ |
| **Mean F1** | **0.77+** |

---

## Authors
CH.SC.U4CSE23018 & CH.SC.U4CSE23052
Guide: Dr. Chandralekha M
Amrita School of Computing, 2025

# memesProject
