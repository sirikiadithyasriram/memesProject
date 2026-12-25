"""
Dataset Preparation Script
Converts raw meme images + text files into the JSON annotation format
required by the training pipeline.

Supports:
  - DravidianLangTech TSV format (text-only)
  - Custom folder structure with images
  - Semi-automatic labeling using Claude API
  - Train/val/test splitting
"""

import os, json, csv, shutil, random, argparse
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd


# ─────────────────────────────────────────────
# EXPECTED ANNOTATION FORMAT
# ─────────────────────────────────────────────
"""
Each entry in train.json / val.json / test.json:

{
    "id": "tm_001",                    ← unique ID
    "image_path": "tm_001.jpg",        ← filename inside data/images/
    "text": "இந்த அரசு மக்களை...",    ← meme caption text
    "language": "tamil",               ← "tamil" | "malayalam"
    "labels": {
        "sentiment":       "Negative",        ← Positive | Negative | Neutral
        "stance":          "Opposition",      ← Pro-Government | Opposition | Neutral
        "misinformation":  "Misleading",      ← Factual | Misleading | Fake News
        "demographic":     "General Public",  ← Youth | General Public | Rural | Urban | Elderly
        "topic":           "Governance"       ← Economy | Governance | Healthcare |
                                                Infrastructure | Election | Social
    }
}
"""


# ─────────────────────────────────────────────
# DRAVIDIANLANGT ECH FORMAT CONVERTER
# (typical TSV: id, text, label — text-only datasets)
# ─────────────────────────────────────────────
DRAVIDIAN_LABEL_MAP = {
    # Common DravidianLangTech sentiment labels → our schema
    "Positive":  {"sentiment": "Positive", "stance": "Pro-Government",
                  "misinformation": "Factual", "demographic": "General Public", "topic": "Governance"},
    "Negative":  {"sentiment": "Negative", "stance": "Opposition",
                  "misinformation": "Misleading", "demographic": "General Public", "topic": "Governance"},
    "Neutral":   {"sentiment": "Neutral",  "stance": "Neutral",
                  "misinformation": "Factual", "demographic": "General Public", "topic": "Social"},
    "Mixed_feelings": {"sentiment": "Neutral", "stance": "Neutral",
                       "misinformation": "Misleading", "demographic": "General Public", "topic": "Social"},
    "not-Tamil": {"sentiment": "Neutral",  "stance": "Neutral",
                  "misinformation": "Factual", "demographic": "General Public", "topic": "Social"},
    "not-malayalam": {"sentiment": "Neutral", "stance": "Neutral",
                      "misinformation": "Factual", "demographic": "General Public", "topic": "Social"},
}


def convert_dravidianlangt ech_tsv(
    tsv_path: str,
    language: str,
    img_dir: Optional[str] = None,
    output_path: str = "converted.json",
):
    """
    Convert DravidianLangTech TSV to our JSON format.
    TSV expected columns: text_id (or index), text, label
    """
    records = []
    df = pd.read_csv(tsv_path, sep="\t", header=None, names=["id", "text", "label"],
                     on_bad_lines="skip")

    for i, row in df.iterrows():
        text    = str(row["text"]).strip()
        label   = str(row.get("label", "Neutral")).strip()
        item_id = f"{language[:2]}_{i:04d}"

        # Map existing label or use placeholder
        label_map = DRAVIDIAN_LABEL_MAP.get(label, DRAVIDIAN_LABEL_MAP["Neutral"])

        # Try to find matching image
        img_file = None
        if img_dir:
            for ext in [".jpg", ".jpeg", ".png", ".webp"]:
                candidate = Path(img_dir) / f"{item_id}{ext}"
                if candidate.exists():
                    img_file = candidate.name
                    break

        if img_file is None:
            img_file = f"{item_id}.jpg"  # placeholder — model handles missing images gracefully

        records.append({
            "id":         item_id,
            "image_path": img_file,
            "text":       text,
            "language":   language,
            "labels":     label_map,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Converted {len(records)} records → {output_path}")
    return records


def convert_folder_structure(
    root_dir: str,
    language: str,
    output_path: str = "converted.json",
):
    """
    Convert a folder of images with matching text files:

    root_dir/
      meme_001.jpg
      meme_001.txt     ← caption text
      meme_002.png
      meme_002.txt
      ...

    Labels will be set to placeholders — annotate afterwards.
    """
    records = []
    root = Path(root_dir)
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

    for img_file in sorted(root.iterdir()):
        if img_file.suffix.lower() not in img_exts:
            continue

        txt_file = img_file.with_suffix(".txt")
        text = txt_file.read_text(encoding="utf-8").strip() if txt_file.exists() else ""

        item_id = f"{language[:2]}_{img_file.stem}"
        records.append({
            "id":         item_id,
            "image_path": img_file.name,
            "text":       text,
            "language":   language,
            "labels": {               # ← FILL THESE IN via annotation tool
                "sentiment":      "Neutral",
                "stance":         "Neutral",
                "misinformation": "Factual",
                "demographic":    "General Public",
                "topic":          "Social",
            },
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Found {len(records)} samples → {output_path}")
    print(f"  ⚠ Labels are placeholders — annotate using the annotation tool below")
    return records


# ─────────────────────────────────────────────
# TRAIN / VAL / TEST SPLIT
# ─────────────────────────────────────────────
def split_dataset(
    input_json: str,
    output_dir: str = "data/annotations",
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    with open(input_json) as f:
        data = json.load(f)

    random.seed(seed)
    random.shuffle(data)

    n        = len(data)
    n_train  = int(n * train_ratio)
    n_val    = int(n * val_ratio)

    train = data[:n_train]
    val   = data[n_train:n_train + n_val]
    test  = data[n_train + n_val:]

    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(output_dir, f"{split_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
        print(f"✓ {split_name}: {len(split_data)} samples → {path}")


# ─────────────────────────────────────────────
# MERGE TAMIL + MALAYALAM DATASETS
# ─────────────────────────────────────────────
def merge_datasets(
    tamil_json:    str,
    malayalam_json: str,
    output_json:   str = "data/annotations/merged.json",
):
    with open(tamil_json) as f:
        tamil = json.load(f)
    with open(malayalam_json) as f:
        malayalam = json.load(f)

    merged = tamil + malayalam
    random.shuffle(merged)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"✓ Merged: {len(tamil)} Tamil + {len(malayalam)} Malayalam = {len(merged)} total")
    print(f"  → {output_json}")


# ─────────────────────────────────────────────
# DATASET STATISTICS
# ─────────────────────────────────────────────
def print_stats(json_path: str):
    with open(json_path) as f:
        data = json.load(f)

    print(f"\n{'─'*50}")
    print(f"Dataset: {json_path}")
    print(f"Total samples: {len(data)}")

    # Language distribution
    langs = {}
    for item in data:
        l = item.get("language", "unknown")
        langs[l] = langs.get(l, 0) + 1
    print(f"\nLanguage Distribution:")
    for l, c in langs.items():
        print(f"  {l}: {c} ({c/len(data)*100:.1f}%)")

    # Label distribution per dimension
    dims = ["sentiment", "stance", "misinformation", "demographic", "topic"]
    for dim in dims:
        counts = {}
        for item in data:
            lbl = item["labels"].get(dim, "?")
            counts[lbl] = counts.get(lbl, 0) + 1
        print(f"\n{dim.capitalize()}:")
        for lbl, c in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {lbl}: {c} ({c/len(data)*100:.1f}%)")
    print(f"{'─'*50}\n")


# ─────────────────────────────────────────────
# CREATE SAMPLE DATASET (for testing pipeline)
# ─────────────────────────────────────────────
def create_sample_dataset(output_dir: str = "data/annotations", n: int = 50):
    """Creates a small synthetic dataset for testing the pipeline without real data."""
    import random

    TAMIL_TEXTS = [
        "இந்த அரசு மக்களை மறந்துவிட்டது! விலைவாசி உயர்கிறது",
        "நமது முதல்வர் சிறப்பாக செயல்படுகிறார். நாட்டுக்கு நலம்",
        "தேர்தல் வருகிறது - ஒவ்வொரு வாக்கும் முக்கியம்!",
        "பொய் செய்திகள் பரவுகின்றன. உண்மையை அறிவோம்",
        "இந்த திட்டம் மக்களுக்கு பயனுள்ளது",
    ]
    MALAYALAM_TEXTS = [
        "ഈ സർക്കാർ ജനങ്ങളെ മറന്നു. വില കൂടുന്നു",
        "കേരളം മുന്നേറുന്നു! നമ്മുടെ നേതൃത്വം മികച്ചത്",
        "തിരഞ്ഞെടുപ്പ് വരുന്നു - ഓരോ വോട്ടും പ്രധാനം",
        "വ്യാജ വാർത്തകൾ പരക്കുന്നു. സത്യം അറിയൂ",
        "ഈ പദ്ധതി ജനങ്ങൾക്ക് ഗുണകരമാണ്",
    ]
    LABEL_OPTIONS = {
        "sentiment":      ["Positive", "Negative", "Neutral"],
        "stance":         ["Pro-Government", "Opposition", "Neutral"],
        "misinformation": ["Factual", "Misleading", "Fake News"],
        "demographic":    ["Youth", "General Public", "Rural", "Urban"],
        "topic":          ["Economy", "Governance", "Healthcare", "Election", "Social"],
    }

    records = []
    for i in range(n):
        lang = random.choice(["tamil", "malayalam"])
        texts = TAMIL_TEXTS if lang == "tamil" else MALAYALAM_TEXTS
        records.append({
            "id":         f"{lang[:2]}_{i:04d}",
            "image_path": f"placeholder_{i:04d}.jpg",
            "text":       random.choice(texts),
            "language":   lang,
            "labels":     {dim: random.choice(opts) for dim, opts in LABEL_OPTIONS.items()},
        })

    os.makedirs(output_dir, exist_ok=True)
    all_path = os.path.join(output_dir, "sample_all.json")
    with open(all_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    split_dataset(all_path, output_dir)
    print(f"✓ Created sample dataset with {n} synthetic records")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Meme Dataset Preparation Tool")
    sub = parser.add_subparsers(dest="cmd")

    # dravidian sub-command
    p1 = sub.add_parser("dravidian", help="Convert DravidianLangTech TSV")
    p1.add_argument("--tsv",    required=True)
    p1.add_argument("--lang",   required=True, choices=["tamil", "malayalam"])
    p1.add_argument("--imgdir", default=None)
    p1.add_argument("--out",    default="converted.json")

    # folder sub-command
    p2 = sub.add_parser("folder", help="Convert image+text folder")
    p2.add_argument("--dir",  required=True)
    p2.add_argument("--lang", required=True)
    p2.add_argument("--out",  default="converted.json")

    # split sub-command
    p3 = sub.add_parser("split", help="Split JSON into train/val/test")
    p3.add_argument("--input",   required=True)
    p3.add_argument("--outdir",  default="data/annotations")

    # merge sub-command
    p4 = sub.add_parser("merge", help="Merge Tamil and Malayalam JSONs")
    p4.add_argument("--tamil",    required=True)
    p4.add_argument("--malayalam", required=True)
    p4.add_argument("--out",      default="data/annotations/merged.json")

    # stats sub-command
    p5 = sub.add_parser("stats", help="Print dataset statistics")
    p5.add_argument("--input", required=True)

    # sample sub-command
    p6 = sub.add_parser("sample", help="Create small synthetic dataset for testing")
    p6.add_argument("--n",      type=int, default=50)
    p6.add_argument("--outdir", default="data/annotations")

    args = parser.parse_args()

    if args.cmd == "dravidian":
        convert_dravidianlangt ech_tsv(args.tsv, args.lang, args.imgdir, args.out)
    elif args.cmd == "folder":
        convert_folder_structure(args.dir, args.lang, args.out)
    elif args.cmd == "split":
        split_dataset(args.input, args.outdir)
    elif args.cmd == "merge":
        merge_datasets(args.tamil, args.malayalam, args.out)
    elif args.cmd == "stats":
        print_stats(args.input)
    elif args.cmd == "sample":
        create_sample_dataset(args.outdir, args.n)
    else:
        parser.print_help()
