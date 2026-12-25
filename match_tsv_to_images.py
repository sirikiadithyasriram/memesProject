"""
=============================================================
  TSV → IMAGE MATCHER (No OCR needed!)
  Matches DravidianLangTech TSV text rows to your images
  by position: row 1 → 000.jpg, row 2 → 002.jpg, etc.
=============================================================
Run:
    python match_tsv_to_images.py
=============================================================
"""

import os, json, random
from pathlib import Path

# ── Paths ──
DATA_DIR          = Path("data")
IMG_DIR           = DATA_DIR / "images"
ANN_DIR           = DATA_DIR / "annotations"
RAW_DIR           = DATA_DIR / "raw"
TAMIL_IMG_DIR     = DATA_DIR / "my_images" / "tamil"
MALAYALAM_IMG_DIR = DATA_DIR / "my_images" / "malayalam"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SEED     = 42

# ── Label mapping ──
LABEL_MAP = {
    "Positive":       {"sentiment": "Positive", "stance": "Pro-Government",
                       "misinformation": "Factual",    "demographic": "General Public", "topic": "Governance"},
    "Negative":       {"sentiment": "Negative", "stance": "Opposition",
                       "misinformation": "Misleading", "demographic": "General Public", "topic": "Governance"},
    "Neutral":        {"sentiment": "Neutral",  "stance": "Neutral",
                       "misinformation": "Factual",    "demographic": "General Public", "topic": "Social"},
    "Mixed_feelings": {"sentiment": "Neutral",  "stance": "Neutral",
                       "misinformation": "Misleading", "demographic": "General Public", "topic": "Social"},
    "Offensive":      {"sentiment": "Negative", "stance": "Opposition",
                       "misinformation": "Misleading", "demographic": "General Public", "topic": "Social"},
    "Not_offensive":  {"sentiment": "Neutral",  "stance": "Neutral",
                       "misinformation": "Factual",    "demographic": "General Public", "topic": "Social"},
}
DEFAULT_LABELS = LABEL_MAP["Neutral"]


def parse_tsv(filepath: Path):
    """Parse TSV — handles 2-col (text, label) and 3-col (id, text, label)."""
    records = []
    if not filepath.exists():
        print(f"  ⚠  Not found: {filepath}")
        return records
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                text, label = parts[1].strip(), parts[2].strip()
            elif len(parts) == 2:
                text, label = parts[0].strip(), parts[1].strip()
            else:
                text, label = parts[0].strip(), "Neutral"
            if text:
                records.append({"text": text, "label": label})
    return records


def get_images_sorted(folder: Path):
    """Return sorted list of image files in a folder."""
    if not folder.exists():
        return []
    imgs = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in IMG_EXTS
    ])
    return imgs


def match_and_build(language: str, img_folder: Path, tsv_files: list):
    """
    Match TSV rows to images by position.
    TSV row 1 → first image alphabetically, row 2 → second image, etc.
    """
    # Load all TSV records
    all_records = []
    for tsv_path in tsv_files:
        recs = parse_tsv(Path(tsv_path))
        all_records.extend(recs)
        print(f"  ✓ Loaded {len(recs):>5} rows from {Path(tsv_path).name}")

    # Get sorted images
    images = get_images_sorted(img_folder)
    print(f"  ✓ Found  {len(images):>5} images  in {img_folder}")

    if not all_records:
        print(f"  ⚠  No TSV records for {language}. Check data/raw/ folder.")
        return []

    if not images:
        print(f"  ⚠  No images found in {img_folder}")
        return []

    # Match by position — zip stops at shorter list
    matched = []
    for i, (rec, img_file) in enumerate(zip(all_records, images)):
        # Copy image to central images folder
        dest = IMG_DIR / img_file.name
        if not dest.exists():
            import shutil
            shutil.copy2(img_file, dest)

        labels = LABEL_MAP.get(rec["label"], DEFAULT_LABELS).copy()
        matched.append({
            "id":         f"{language[:2]}_{i:05d}",
            "image_path": img_file.name,
            "text":       rec["text"],
            "language":   language,
            "labels":     labels,
        })

    # Warn if counts don't match
    if len(all_records) != len(images):
        diff = abs(len(all_records) - len(images))
        print(f"  ⚠  Count mismatch: {len(all_records)} text rows vs {len(images)} images")
        print(f"     Matched {len(matched)} pairs, {diff} unmatched entries ignored")
    else:
        print(f"  ✓ Perfectly matched {len(matched)} image+text pairs!")

    return matched


def split_and_save(records: list):
    """Split into 80/10/10 train/val/test and save JSON files."""
    random.seed(SEED)
    random.shuffle(records)

    n       = len(records)
    n_train = int(n * 0.80)
    n_val   = int(n * 0.10)

    splits = {
        "train": records[:n_train],
        "val":   records[n_train:n_train + n_val],
        "test":  records[n_train + n_val:],
    }

    ANN_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in splits.items():
        path = ANN_DIR / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  ✓ {name:6s}: {len(data):5d} samples → {path}")

    return splits


def print_stats(records: list):
    total = len(records)
    langs = {}
    for r in records:
        l = r["language"]
        langs[l] = langs.get(l, 0) + 1

    with_images = sum(1 for r in records if (IMG_DIR / r["image_path"]).exists())

    print(f"""
╔══════════════════════════════════════════════════════╗
║  DATASET READY                                      ║
╠══════════════════════════════════════════════════════╣
║  Total pairs            : {total:>5}                 ║
║  With real images       : {with_images:>5}                 ║""")
    for l, c in langs.items():
        print(f"║  {l:25s}: {c:>5}                 ║")
    print(f"""╠══════════════════════════════════════════════════════╣
║  NEXT STEP — Start training:                        ║
║    python train.py --mode train --batch 16          ║
║  (use --batch 8 if you get out-of-memory errors)    ║
╚══════════════════════════════════════════════════════╝""")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════╗
║  TSV → IMAGE MATCHER                                ║
║  Pairing text labels with your meme images          ║
╚══════════════════════════════════════════════════════╝
    """)

    # Create folders
    for d in [DATA_DIR, IMG_DIR, ANN_DIR, RAW_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    all_records = []

    # ── Tamil ──
    print("\n── Tamil ─────────────────────────────────────────")
    tamil_records = match_and_build(
        language   = "tamil",
        img_folder = TAMIL_IMG_DIR,
        tsv_files  = [
            RAW_DIR / "tamil_train.tsv",
            RAW_DIR / "tamil_test.tsv",
        ]
    )
    all_records.extend(tamil_records)

    # ── Malayalam ──
    print("\n── Malayalam ─────────────────────────────────────")
    mal_records = match_and_build(
        language   = "malayalam",
        img_folder = MALAYALAM_IMG_DIR,
        tsv_files  = [
            RAW_DIR / "malayalam_train.tsv",
            RAW_DIR / "malayalam_test.tsv",
        ]
    )
    all_records.extend(mal_records)

    if not all_records:
        print("""
  ✗  No records matched.

  Make sure you have TSV files in data/raw/:
    data/raw/tamil_train.tsv
    data/raw/tamil_test.tsv
    data/raw/malayalam_train.tsv
    data/raw/malayalam_test.tsv

  Download them from:
    https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
    Click Code → Download ZIP → extract Tamil/ and Malayalam/ folders
    Rename and copy .tsv files to data/raw/
        """)
    else:
        # Save merged
        merged_path = ANN_DIR / "all_data.json"
        with open(merged_path, "w", encoding="utf-8") as f:
            json.dump(all_records, f, ensure_ascii=False, indent=2)

        print(f"\n── Splitting ──────────────────────────────────────")
        split_and_save(all_records)
        print_stats(all_records)