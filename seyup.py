"""
=============================================================
  FULL DATASET DOWNLOAD + SETUP SCRIPT
  Multi-Level Political Meme Classifier
  Tamil & Malayalam — Amrita School of Computing
=============================================================

This script does EVERYTHING in order:
  Step 1 → Download Tamil text data from GitHub (DravidianCodeMix)
  Step 2 → Download Malayalam text data from GitHub
  Step 3 → Download DravidianMultiModality dataset (has IMAGES!)
  Step 4 → Match your local meme images to the text entries
  Step 5 → Convert everything to training JSON format
  Step 6 → Split into train / val / test sets
  Step 7 → Print final statistics

Run:
  python download_and_setup.py

Or step by step:
  python download_and_setup.py --step 1   # only download Tamil
  python download_and_setup.py --step 3   # only download multimodal
  python download_and_setup.py --step 6   # only split existing data
=============================================================
"""

import os, sys, json, csv, shutil, random, argparse, zipfile
from pathlib import Path
import urllib.request
import urllib.error

# ──────────────────────────────────────────────
# CONFIGURATION — change paths here if needed
# ──────────────────────────────────────────────
BASE_DIR   = Path(".")
DATA_DIR   = BASE_DIR / "data"
IMG_DIR    = DATA_DIR / "images"
ANN_DIR    = DATA_DIR / "annotations"
RAW_DIR    = DATA_DIR / "raw"

# ▶ PUT YOUR OWN MEME IMAGES IN THIS FOLDER
# (the script will auto-match them to text entries)
YOUR_IMAGES_TAMIL     = DATA_DIR / "my_images" / "tamil"
YOUR_IMAGES_MALAYALAM = DATA_DIR / "my_images" / "malayalam"

SEED = 42

# ──────────────────────────────────────────────
# DATASET DOWNLOAD URLS
# These are the EXACT raw file URLs from GitHub
# ──────────────────────────────────────────────
TAMIL_URLS = {
    "train": "https://raw.githubusercontent.com/bharathichezhiyan/DravidianCodeMix-Dataset/master/Tamil/Tamil-Sentiment-Full-Train.tsv",
    "test":  "https://raw.githubusercontent.com/bharathichezhiyan/DravidianCodeMix-Dataset/master/Tamil/Tamil-Sentiment-Full-Test.tsv",
    # Fallback URL if above doesn't work:
    "train_alt": "https://raw.githubusercontent.com/bharathichezhiyan/DravidianCodeMix-Dataset/master/Tamil/train_Tamil_offenEval.tsv",
}

MALAYALAM_URLS = {
    "train": "https://raw.githubusercontent.com/bharathichezhiyan/DravidianCodeMix-Dataset/master/Malayalam/Malayalam-Sentiment-Full-Train.tsv",
    "test":  "https://raw.githubusercontent.com/bharathichezhiyan/DravidianCodeMix-Dataset/master/Malayalam/Malayalam-Sentiment-Full-Test.tsv",
}

# DravidianMultiModality — has actual image+text pairs for Tamil & Malayalam
MULTIMODAL_URLS = {
    # Zenodo direct download (no login needed)
    "zenodo_zip": "https://zenodo.org/record/4750858/files/DravidianMultiModality.zip",
    # GitHub README with instructions
    "github":     "https://github.com/bharathichezhiyan/DravidianMultiModality",
    # ArXiv paper
    "paper":      "https://arxiv.org/abs/2106.04853",
}

# Label mapping: DravidianLangTech labels → our 5-dimension schema
SENTIMENT_MAP = {
    "Positive":          {"sentiment": "Positive", "stance": "Pro-Government",
                          "misinformation": "Factual",    "demographic": "General Public", "topic": "Governance"},
    "Negative":          {"sentiment": "Negative", "stance": "Opposition",
                          "misinformation": "Misleading", "demographic": "General Public", "topic": "Governance"},
    "Neutral":           {"sentiment": "Neutral",  "stance": "Neutral",
                          "misinformation": "Factual",    "demographic": "General Public", "topic": "Social"},
    "Mixed_feelings":    {"sentiment": "Neutral",  "stance": "Neutral",
                          "misinformation": "Misleading", "demographic": "General Public", "topic": "Social"},
    "not-Tamil":         {"sentiment": "Neutral",  "stance": "Neutral",
                          "misinformation": "Factual",    "demographic": "General Public", "topic": "Social"},
    "not-malayalam":     {"sentiment": "Neutral",  "stance": "Neutral",
                          "misinformation": "Factual",    "demographic": "General Public", "topic": "Social"},
    # Offensive language labels (if present)
    "Offensive":         {"sentiment": "Negative", "stance": "Opposition",
                          "misinformation": "Misleading", "demographic": "General Public", "topic": "Social"},
    "Not_offensive":     {"sentiment": "Neutral",  "stance": "Neutral",
                          "misinformation": "Factual",    "demographic": "General Public", "topic": "Social"},
}
DEFAULT_LABELS = SENTIMENT_MAP["Neutral"]


# ──────────────────────────────────────────────
# UTILITIES
# ──────────────────────────────────────────────
def make_dirs():
    for d in [DATA_DIR, IMG_DIR, ANN_DIR, RAW_DIR,
              YOUR_IMAGES_TAMIL, YOUR_IMAGES_MALAYALAM]:
        d.mkdir(parents=True, exist_ok=True)

def log(msg, symbol="●"):
    print(f"\n  {symbol}  {msg}")

def ok(msg):
    print(f"  ✓  {msg}")

def warn(msg):
    print(f"  ⚠  {msg}")

def download_file(url: str, dest: Path, label: str = "") -> bool:
    """Download a file with progress display. Returns True on success."""
    try:
        print(f"  ↓  Downloading {label or url[:60]}...")
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (research dataset download)"
        })
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk = 65536
            with open(dest, "wb") as f:
                while True:
                    data = resp.read(chunk)
                    if not data:
                        break
                    f.write(data)
                    downloaded += len(data)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r      {pct:.1f}% ({downloaded//1024} KB)", end="", flush=True)
        print()
        ok(f"Saved → {dest}  ({dest.stat().st_size // 1024} KB)")
        return True
    except Exception as e:
        warn(f"Download failed: {e}")
        return False


def parse_tsv(filepath: Path) -> list:
    """
    Parse a TSV file. Handles multiple column formats:
      Format A: text \t label
      Format B: id \t text \t label
      Format C: text (no label, test set)
    Returns list of dicts with 'text' and 'label' keys.
    """
    records = []
    if not filepath.exists():
        warn(f"File not found: {filepath}")
        return records

    with open(filepath, encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                # Format B: id, text, label
                text, label = parts[1].strip(), parts[2].strip()
            elif len(parts) == 2:
                # Format A: text, label
                text, label = parts[0].strip(), parts[1].strip()
            elif len(parts) == 1:
                # Format C: text only (test set)
                text, label = parts[0].strip(), "Neutral"
            else:
                continue

            if text:
                records.append({"text": text, "label": label})

    return records


def find_image_for_entry(entry_id: str, img_folder: Path) -> str | None:
    """Try to find a matching image file for a text entry."""
    for ext in [".jpg", ".jpeg", ".png", ".webp", ".gif"]:
        for candidate in [
            img_folder / f"{entry_id}{ext}",
            img_folder / f"{entry_id.replace('_', '-')}{ext}",
        ]:
            if candidate.exists():
                # Copy to central images folder
                dest = IMG_DIR / candidate.name
                if not dest.exists():
                    shutil.copy2(candidate, dest)
                return candidate.name
    return None


def records_to_json(records: list, language: str, img_folder: Path = None) -> list:
    """Convert parsed TSV records to our JSON annotation format."""
    out = []
    for i, rec in enumerate(records):
        text  = rec.get("text", "").strip()
        label = rec.get("label", "Neutral").strip()
        if not text:
            continue

        entry_id = f"{language[:2]}_{i:05d}"
        labels   = SENTIMENT_MAP.get(label, DEFAULT_LABELS).copy()

        # Try to find a real image
        img_file = None
        if img_folder:
            img_file = find_image_for_entry(entry_id, img_folder)

        # Fallback: use a placeholder name (train.py handles missing images gracefully)
        if not img_file:
            img_file = f"{entry_id}.jpg"

        out.append({
            "id":         entry_id,
            "image_path": img_file,
            "text":       text,
            "language":   language,
            "labels":     labels,
        })
    return out


# ──────────────────────────────────────────────
# STEP 1 — DOWNLOAD TAMIL TEXT DATA
# ──────────────────────────────────────────────
def step1_download_tamil():
    log("STEP 1 — Downloading Tamil dataset from DravidianCodeMix GitHub", "1️⃣")
    raw_train = RAW_DIR / "tamil_train.tsv"
    raw_test  = RAW_DIR / "tamil_test.tsv"

    success_train = download_file(TAMIL_URLS["train"], raw_train, "Tamil Train TSV")
    if not success_train:
        log("Trying alternate Tamil URL...")
        success_train = download_file(TAMIL_URLS["train_alt"], raw_train, "Tamil Train TSV (alt)")

    download_file(TAMIL_URLS["test"], raw_test, "Tamil Test TSV")

    # Verify
    if raw_train.exists():
        records = parse_tsv(raw_train)
        ok(f"Tamil train: {len(records)} text records parsed")
    else:
        warn("Tamil train file not downloaded. Manual download instructions below.")
        print_manual_instructions("tamil")


# ──────────────────────────────────────────────
# STEP 2 — DOWNLOAD MALAYALAM TEXT DATA
# ──────────────────────────────────────────────
def step2_download_malayalam():
    log("STEP 2 — Downloading Malayalam dataset from DravidianCodeMix GitHub", "2️⃣")
    raw_train = RAW_DIR / "malayalam_train.tsv"
    raw_test  = RAW_DIR / "malayalam_test.tsv"

    download_file(MALAYALAM_URLS["train"], raw_train, "Malayalam Train TSV")
    download_file(MALAYALAM_URLS["test"],  raw_test,  "Malayalam Test TSV")

    if raw_train.exists():
        records = parse_tsv(raw_train)
        ok(f"Malayalam train: {len(records)} text records parsed")
    else:
        warn("Malayalam train file not downloaded. Manual download instructions below.")
        print_manual_instructions("malayalam")


# ──────────────────────────────────────────────
# STEP 3 — DOWNLOAD MULTIMODAL DATA (IMAGE+TEXT)
# ──────────────────────────────────────────────
def step3_download_multimodal():
    log("STEP 3 — Downloading DravidianMultiModality (image+text) from Zenodo", "3️⃣")

    zip_dest = RAW_DIR / "DravidianMultiModality.zip"
    success  = download_file(MULTIMODAL_URLS["zenodo_zip"], zip_dest, "DravidianMultiModality ZIP")

    if success and zip_dest.exists():
        log("Extracting ZIP...")
        extract_dir = RAW_DIR / "DravidianMultiModality"
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_dest, "r") as z:
            z.extractall(extract_dir)
        ok(f"Extracted to {extract_dir}")

        # Copy images to central images folder
        img_count = 0
        for img_file in extract_dir.rglob("*.jpg"):
            dest = IMG_DIR / img_file.name
            if not dest.exists():
                shutil.copy2(img_file, dest)
                img_count += 1
        for img_file in extract_dir.rglob("*.png"):
            dest = IMG_DIR / img_file.name
            if not dest.exists():
                shutil.copy2(img_file, dest)
                img_count += 1
        ok(f"Copied {img_count} images to {IMG_DIR}")
    else:
        warn("Zenodo download failed (may require browser/VPN).")
        print("""
  ── MANUAL DOWNLOAD FOR IMAGES ──────────────────────────────────────────
  
  Option A — DravidianMultiModality (video/image dataset):
    1. Open: https://zenodo.org/record/4750858
    2. Download: DravidianMultiModality.zip
    3. Extract and place image files in:  data/images/
  
  Option B — Use YOUR OWN meme images (RECOMMENDED for your project):
    1. Place Tamil meme images  → data/my_images/tamil/
    2. Place Malayalam meme images → data/my_images/malayalam/
    3. Name them:  tm_00001.jpg, tm_00002.jpg ... (Tamil)
                   ml_00001.jpg, ml_00002.jpg ... (Malayalam)
    4. Re-run:  python download_and_setup.py --step 5
  
  ─────────────────────────────────────────────────────────────────────────
        """)


# ──────────────────────────────────────────────
# STEP 4 — SCAN YOUR LOCAL IMAGES
# ──────────────────────────────────────────────
def step4_scan_local_images():
    log("STEP 4 — Scanning your local meme image folders", "4️⃣")

    img_exts  = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
    ta_images = list(YOUR_IMAGES_TAMIL.glob("*")) if YOUR_IMAGES_TAMIL.exists() else []
    ml_images = list(YOUR_IMAGES_MALAYALAM.glob("*")) if YOUR_IMAGES_MALAYALAM.exists() else []

    ta_images = [f for f in ta_images if f.suffix.lower() in img_exts]
    ml_images = [f for f in ml_images if f.suffix.lower() in img_exts]

    # Copy to central images folder
    for img in ta_images + ml_images:
        dest = IMG_DIR / img.name
        if not dest.exists():
            shutil.copy2(img, dest)

    ok(f"Found {len(ta_images)} Tamil images + {len(ml_images)} Malayalam images in your folders")

    if not ta_images and not ml_images:
        warn(f"No images found yet.")
        print(f"""
  Place YOUR meme images here:
    Tamil    → {YOUR_IMAGES_TAMIL}/
    Malayalam → {YOUR_IMAGES_MALAYALAM}/
  
  Then re-run this script.
  NOTE: The model works WITHOUT images too (uses a blank placeholder).
        """)

    return len(ta_images), len(ml_images)


# ──────────────────────────────────────────────
# STEP 5 — CONVERT TO TRAINING JSON
# ──────────────────────────────────────────────
def step5_convert_to_json():
    log("STEP 5 — Converting TSV files to training JSON format", "5️⃣")

    all_records = []

    # Tamil
    for fname in ["tamil_train.tsv", "tamil_test.tsv"]:
        fpath = RAW_DIR / fname
        if fpath.exists():
            records = parse_tsv(fpath)
            json_records = records_to_json(records, "tamil", YOUR_IMAGES_TAMIL)
            all_records.extend(json_records)
            ok(f"Tamil ({fname}): {len(json_records)} records")
        else:
            warn(f"Not found: {fpath} — skipping")

    # Malayalam
    for fname in ["malayalam_train.tsv", "malayalam_test.tsv"]:
        fpath = RAW_DIR / fname
        if fpath.exists():
            records = parse_tsv(fpath)
            json_records = records_to_json(records, "malayalam", YOUR_IMAGES_MALAYALAM)
            all_records.extend(json_records)
            ok(f"Malayalam ({fname}): {len(json_records)} records")
        else:
            warn(f"Not found: {fpath} — skipping")

    # Check if we also have images with text files alongside them
    # (your own meme collection — image + .txt pairs)
    for lang, img_dir in [("tamil", YOUR_IMAGES_TAMIL), ("malayalam", YOUR_IMAGES_MALAYALAM)]:
        if not img_dir.exists():
            continue
        img_exts = {".jpg", ".jpeg", ".png", ".webp"}
        for img_file in sorted(img_dir.iterdir()):
            if img_file.suffix.lower() not in img_exts:
                continue
            txt_file = img_file.with_suffix(".txt")
            if txt_file.exists():
                text = txt_file.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    entry_id = f"{lang[:2]}_own_{img_file.stem}"
                    dest_img  = IMG_DIR / img_file.name
                    if not dest_img.exists():
                        shutil.copy2(img_file, dest_img)
                    all_records.append({
                        "id":         entry_id,
                        "image_path": img_file.name,
                        "text":       text,
                        "language":   lang,
                        "labels":     DEFAULT_LABELS.copy(),  # Label these manually!
                    })

    if not all_records:
        warn("No records converted. Make sure TSV files are in data/raw/")
        warn("Run steps 1 and 2 first, then re-run step 5.")
        return []

    # Remove duplicates (same text)
    seen = set()
    unique = []
    for r in all_records:
        key = r["text"][:80]
        if key not in seen:
            seen.add(key)
            unique.append(r)

    ok(f"Total unique records: {len(unique)} (removed {len(all_records)-len(unique)} duplicates)")

    # Save merged file
    merged_path = ANN_DIR / "all_data.json"
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(unique, f, ensure_ascii=False, indent=2)
    ok(f"Saved → {merged_path}")

    return unique


# ──────────────────────────────────────────────
# STEP 6 — TRAIN / VAL / TEST SPLIT
# ──────────────────────────────────────────────
def step6_split(records: list = None):
    log("STEP 6 — Splitting into train / val / test sets (80 / 10 / 10)", "6️⃣")

    if records is None:
        merged_path = ANN_DIR / "all_data.json"
        if not merged_path.exists():
            warn("all_data.json not found. Run step 5 first.")
            return
        with open(merged_path) as f:
            records = json.load(f)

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

    for name, data in splits.items():
        path = ANN_DIR / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        ok(f"{name:6s}: {len(data):5d} samples → {path}")

    return splits


# ──────────────────────────────────────────────
# STEP 7 — STATISTICS
# ──────────────────────────────────────────────
def step7_statistics():
    log("STEP 7 — Dataset Statistics", "7️⃣")

    train_path = ANN_DIR / "train.json"
    if not train_path.exists():
        warn("train.json not found.")
        return

    with open(train_path) as f:
        data = json.load(f)

    total_w_images = sum(1 for r in data if (IMG_DIR / r["image_path"]).exists())

    print(f"""
  ┌─────────────────────────────────────────────┐
  │  DATASET SUMMARY                            │
  ├─────────────────────────────────────────────┤
  │  Train samples      : {len(data):>6}               │
  │  Samples with images: {total_w_images:>6} ({total_w_images/len(data)*100:.0f}%)          │
  ├─────────────────────────────────────────────┤""")

    langs = {}
    for r in data:
        l = r.get("language","?")
        langs[l] = langs.get(l,0)+1
    for l,c in langs.items():
        print(f"  │  {l:20s}: {c:>6} ({c/len(data)*100:.0f}%)          │")

    print("  ├─────────────────────────────────────────────┤")
    for dim in ["sentiment", "stance", "misinformation", "topic"]:
        counts = {}
        for r in data:
            lbl = r["labels"].get(dim,"?")
            counts[lbl] = counts.get(lbl,0)+1
        top = sorted(counts.items(), key=lambda x:-x[1])[0]
        print(f"  │  {dim:20s}: {top[0][:12]:12s} ({top[1]:4d} most) │")

    print("  └─────────────────────────────────────────────┘")
    print(f"""
  ── NEXT STEPS ───────────────────────────────
  1. Install dependencies:
       pip install -r requirements.txt
  
  2. Start training:
       python train.py --mode train
  
  3. For 8GB VRAM GPUs use:
       python train.py --mode train --batch 8
  
  4. Monitor with TensorBoard:
       tensorboard --logdir runs/
  ─────────────────────────────────────────────
    """)


# ──────────────────────────────────────────────
# MANUAL DOWNLOAD INSTRUCTIONS (fallback)
# ──────────────────────────────────────────────
def print_manual_instructions(lang: str):
    print(f"""
  ── MANUAL DOWNLOAD — {lang.upper()} ────────────────────────────
  
  Option A — Direct GitHub download (open in browser):
    https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
    
    Click: Code → Download ZIP
    Extract and find:  {lang.capitalize()}/  folder
    Copy the .tsv files to:  data/raw/
  
  Option B — git clone (if you have git):
    git clone https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
    cp DravidianCodeMix-Dataset/{lang.capitalize()}/*.tsv data/raw/
    Rename: *Train* → {lang}_train.tsv
            *Test*  → {lang}_test.tsv
  
  After copying TSV files, re-run:
    python download_and_setup.py --step 5
  ─────────────────────────────────────────────────────────────────
    """)


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def run_all():
    print("""
╔══════════════════════════════════════════════════════════════╗
║   MEME CLASSIFIER — Dataset Download & Setup                ║
║   Tamil & Malayalam · Amrita School of Computing            ║
╚══════════════════════════════════════════════════════════════╝
    """)

    make_dirs()
    step1_download_tamil()
    step2_download_malayalam()
    step3_download_multimodal()
    step4_scan_local_images()
    records = step5_convert_to_json()
    if records:
        step6_split(records)
        step7_statistics()
    else:
        print("""
  ── WHAT TO DO IF DOWNLOAD FAILED ────────────────────────────

  The GitHub URLs may have changed. Here's the manual process:

  1. Open this URL in your browser:
     https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
     

  2. Click the green "Code" button → "Download ZIP"

  3. Extract the ZIP. You'll see folders: Tamil/ and Malayalam/

  4. Copy the .tsv files:
       Tamil/Tamil-Sentiment-Full-Train.tsv  → data/raw/tamil_train.tsv
       Tamil/Tamil-Sentiment-Full-Test.tsv   → data/raw/tamil_test.tsv
       Malayalam/Malayalam-Sentiment-Full-Train.tsv → data/raw/malayalam_train.tsv
       Malayalam/Malayalam-Sentiment-Full-Test.tsv  → data/raw/malayalam_test.tsv

  5. Put your meme IMAGES in:
       data/my_images/tamil/       (Tamil meme images)
       data/my_images/malayalam/   (Malayalam meme images)

  6. Re-run:
       python download_and_setup.py --step 5

  ─────────────────────────────────────────────────────────────
        """)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset download and setup tool")
    parser.add_argument("--step", type=int, choices=[1,2,3,4,5,6,7],
                        help="Run only a specific step (1-7). Default: run all.")
    args = parser.parse_args()

    make_dirs()

    if args.step is None:
        run_all()
    elif args.step == 1:
        step1_download_tamil()
    elif args.step == 2:
        step2_download_malayalam()
    elif args.step == 3:
        step3_download_multimodal()
    elif args.step == 4:
        step4_scan_local_images()
    elif args.step == 5:
        records = step5_convert_to_json()
        if not records:
            print("  No records found. Check data/raw/ for .tsv files.")
    elif args.step == 6:
        step6_split()
    elif args.step == 7:
        step7_statistics()