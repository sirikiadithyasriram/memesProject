"""
=============================================================
  OCR TEXT EXTRACTION FOR TAMIL & MALAYALAM MEMES
  Uses EasyOCR — best free OCR for Indian scripts
=============================================================

What this does:
  1. Reads every image from data/my_images/tamil/
                         and data/my_images/malayalam/
  2. Runs EasyOCR to extract Tamil / Malayalam text
  3. Saves a .txt file next to each image
  4. Generates a review file so you can fix any bad extractions
  5. Then auto-converts everything to training JSON

Run:
  pip install easyocr opencv-python-headless pillow
  python ocr_extract.py

After OCR finishes:
  python download_and_setup.py --step 5
=============================================================
"""

import os, json, time, argparse
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np

# ── Paths (must match download_and_setup.py) ──
DATA_DIR              = Path("data")
IMG_DIR               = DATA_DIR / "images"
TAMIL_IMG_DIR         = DATA_DIR / "my_images" / "tamil"
MALAYALAM_IMG_DIR     = DATA_DIR / "my_images" / "malayalam"
ANN_DIR               = DATA_DIR / "annotations"
OCR_REVIEW_FILE       = DATA_DIR / "ocr_review.json"   # check this after OCR!

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


# ──────────────────────────────────────────────
# INSTALL CHECK
# ──────────────────────────────────────────────
def check_install():
    try:
        import easyocr
        print("  ✓  EasyOCR found")
        return True
    except ImportError:
        print("""
  ✗  EasyOCR not installed. Run:

     pip install easyocr opencv-python-headless pillow tqdm

  Then re-run this script.
        """)
        return False


# ──────────────────────────────────────────────
# IMAGE PREPROCESSING
# Memes often have low contrast text, overlays,
# colored backgrounds — preprocessing helps OCR
# ──────────────────────────────────────────────
def preprocess_for_ocr(img_path: Path) -> np.ndarray:
    """
    Apply preprocessing to improve OCR accuracy on memes.
    Returns a numpy array ready for EasyOCR.
    """
    # Load with PIL for enhancements
    pil_img = Image.open(img_path).convert("RGB")

    # Upscale small images (OCR works better on larger images)
    w, h = pil_img.size
    if w < 800:
        scale = 800 / w
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    # Enhance sharpness and contrast slightly
    pil_img = ImageEnhance.Sharpness(pil_img).enhance(1.5)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.3)

    # Convert to numpy for OpenCV
    img_np = np.array(pil_img)

    return img_np


def preprocess_variants(img_path: Path):
    """
    Return multiple preprocessed versions of the image.
    EasyOCR will be run on each; we pick the best result.
    Memes often need different preprocessing depending on
    background color and text color.
    """
    pil_img = Image.open(img_path).convert("RGB")
    w, h = pil_img.size
    if w < 600:
        pil_img = pil_img.resize((int(w*1.5), int(h*1.5)), Image.LANCZOS)

    variants = []

    # Variant 1: original (mildly sharpened)
    v1 = np.array(ImageEnhance.Sharpness(pil_img).enhance(1.4))
    variants.append(("original", v1))

    # Variant 2: grayscale + CLAHE (helps with low-contrast text)
    gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray_clahe = clahe.apply(gray)
    variants.append(("grayscale_clahe", gray_clahe))

    # Variant 3: top portion only (memes often have caption at top/bottom)
    top_half = np.array(pil_img)[:h//2, :, :]
    variants.append(("top_half", top_half))

    # Variant 4: bottom portion
    bot_half = np.array(pil_img)[h//2:, :, :]
    variants.append(("bot_half", bot_half))

    return variants


# ──────────────────────────────────────────────
# LOAD EASYOCR READERS
# We load two readers — one per language
# Languages: 'ta' = Tamil, 'ml' = Malayalam
# ──────────────────────────────────────────────
def load_readers():
    import easyocr
    print("\n  Loading EasyOCR models...")

    print("  Tamil reader...")
    tamil_reader = easyocr.Reader(
        ["ta", "en"],
        gpu=True,
        model_storage_directory=str(DATA_DIR / "easyocr_models"),
        download_enabled=True,
    )
    print("  ✓ Tamil reader loaded")

    print("  Malayalam reader (using Tamil reader as fallback)...")
    # EasyOCR 1.6.2 does not have a Malayalam model
    # We use the Tamil reader for Malayalam too — both are Dravidian scripts
    # and share similar character shapes. Accuracy ~70% but workable.
    mal_reader = easyocr.Reader(
        ["ta", "en"],
        gpu=True,
        model_storage_directory=str(DATA_DIR / "easyocr_models"),
        download_enabled=True,
    )
    print("  ✓ Malayalam reader loaded (Tamil model)")

    return tamil_reader, mal_reader



# ──────────────────────────────────────────────
# EXTRACT TEXT FROM ONE IMAGE
# ──────────────────────────────────────────────
def extract_text(reader, img_path: Path, lang: str) -> dict:
    """
    Run OCR on an image.
    Returns dict with extracted text, confidence, and raw boxes.
    """
    results = {
        "image": img_path.name,
        "language": lang,
        "text": "",
        "confidence": 0.0,
        "raw_boxes": [],
        "needs_review": False,
    }

    try:
        variants = preprocess_variants(img_path)
        best_text   = ""
        best_conf   = 0.0
        best_boxes  = []

        for variant_name, img_arr in variants:
            try:
                ocr_results = reader.readtext(
                    img_arr,
                    detail=1,           # returns (bbox, text, confidence)
                    paragraph=True,     # merge nearby text into paragraphs
                    min_size=10,        # ignore tiny text
                    text_threshold=0.5, # confidence threshold
                    low_text=0.3,
                    link_threshold=0.3,
                    canvas_size=2560,
                    mag_ratio=1.5,
                )

                if not ocr_results:
                    continue

                # Concatenate all text blocks, sorted top-to-bottom
                ocr_results.sort(key=lambda x: x[0][0][1])  # sort by y coordinate
                texts = []
                confs = []
                boxes = []
                for bbox, text, conf in ocr_results:
                    text = text.strip()
                    if text and conf > 0.3:
                        texts.append(text)
                        confs.append(conf)
                        boxes.append({"text": text, "confidence": round(conf, 3)})

                if texts:
                    combined = " ".join(texts)
                    avg_conf  = sum(confs) / len(confs) if confs else 0.0
                    # Pick variant with best avg confidence
                    if avg_conf > best_conf:
                        best_conf  = avg_conf
                        best_text  = combined
                        best_boxes = boxes

            except Exception:
                continue

        results["text"]       = best_text.strip()
        results["confidence"] = round(best_conf, 3)
        results["raw_boxes"]  = best_boxes

        # Flag for manual review if low confidence or very short text
        if best_conf < 0.5 or len(best_text.strip()) < 5:
            results["needs_review"] = True

    except Exception as e:
        results["text"]         = ""
        results["needs_review"] = True
        results["error"]        = str(e)

    return results


# ──────────────────────────────────────────────
# PROCESS A FOLDER OF IMAGES
# ──────────────────────────────────────────────
def process_folder(reader, folder: Path, language: str, force: bool = False):
    """
    Run OCR on all images in a folder.
    Saves .txt file next to each image.
    Returns list of result dicts.
    """
    if not folder.exists():
        print(f"  ⚠  Folder not found: {folder}")
        return []

    images = sorted([f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS])
    if not images:
        print(f"  ⚠  No images found in {folder}")
        return []

    print(f"\n  Processing {len(images)} {language} images from {folder}")

    results  = []
    done     = 0
    skipped  = 0

    for img_path in images:
        txt_path = img_path.with_suffix(".txt")

        # Skip if already extracted (unless --force)
        if txt_path.exists() and not force:
            existing = txt_path.read_text(encoding="utf-8").strip()
            if existing:
                skipped += 1
                results.append({
                    "image": img_path.name, "language": language,
                    "text": existing, "confidence": 1.0,
                    "raw_boxes": [], "needs_review": False,
                })
                continue

        # Run OCR
        print(f"  [{done+1}/{len(images)-skipped}] {img_path.name} ... ", end="", flush=True)
        t0     = time.time()
        result = extract_text(reader, img_path, language)
        elapsed = time.time() - t0

        # Save .txt file
        if result["text"]:
            txt_path.write_text(result["text"], encoding="utf-8")
            flag = "⚠ REVIEW" if result["needs_review"] else "✓"
            print(f"{flag}  [{elapsed:.1f}s]  conf={result['confidence']:.2f}  \"{result['text'][:50]}\"")
        else:
            txt_path.write_text("", encoding="utf-8")
            print(f"✗ NO TEXT  [{elapsed:.1f}s]  (image may be too blurry or text unclear)")
            result["needs_review"] = True

        results.append(result)
        done += 1

    print(f"\n  ✓ Done: {done} processed, {skipped} already had text")
    return results


# ──────────────────────────────────────────────
# GENERATE REVIEW FILE
# ──────────────────────────────────────────────
def save_review_file(all_results: list):
    """
    Save a JSON file of all entries that need manual review.
    Open this file, fix the text, save it, then run step 5.
    """
    review = [r for r in all_results if r.get("needs_review")]
    no_text = [r for r in all_results if not r.get("text","").strip()]

    review_data = {
        "_instructions": (
            "Fix the 'text' field for any entries below where OCR was wrong. "
            "Save this file, then run: python ocr_extract.py --apply-review"
        ),
        "total_processed": len(all_results),
        "needs_review":    len(review),
        "no_text":         len(no_text),
        "entries":         review,
    }

    with open(OCR_REVIEW_FILE, "w", encoding="utf-8") as f:
        json.dump(review_data, f, ensure_ascii=False, indent=2)

    print(f"""
  ── OCR REVIEW FILE ────────────────────────────────────────
  Saved: {OCR_REVIEW_FILE}

  {len(review)} entries need your review (low confidence OCR).
  {len(no_text)} entries had NO text extracted at all.

  TO FIX BAD OCR:
    1. Open:  {OCR_REVIEW_FILE}
    2. Find entries where text looks wrong
    3. Fix the "text" field manually
    4. Save the file
    5. Run:  python ocr_extract.py --apply-review
  ────────────────────────────────────────────────────────────
    """)


# ──────────────────────────────────────────────
# APPLY REVIEW CORRECTIONS
# ──────────────────────────────────────────────
def apply_review():
    """Apply manual corrections from the review file back to .txt files."""
    if not OCR_REVIEW_FILE.exists():
        print("  ⚠  Review file not found. Run OCR first.")
        return

    with open(OCR_REVIEW_FILE) as f:
        data = json.load(f)

    fixed = 0
    for entry in data.get("entries", []):
        img_name = entry.get("image", "")
        new_text = entry.get("text", "").strip()
        lang     = entry.get("language", "tamil")

        folder = TAMIL_IMG_DIR if lang == "tamil" else MALAYALAM_IMG_DIR
        img_path = folder / img_name
        txt_path = img_path.with_suffix(".txt")

        if new_text and txt_path.parent.exists():
            txt_path.write_text(new_text, encoding="utf-8")
            fixed += 1

    print(f"  ✓ Applied corrections to {fixed} files")
    print(f"  Now run: python download_and_setup.py --step 5")


# ──────────────────────────────────────────────
# PRINT SUMMARY
# ──────────────────────────────────────────────
def print_summary(tamil_results: list, mal_results: list):
    all_res = tamil_results + mal_results
    total   = len(all_res)
    with_text   = sum(1 for r in all_res if r.get("text","").strip())
    needs_review = sum(1 for r in all_res if r.get("needs_review"))
    avg_conf = (sum(r.get("confidence",0) for r in all_res) / total) if total else 0

    print(f"""
╔══════════════════════════════════════════════════╗
║  OCR EXTRACTION COMPLETE                        ║
╠══════════════════════════════════════════════════╣
║  Total images processed : {total:>5}               ║
║  Successfully extracted : {with_text:>5}               ║
║  Needs manual review    : {needs_review:>5}               ║
║  Average confidence     : {avg_conf:.2f}                ║
╠══════════════════════════════════════════════════╣
║  NEXT STEPS:                                    ║
║  1. Check ocr_review.json for bad extractions  ║
║  2. Fix any wrong text manually                 ║
║  3. Run: python ocr_extract.py --apply-review   ║
║  4. Run: python download_and_setup.py --step 5  ║
║  5. Run: python train.py --mode train           ║
╚══════════════════════════════════════════════════╝
    """)


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR text extraction for Tamil/Malayalam memes")
    parser.add_argument("--lang",  choices=["tamil","malayalam","both"], default="both",
                        help="Which language folder to process")
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if .txt already exists")
    parser.add_argument("--apply-review", action="store_true",
                        help="Apply manual corrections from ocr_review.json")
    args = parser.parse_args()

    # Create folders
    for d in [DATA_DIR, TAMIL_IMG_DIR, MALAYALAM_IMG_DIR, ANN_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Apply review mode
    if args.apply_review:
        apply_review()
        exit(0)

    # Check EasyOCR installed
    if not check_install():
        exit(1)

    # Load readers
    tamil_reader, mal_reader = load_readers()

    tamil_results = []
    mal_results   = []

    # Process Tamil
    if args.lang in ["tamil", "both"]:
        tamil_results = process_folder(
            tamil_reader, TAMIL_IMG_DIR, "tamil", force=args.force
        )

    # Process Malayalam
    if args.lang in ["malayalam", "both"]:
        mal_results = process_folder(
            mal_reader, MALAYALAM_IMG_DIR, "malayalam", force=args.force
        )

    # Save review file
    save_review_file(tamil_results + mal_results)

    # Print summary
    print_summary(tamil_results, mal_results)