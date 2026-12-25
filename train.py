"""
Multi-Level Political Meme Classification System
Tamil & Malayalam — Multimodal Training Pipeline
Amrita School of Computing | Batch ID 7

Architecture:
  Text  → MuRIL (multilingual BERT for Indian languages)
  Image → ViT-base (Vision Transformer)
  Fusion → Cross-modal attention → Multi-head classifier
"""

import os, json, logging, argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from PIL import Image
from sklearn.metrics import classification_report, f1_score
from transformers import (
    AutoTokenizer, AutoModel,
    AutoImageProcessor, ViTModel,
    get_linear_schedule_with_warmup,
)
ViTFeatureExtractor = AutoImageProcessor  # renamed in newer transformers


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
class Config:
    # Paths
    DATA_DIR        = Path("data")
    TRAIN_JSON      = DATA_DIR / "annotations" / "train.json"
    VAL_JSON        = DATA_DIR / "annotations" / "val.json"
    TEST_JSON       = DATA_DIR / "annotations" / "test.json"
    IMG_DIR         = DATA_DIR / "images"
    CKPT_DIR        = Path("checkpoints")

    # Models
    TEXT_MODEL      = "google/muril-base-cased"   # MuRIL — best for Tamil/Malayalam
    # Alternative: "ai4bharat/indic-bert"
    IMAGE_MODEL     = "google/vit-base-patch16-224"
    MAX_LEN         = 128
    IMG_SIZE        = 224

    # Training
    BATCH_SIZE      = 16
    EPOCHS          = 20
    LR              = 2e-5
    WEIGHT_DECAY    = 0.01
    WARMUP_RATIO    = 0.1
    GRAD_CLIP       = 1.0
    DROPOUT         = 0.3
    FUSION_DIM      = 512
    SEED            = 42

    # Label maps — 5 classification dimensions
    LABEL_MAPS = {
        "sentiment":    {"Positive": 0, "Negative": 1, "Neutral": 2},
        "stance":       {"Pro-Government": 0, "Opposition": 1, "Neutral": 2},
        "misinformation": {"Factual": 0, "Misleading": 1, "Fake News": 2},
        "demographic":  {"Youth": 0, "General Public": 1, "Rural": 2, "Urban": 3, "Elderly": 4},
        "topic":        {"Economy": 0, "Governance": 1, "Healthcare": 2,
                         "Infrastructure": 3, "Election": 4, "Social": 5},
    }

    # Class weights for imbalanced data (adjust based on your distribution)
    # Higher weight = model pays more attention to that class
    CLASS_WEIGHTS = {
        "sentiment":      [1.0, 1.2, 1.5],
        "stance":         [1.0, 1.1, 1.8],
        "misinformation": [1.0, 2.0, 3.0],   # Fake news is rare, upweight it
        "demographic":    [1.2, 1.0, 1.5, 1.3, 2.0],
        "topic":          [1.0, 1.0, 1.5, 1.5, 1.2, 1.0],
    }

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_WANDB = False  # set True if you have wandb account


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class MemeDataset(Dataset):
    """
    Expects JSON annotation files with entries like:
    {
        "id": "tm_001",
        "image_path": "tm_001.jpg",   <- relative to IMG_DIR
        "text": "இந்த அரசு...",
        "language": "tamil",
        "labels": {
            "sentiment": "Negative",
            "stance": "Opposition",
            "misinformation": "Misleading",
            "demographic": "General Public",
            "topic": "Governance"
        }
    }
    """
    def __init__(
        self,
        json_path: Path,
        img_dir: Path,
        tokenizer,
        feature_extractor,
        config: Config,
        augment: bool = False,
    ):
        self.config   = config
        self.img_dir  = img_dir
        self.tokenizer = tokenizer
        self.feat_ext  = feature_extractor
        self.augment   = augment

        with open(json_path, encoding="utf-8") as f:
            self.data = json.load(f)

        logger.info(f"Loaded {len(self.data)} samples from {json_path}")

    def __len__(self):
        return len(self.data)

    def _load_image(self, img_path: str) -> torch.Tensor:
        full_path = self.img_dir / img_path
        try:
            img = Image.open(full_path).convert("RGB")
        except Exception:
            logger.warning(f"Could not load {full_path}, using blank image")
            img = Image.new("RGB", (self.config.IMG_SIZE, self.config.IMG_SIZE), (128, 128, 128))

        # Data augmentation for training
        if self.augment:
            import torchvision.transforms as T
            aug = T.Compose([
                T.RandomHorizontalFlip(p=0.3),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                T.RandomRotation(degrees=5),
            ])
            img = aug(img)

        inputs = self.feat_ext(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)

    def _encode_text(self, text: str) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            text,
            max_length=self.config.MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def __getitem__(self, idx: int) -> Dict:
        item    = self.data[idx]
        text_enc = self._encode_text(item["text"])
        pixel_values = self._load_image(item["image_path"])

        labels = {}
        for dim, lmap in self.config.LABEL_MAPS.items():
            raw = item["labels"].get(dim, list(lmap.keys())[0])
            labels[dim] = torch.tensor(lmap.get(raw, 0), dtype=torch.long)

        return {
            "id": item["id"],
            "language": item.get("language", "unknown"),
            "pixel_values": pixel_values,
            **text_enc,
            "labels": labels,
        }


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class CrossModalAttention(nn.Module):
    """
    Lightweight cross-modal attention:
    Text features attend to image features and vice versa.
    """
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.attn_t2i = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn_i2t = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_t   = nn.LayerNorm(dim)
        self.norm_i   = nn.LayerNorm(dim)

    def forward(self, text_feat: torch.Tensor, img_feat: torch.Tensor):
        # text attends to image
        t_out, _ = self.attn_t2i(text_feat.unsqueeze(1), img_feat.unsqueeze(1), img_feat.unsqueeze(1))
        t_out = self.norm_t(t_out.squeeze(1) + text_feat)
        # image attends to text
        i_out, _ = self.attn_i2t(img_feat.unsqueeze(1), text_feat.unsqueeze(1), text_feat.unsqueeze(1))
        i_out = self.norm_i(i_out.squeeze(1) + img_feat)
        return t_out, i_out


class MemeClassifier(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # ── Text encoder (MuRIL) ──
        self.text_encoder = AutoModel.from_pretrained(config.TEXT_MODEL)
        text_dim = self.text_encoder.config.hidden_size  # 768

        # ── Image encoder (ViT) ──
        self.image_encoder = ViTModel.from_pretrained(config.IMAGE_MODEL)
        img_dim = self.image_encoder.config.hidden_size   # 768

        # ── Projection to common dim ──
        self.text_proj = nn.Linear(text_dim, config.FUSION_DIM)
        self.img_proj  = nn.Linear(img_dim,  config.FUSION_DIM)

        # ── Cross-modal attention ──
        self.cross_attn = CrossModalAttention(config.FUSION_DIM)

        # ── Fusion ──
        self.fusion = nn.Sequential(
            nn.Linear(config.FUSION_DIM * 2, config.FUSION_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(config.FUSION_DIM),
        )

        # ── Multi-head classification heads (one per dimension) ──
        self.heads = nn.ModuleDict({
            dim: nn.Sequential(
                nn.Linear(config.FUSION_DIM, 256),
                nn.GELU(),
                nn.Dropout(config.DROPOUT),
                nn.Linear(256, len(lmap)),
            )
            for dim, lmap in config.LABEL_MAPS.items()
        })

        # ── Language embedding (Tamil vs Malayalam) ──
        self.lang_embed = nn.Embedding(3, 64)  # 0=unknown,1=tamil,2=malayalam
        self.lang_proj  = nn.Linear(config.FUSION_DIM + 64, config.FUSION_DIM)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        language_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        # Text features — [CLS] token
        text_out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        text_feat = self.text_proj(text_out.last_hidden_state[:, 0, :])  # [B, FUSION_DIM]

        # Image features — [CLS] token
        img_out   = self.image_encoder(pixel_values=pixel_values)
        img_feat  = self.img_proj(img_out.last_hidden_state[:, 0, :])    # [B, FUSION_DIM]

        # Cross-modal attention
        text_feat, img_feat = self.cross_attn(text_feat, img_feat)

        # Fuse
        fused = self.fusion(torch.cat([text_feat, img_feat], dim=-1))   # [B, FUSION_DIM]

        # Optional language conditioning
        if language_ids is not None:
            lang_emb = self.lang_embed(language_ids)
            fused = self.lang_proj(torch.cat([fused, lang_emb], dim=-1))

        # Per-dimension logits
        logits = {dim: head(fused) for dim, head in self.heads.items()}
        return logits


# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────
def build_criterion(config: Config) -> Dict[str, nn.CrossEntropyLoss]:
    criteria = {}
    for dim, weights in config.CLASS_WEIGHTS.items():
        w = torch.tensor(weights, dtype=torch.float).to(config.DEVICE)
        criteria[dim] = nn.CrossEntropyLoss(weight=w)
    return criteria


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
def compute_metrics(
    all_preds: Dict[str, List[int]],
    all_labels: Dict[str, List[int]],
    config: Config,
) -> Dict[str, float]:
    metrics = {}
    for dim, lmap in config.LABEL_MAPS.items():
        inv_map = {v: k for k, v in lmap.items()}
        preds  = [inv_map[p] for p in all_preds[dim]]
        labels = [inv_map[l] for l in all_labels[dim]]
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        metrics[f"{dim}_f1"] = f1
        logger.info(f"\n── {dim.upper()} ──\n" +
                    classification_report(labels, preds, zero_division=0))
    metrics["mean_f1"] = np.mean(list(metrics.values()))
    return metrics


# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────
class Trainer:
    def __init__(self, config: Config):
        self.config = config
        config.CKPT_DIR.mkdir(exist_ok=True)
        torch.manual_seed(config.SEED)

        # ── Tokenizer & feature extractor ──
        logger.info("Loading tokenizer and feature extractor...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL)
        self.feat_ext  = ViTFeatureExtractor.from_pretrained(config.IMAGE_MODEL)

        # ── Datasets ──
        self.train_ds = MemeDataset(config.TRAIN_JSON, config.IMG_DIR,
                                     self.tokenizer, self.feat_ext, config, augment=True)
        self.val_ds   = MemeDataset(config.VAL_JSON,   config.IMG_DIR,
                                     self.tokenizer, self.feat_ext, config)

        self.train_loader = DataLoader(self.train_ds, batch_size=config.BATCH_SIZE,
                                        shuffle=True, num_workers=4, pin_memory=True)
        self.val_loader   = DataLoader(self.val_ds,   batch_size=config.BATCH_SIZE,
                                        shuffle=False, num_workers=4, pin_memory=True)

        # ── Model ──
        logger.info("Building model...")
        self.model = MemeClassifier(config).to(config.DEVICE)
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Trainable parameters: {total_params:,}")

        # ── Optimizer with layer-wise LR decay ──
        # Lower LR for pre-trained encoder layers, higher for new heads
        encoder_params = (
            list(self.model.text_encoder.parameters()) +
            list(self.model.image_encoder.parameters())
        )
        new_params = [
            p for n, p in self.model.named_parameters()
            if "text_encoder" not in n and "image_encoder" not in n
        ]
        self.optimizer = AdamW([
            {"params": encoder_params, "lr": config.LR * 0.1},
            {"params": new_params,     "lr": config.LR},
        ], weight_decay=config.WEIGHT_DECAY)

        total_steps = len(self.train_loader) * config.EPOCHS
        warmup_steps = int(total_steps * config.WARMUP_RATIO)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps
        )

        self.criteria = build_criterion(config)
        self.best_f1  = 0.0

        if config.USE_WANDB:
            wandb.init(project="meme-classifier", config=vars(config))

    def _lang_ids(self, batch) -> torch.Tensor:
        lang_map = {"tamil": 1, "malayalam": 2}
        ids = [lang_map.get(l, 0) for l in batch["language"]]
        return torch.tensor(ids, dtype=torch.long).to(self.config.DEVICE)

    def _step(self, batch) -> Tuple[torch.Tensor, Dict]:
        input_ids      = batch["input_ids"].to(self.config.DEVICE)
        attention_mask = batch["attention_mask"].to(self.config.DEVICE)
        pixel_values   = batch["pixel_values"].to(self.config.DEVICE)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.config.DEVICE)
        lang_ids = self._lang_ids(batch)

        logits = self.model(input_ids, attention_mask, pixel_values,
                            lang_ids, token_type_ids)

        total_loss = torch.tensor(0.0, device=self.config.DEVICE)
        dim_losses = {}
        for dim, criterion in self.criteria.items():
            lbl = batch["labels"][dim].to(self.config.DEVICE)
            loss = criterion(logits[dim], lbl)
            total_loss = total_loss + loss
            dim_losses[dim] = loss.item()

        return total_loss, logits, dim_losses

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        for step, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad()
            loss, _, _ = self._step(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRAD_CLIP)
            self.optimizer.step()
            self.scheduler.step()
            total_loss += loss.item()

            if step % 20 == 0:
                lr = self.optimizer.param_groups[1]["lr"]
                logger.info(f"Epoch {epoch} | Step {step}/{len(self.train_loader)} "
                            f"| Loss {loss.item():.4f} | LR {lr:.2e}")

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        all_preds  = {dim: [] for dim in self.config.LABEL_MAPS}
        all_labels = {dim: [] for dim in self.config.LABEL_MAPS}
        val_loss   = 0.0

        for batch in self.val_loader:
            loss, logits, _ = self._step(batch)
            val_loss += loss.item()
            for dim in self.config.LABEL_MAPS:
                preds = logits[dim].argmax(dim=-1).cpu().tolist()
                lbls  = batch["labels"][dim].tolist()
                all_preds[dim].extend(preds)
                all_labels[dim].extend(lbls)

        metrics = compute_metrics(all_preds, all_labels, self.config)
        metrics["val_loss"] = val_loss / len(self.val_loader)
        return metrics

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        state = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": vars(self.config),
        }
        ckpt_path = self.config.CKPT_DIR / f"epoch_{epoch:02d}_f1_{metrics['mean_f1']:.4f}.pt"
        torch.save(state, ckpt_path)
        if is_best:
            torch.save(state, self.config.CKPT_DIR / "best_model.pt")
            logger.info(f"✓ Saved best model (F1={metrics['mean_f1']:.4f})")

    def run(self):
        logger.info(f"Training on: {self.config.DEVICE}")
        logger.info(f"Train samples: {len(self.train_ds)} | Val samples: {len(self.val_ds)}")

        for epoch in range(1, self.config.EPOCHS + 1):
            logger.info(f"\n{'='*50}\nEpoch {epoch}/{self.config.EPOCHS}\n{'='*50}")

            train_loss = self.train_epoch(epoch)
            metrics    = self.evaluate()

            logger.info(f"Train Loss: {train_loss:.4f} | Val Loss: {metrics['val_loss']:.4f}")
            logger.info(f"Mean F1: {metrics['mean_f1']:.4f}")

            is_best = metrics["mean_f1"] > self.best_f1
            if is_best:
                self.best_f1 = metrics["mean_f1"]

            self.save_checkpoint(epoch, metrics, is_best)

            if self.config.USE_WANDB:
                wandb.log({"epoch": epoch, "train_loss": train_loss, **metrics})

        logger.info(f"\n✓ Training complete. Best Mean F1: {self.best_f1:.4f}")


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
class MemePredictor:
    """Use this for inference / serving"""
    def __init__(self, ckpt_path: str, config: Config):
        self.config    = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL)
        self.feat_ext  = ViTFeatureExtractor.from_pretrained(config.IMAGE_MODEL)
        self.model     = MemeClassifier(config).to(config.DEVICE)

        state = torch.load(ckpt_path, map_location=config.DEVICE)
        self.model.load_state_dict(state["model_state"])
        self.model.eval()
        logger.info(f"Loaded checkpoint from {ckpt_path}")

    @torch.no_grad()
    def predict(self, text: str, image_path: Optional[str] = None, language: str = "tamil") -> Dict:
        # Tokenize text
        enc = self.tokenizer(text, max_length=self.config.MAX_LEN,
                              padding="max_length", truncation=True, return_tensors="pt")

        # Load image (or blank if no image)
        if image_path and os.path.exists(image_path):
            img = Image.open(image_path).convert("RGB")
        else:
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        pixel_values = self.feat_ext(images=img, return_tensors="pt")["pixel_values"]

        lang_map = {"tamil": 1, "malayalam": 2}
        lang_ids = torch.tensor([lang_map.get(language, 0)], dtype=torch.long)

        # Move to device
        inputs = {k: v.to(self.config.DEVICE) for k, v in enc.items()}
        pixel_values = pixel_values.to(self.config.DEVICE)
        lang_ids = lang_ids.to(self.config.DEVICE)

        logits = self.model(**inputs, pixel_values=pixel_values, language_ids=lang_ids)

        results = {}
        for dim, lmap in self.config.LABEL_MAPS.items():
            inv_map = {v: k for k, v in lmap.items()}
            probs   = F.softmax(logits[dim], dim=-1)[0]
            pred_id = probs.argmax().item()
            results[dim] = {
                "label":      inv_map[pred_id],
                "confidence": round(probs[pred_id].item(), 4),
                "all_probs":  {inv_map[i]: round(p.item(), 4) for i, p in enumerate(probs)},
            }
        return results


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",    choices=["train", "eval", "predict"], default="train")
    parser.add_argument("--ckpt",    type=str, default=None)
    parser.add_argument("--text",    type=str, default=None)
    parser.add_argument("--image",   type=str, default=None)
    parser.add_argument("--lang",    type=str, default="tamil")
    parser.add_argument("--epochs",  type=int, default=None)
    parser.add_argument("--batch",   type=int, default=None)
    args = parser.parse_args()

    config = Config()
    if args.epochs: config.EPOCHS = args.epochs
    if args.batch:  config.BATCH_SIZE = args.batch

    if args.mode == "train":
        trainer = Trainer(config)
        trainer.run()

    elif args.mode == "eval":
        trainer = Trainer(config)
        if args.ckpt:
            state = torch.load(args.ckpt, map_location=config.DEVICE)
            trainer.model.load_state_dict(state["model_state"])
        metrics = trainer.evaluate()
        print(json.dumps(metrics, indent=2))

    elif args.mode == "predict":
        if not args.ckpt or not args.text:
            print("Usage: --mode predict --ckpt checkpoints/best_model.pt --text 'மெம் உரை' --lang tamil")
        else:
            predictor = MemePredictor(args.ckpt, config)
            result = predictor.predict(args.text, args.image, args.lang)
            print(json.dumps(result, indent=2, ensure_ascii=False))
