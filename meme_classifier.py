"""
Political Meme Classifier for Tamil & Malayalam
Loads trained multimodal model and provides real-time classification
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check if torch is available
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - using lightweight classifier")


class Config:
    """Model configuration"""
    DATA_DIR = Path("data")
    IMG_DIR = DATA_DIR / "images"
    CKPT_DIR = Path("checkpoints")
    
    TEXT_MODEL = "google/muril-base-cased"
    IMAGE_MODEL = "google/vit-base-patch16-224"
    MAX_LEN = 128
    IMG_SIZE = 224
    FUSION_DIM = 512
    DROPOUT = 0.3
    
    # Set device safely
    @property
    def DEVICE(self):
        if TORCH_AVAILABLE:
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cpu"
    
    # Label maps — 5 classification dimensions
    LABEL_MAPS = {
        "sentiment": {"Positive": 0, "Negative": 1, "Neutral": 2},
        "stance": {"Pro-Government": 0, "Opposition": 1, "Neutral": 2},
        "misinformation": {"Factual": 0, "Misleading": 1, "Fake News": 2},
        "demographic": {"Youth": 0, "General Public": 1, "Rural": 2, "Urban": 3, "Elderly": 4},
        "topic": {"Economy": 0, "Governance": 1, "Healthcare": 2,
                  "Infrastructure": 3, "Election": 4, "Social": 5},
    }
    
    # Reverse label maps
    REVERSE_LABEL_MAPS = {
        key: {v: k for k, v in label_map.items()}
        for key, label_map in LABEL_MAPS.items()
    }


class MemeClassifier:
    """Lightweight political meme classifier"""
    
    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.config = Config()
        self.device = device or self.config.DEVICE
        self.checkpoint_path = checkpoint_path
        
        logger.info("Initializing Meme Classifier (Lightweight Mode)")
        
        # Try to load torch models if available
        self.torch_available = TORCH_AVAILABLE
        self.model = None
        
        if TORCH_AVAILABLE:
            try:
                self._initialize_torch_models()
            except Exception as e:
                logger.warning(f"Failed to initialize torch models: {e}. Using fallback mode.")
                self.torch_available = False
    
    def _initialize_torch_models(self):
        """Initialize transformer models for deep learning classification"""
        try:
            from transformers import AutoTokenizer, AutoModel, AutoImageProcessor, ViTModel
            from PIL import Image
            
            logger.info("Loading transformer models...")
            
            # Initialize tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.TEXT_MODEL)
            self.text_model = AutoModel.from_pretrained(self.config.TEXT_MODEL).to(self.device)
            
            # Initialize image processor
            self.image_processor = AutoImageProcessor.from_pretrained(self.config.IMAGE_MODEL)
            self.image_model = ViTModel.from_pretrained(self.config.IMAGE_MODEL).to(self.device)
            
            # Initialize classifiers
            text_dim = self.text_model.config.hidden_size
            image_dim = self.image_model.config.hidden_size
            
            self.classifiers = nn.ModuleDict({
                "sentiment": nn.Linear(text_dim + image_dim, 3),
                "stance": nn.Linear(text_dim + image_dim, 3),
                "misinformation": nn.Linear(text_dim + image_dim, 3),
                "demographic": nn.Linear(text_dim + image_dim, 5),
                "topic": nn.Linear(text_dim + image_dim, 6),
            }).to(self.device)
            
            # Load checkpoint if available
            if self.checkpoint_path and Path(self.checkpoint_path).exists():
                logger.info(f"Loading checkpoint: {self.checkpoint_path}")
                checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
                self.classifiers.load_state_dict(checkpoint.get("classifiers_state", {}))
            
            logger.info("✅ Transformer models loaded successfully")
            self.torch_available = True
            
        except Exception as e:
            logger.warning(f"Could not load transformer models: {e}")
            self.torch_available = False
    
    def classify_meme(self, text: str, image_path: Optional[str] = None) -> Dict:
        """
        Classify a political meme
        
        Args:
            text: Meme text in Tamil or Malayalam
            image_path: Path to meme image (optional)
        
        Returns:
            Classification results with confidence scores
        """
        lang = self.detect_language(text)
        
        if self.torch_available and TORCH_AVAILABLE:
            return self._classify_with_transformers(text, image_path, lang)
        else:
            return self._classify_lightweight(text, lang)
    
    def _classify_with_transformers(self, text: str, image_path: Optional[str], lang: str) -> Dict:
        """Deep learning classification using transformers"""
        try:
            from PIL import Image
            
            with torch.no_grad():
                # Tokenize text
                inputs = self.tokenizer(
                    text,
                    max_length=self.config.MAX_LEN,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)
                
                # Load image if provided
                if image_path and Path(image_path).exists():
                    image = Image.open(image_path).convert("RGB")
                else:
                    image = Image.new("RGB", (self.config.IMG_SIZE, self.config.IMG_SIZE), (128, 128, 128))
                
                image_inputs = self.image_processor(image, return_tensors="pt")
                pixel_values = image_inputs["pixel_values"].to(self.device)
                
                # Get text features
                text_output = self.text_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )
                text_features = text_output.pooler_output
                
                # Get image features
                image_output = self.image_model(
                    pixel_values=pixel_values,
                    return_dict=True
                )
                image_features = image_output.pooler_output
                
                # Fuse features
                fused = torch.cat([text_features, image_features], dim=1)
                
                # Classify
                results = {
                    "text": text,
                    "detected_language": lang,
                    "labels": {},
                    "confidence_scores": {},
                    "raw_logits": {}
                }
                
                for task_name, classifier in self.classifiers.items():
                    logits = classifier(fused)
                    probs = F.softmax(logits, dim=1)
                    pred_idx = torch.argmax(probs, dim=1).item()
                    confidence = probs[0, pred_idx].item()
                    
                    pred_label = self.config.REVERSE_LABEL_MAPS[task_name].get(pred_idx, "Unknown")
                    results["labels"][task_name] = pred_label
                    results["confidence_scores"][task_name] = round(confidence, 4)
                    results["raw_logits"][task_name] = logits[0].detach().cpu().tolist()
                
                return results
        except Exception as e:
            logger.error(f"Error in transformer classification: {e}")
            return self._classify_lightweight(text, lang)
    
    def _classify_lightweight(self, text: str, lang: str) -> Dict:
        """Lightweight rule-based classification without deep learning"""
        
        # Simple keyword-based heuristics for Tamil/Malayalam
        positive_keywords = {
            "நன்று", "சிறந்த", "வளர்ச்சி", "வெற்றி", "அருமை",  # Tamil
            "നന്നായി", "മികച്ച", "വളർച്ച", "വിജയം", "അത്യസുന്ദരം"  # Malayalam
        }
        negative_keywords = {
            "கெட்ட", "மோசம்", "பிரச்சனை", "தோல்வி", "ஆபத்து",  # Tamil
            "മോശം", "കേടായ", "പ്രശ്നം", "പരാജയം", "അപകടം"  # Malayalam
        }
        pro_govt = {
            "அரசு", "சிபாரிசு", "வளர்ச்சி", "முந்தைয়", "பொறுப்பு",  # Tamil
            "സർക്കാർ", "നയം", "വികസനം", "ഭരണം", "കടമ"  # Malayalam
        }
        opposition = {
            "எதிர்க്கட்சி", "மாறுபாடு", "சுதந்திரம்", "ஆதரவு", "விமര്ശனை",  # Tamil
            "പ്രതിപക്ഷം", "വിരോധം", "സ്വാതന്ത്ര്യം", "പിന്തുണ", "വിമർശനം"  # Malayalam
        }
        
        # Basic sentiment analysis
        positive_count = sum(1 for kw in positive_keywords if kw in text)
        negative_count = sum(1 for kw in negative_keywords if kw in text)
        
        if positive_count > negative_count:
            sentiment = "Positive"
            confidence_sentiment = min(0.95, 0.5 + (positive_count * 0.15))
        elif negative_count > positive_count:
            sentiment = "Negative"
            confidence_sentiment = min(0.95, 0.5 + (negative_count * 0.15))
        else:
            sentiment = "Neutral"
            confidence_sentiment = 0.6
        
        # Basic stance analysis
        pro_govt_count = sum(1 for kw in pro_govt if kw in text)
        opposition_count = sum(1 for kw in opposition if kw in text)
        
        if pro_govt_count > opposition_count:
            stance = "Pro-Government"
            confidence_stance = min(0.95, 0.5 + (pro_govt_count * 0.15))
        elif opposition_count > pro_govt_count:
            stance = "Opposition"
            confidence_stance = min(0.95, 0.5 + (opposition_count * 0.15))
        else:
            stance = "Neutral"
            confidence_stance = 0.6
        
        return {
            "text": text,
            "detected_language": lang,
            "classification_mode": "lightweight",
            "labels": {
                "sentiment": sentiment,
                "stance": stance,
                "misinformation": "Factual",  # Default
                "demographic": "General Public",  # Default
                "topic": "Social"  # Default
            },
            "confidence_scores": {
                "sentiment": round(confidence_sentiment, 4),
                "stance": round(confidence_stance, 4),
                "misinformation": 0.6,
                "demographic": 0.5,
                "topic": 0.55
            }
        }
    
    def classify_batch(self, texts: list, image_paths: list = None) -> list:
        """Classify multiple memes at once"""
        if image_paths is None:
            image_paths = [None] * len(texts)
        
        results = []
        for text, img_path in zip(texts, image_paths):
            results.append(self.classify_meme(text, img_path))
        
        return results
    
    def get_label_maps(self) -> Dict:
        """Get available label mappings"""
        return self.config.LABEL_MAPS
    
    def detect_language(self, text: str) -> str:
        """Detect if text is Tamil or Malayalam"""
        # Tamil unicode range: 0xB80-0xBFF
        # Malayalam unicode range: 0xD00-0xD7F
        tamil_count = sum(1 for c in text if 0xB80 <= ord(c) <= 0xBFF)
        malayalam_count = sum(1 for c in text if 0xD00 <= ord(c) <= 0xD7F)
        
        if tamil_count > malayalam_count:
            return "tamil"
        elif malayalam_count > tamil_count:
            return "malayalam"
        else:
            return "unknown"


if __name__ == "__main__":
    classifier = MemeClassifier()
    test_text = "இந்த அரசு நல்ல வேலை செய்து வருகிறது"
    result = classifier.classify_meme(test_text)

    print("Classification Result:")
    print(f"  Sentiment: {result['labels']['sentiment']} ({result['confidence_scores']['sentiment']})")
    print(f"  Stance: {result['labels']['stance']} ({result['confidence_scores']['stance']})")
    if 'misinformation' in result['labels']:
        print(f"  Misinformation: {result['labels']['misinformation']} ({result['confidence_scores']['misinformation']})")
    if 'demographic' in result['labels']:
        print(f"  Demographic: {result['labels']['demographic']} ({result['confidence_scores']['demographic']})")
    if 'topic' in result['labels']:
        print(f"  Topic: {result['labels']['topic']} ({result['confidence_scores']['topic']})")
    if 'demographic' in result['labels']:
        print(f"  Demographic: {result['labels']['demographic']} ({result['confidence_scores']['demographic']})")
    if 'topic' in result['labels']:
        print(f"  Topic: {result['labels']['topic']} ({result['confidence_scores']['topic']})")

