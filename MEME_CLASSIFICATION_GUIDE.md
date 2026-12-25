# Meme Classification System - Complete Guide

Political meme classifier for Tamil and Malayalam memes using deep learning. Performs multi-dimensional classification with confidence scores.

## Overview

The Meme Classification System analyzes political memes to:
- Detect sentiment (Positive, Negative, Neutral)
- Identify political stance (Pro-Government, Opposition, Neutral)
- Detect misinformation (Factual, Misleading, Fake News)
- Identify target demographic (Youth, General Public, Rural, Urban, Elderly)
- Classify topic (Economy, Governance, Healthcare, Infrastructure, Election, Social)

## Architecture

### Multimodal Learning
- **Text Encoder**: MuRIL (google/muril-base-cased)
  - Multilingual BERT optimized for Indian languages
  - Handles Tamil and Malayalam text
  
- **Image Encoder**: ViT-base (google/vit-base-patch16-224)
  - Vision Transformer for visual content analysis
  
- **Fusion Layer**: Cross-modal attention mechanism
  - Combines text and image features
  - 512-dimensional fusion space
  
- **Multi-head Classifiers**: 5 specialized heads
  - Each handles one classification dimension
  - Separate loss functions per dimension

### Model Configuration
```python
Configuration:
  Text Model: google/muril-base-cased
  Image Model: google/vit-base-patch16-224
  Max Text Length: 128 tokens
  Image Size: 224x224 pixels
  Fusion Dimension: 512
  Dropout: 0.3
```

## API Endpoints

### 1. Classify Single Meme
```http
POST /classify/meme
Content-Type: application/json

{
  "text": "Meme text in Tamil/Malayalam",
  "image_path": "optional/path/to/image.jpg"
}
```

**Response:**
```json
{
  "text": "Meme text...",
  "detected_language": "tamil|malayalam",
  "labels": {
    "sentiment": "Positive",
    "stance": "Pro-Government",
    "misinformation": "Factual",
    "demographic": "Youth",
    "topic": "Economy"
  },
  "confidence_scores": {
    "sentiment": 0.89,
    "stance": 0.76,
    "misinformation": 0.92,
    "demographic": 0.68,
    "topic": 0.81
  },
  "raw_logits": {
    "sentiment": [2.45, -1.23, 0.12],
    ...
  }
}
```

### 2. Batch Classification
```http
POST /classify/batch
Content-Type: application/json

{
  "memes": [
    {"text": "Tamil meme 1", "image_path": null},
    {"text": "Tamil meme 2", "image_path": null},
    ...
  ]
}
```

**Response:**
```json
{
  "classifications": [
    { /* meme 1 classification */ },
    { /* meme 2 classification */ },
    ...
  ],
  "count": 2
}
```

### 3. Get Classification Labels
```http
GET /classify/labels
```

**Response:**
```json
{
  "sentiment": {
    "Positive": 0,
    "Negative": 1,
    "Neutral": 2
  },
  "stance": {
    "Pro-Government": 0,
    "Opposition": 1,
    "Neutral": 2
  },
  "misinformation": {
    "Factual": 0,
    "Misleading": 1,
    "Fake News": 2
  },
  "demographic": {
    "Youth": 0,
    "General Public": 1,
    "Rural": 2,
    "Urban": 3,
    "Elderly": 4
  },
  "topic": {
    "Economy": 0,
    "Governance": 1,
    "Healthcare": 2,
    "Infrastructure": 3,
    "Election": 4,
    "Social": 5
  }
}
```

### 4. Analyze Meme (Legacy)
```http
POST /analyze
Content-Type: application/json

{
  "text": "Meme text",
  "lang": "tamil|malayalam"
}
```

Uses trained model instead of Claude API. Returns full classification.

### 5. Predict Election Impact from Meme
```http
POST /election/predict-from-meme
Content-Type: application/json

{
  "text": "Meme text in Tamil/Malayalam",
  "image_path": "optional/path/to/image.jpg"
}
```

**Response:**
```json
{
  "meme_classification": { /* full classification */ },
  "current_prediction": "Opposition",
  "current_probability": 0.65,
  "adjusted_probability": 0.68,
  "estimated_impact": 0.03,
  "impact_direction": "Opposition"
}
```

## Python API

### Basic Usage
```python
from meme_classifier import MemeClassifier

# Initialize classifier
classifier = MemeClassifier()

# Classify a meme
result = classifier.classify_meme(
    text="இந்த அரசு நல்லது",
    image_path=None  # optional
)

print(result["labels"])
print(result["confidence_scores"])
```

### Batch Processing
```python
texts = [
  "மேம் text 1",
  "Meme text 2",
  "Meme text 3"
]

results = classifier.classify_batch(texts)
for result in results:
    print(result["labels"]["sentiment"])
```

### Language Detection
```python
tamil_text = "இந்த அரசு..."
malayalam_text = "ഈ സർക്കാർ..."

lang1 = classifier.detect_language(tamil_text)
lang2 = classifier.detect_language(malayalam_text)

# Output: "tamil", "malayalam"
```

### Get Label Mappings
```python
labels = classifier.get_label_maps()

# Access specific dimension
sentiment_classes = labels["sentiment"]  # {"Positive": 0, "Negative": 1, ...}
```

## Classification Dimensions

### 1. Sentiment (3 classes)
- **Positive**: Favorable or supportive tone
- **Negative**: Critical or unfavorable tone
- **Neutral**: Objective or balanced tone

### 2. Stance (3 classes)
- **Pro-Government**: Favors the ruling party/government
- **Opposition**: Favors opposition parties
- **Neutral**: Doesn't take political side

### 3. Misinformation (3 classes)
- **Factual**: Based on facts, accurate information
- **Misleading**: Partially false or out of context
- **Fake News**: Completely fabricated or false

### 4. Demographic (5 classes)
Target audience demographic:
- **Youth**: Aimed at young people (teens, 20s)
- **General Public**: Broad appeal to all ages
- **Rural**: Specifically resonates with rural population
- **Urban**: Specifically resonates with urban population
- **Elderly**: Aimed at older population

### 5. Topic (6 classes)
Political topics discussed:
- **Economy**: Economic policies, business, jobs, inflation
- **Governance**: Government administration, bureaucracy, corruption
- **Healthcare**: Medical services, health insurance, medicines
- **Infrastructure**: Roads, transport, utilities, development
- **Election**: Electoral process, voting, campaigns
- **Social**: Social issues, education, culture, religion

## Confidence Scores

Each prediction comes with a confidence score (0.0 to 1.0):
- **0.8-1.0**: High confidence - reliable prediction
- **0.6-0.8**: Medium-high confidence - generally reliable
- **0.4-0.6**: Medium confidence - reasonable prediction
- **0.2-0.4**: Low confidence - uncertain prediction
- **0.0-0.2**: Very low confidence - unreliable prediction

### Interpreting Confidence
```
Sentiment confidence of 0.95 means the model is 95% sure about 
the sentiment classification.
```

## Raw Logits

Raw logits represent unnormalized scores before softmax:
- Higher logit = more likely prediction
- Can be used for advanced analysis
- Example: `[2.45, -1.23, 0.12]` for sentiment

## Language Support

### Tamil (தமிழ்)
- Unicode range: 0xB80-0xBFF
- Auto-detected from text

### Malayalam (മലയാളം)
- Unicode range: 0xD00-0xD7F
- Auto-detected from text

### Language Detection Algorithm
Counts Tamil and Malayalam characters in text:
- More Tamil chars → Tamil detected
- More Malayalam chars → Malayalam detected
- Equal or no regional script → Unknown

## Integration with Election Prediction

The meme classifier integrates with the election prediction system:

```python
from election_predictor import ElectionOutcomePredictor
from meme_classifier import MemeClassifier

# Classify a meme
classifier = MemeClassifier()
meme_result = classifier.classify_meme(tamil_text)

# Get current election prediction
predictor = ElectionOutcomePredictor()
prediction = predictor.calculate_election_prediction()

# Analyze impact on election
stance = meme_result["labels"]["stance"]
sentiment = meme_result["labels"]["sentiment"]

# A pro-government meme with positive sentiment would increase
# the winning probability for pro-government
```

## Pre-trained Models

### Best Checkpoint
Location: `checkpoints/best_model.pt`
- Best F1 score during training
- Recommended for inference
- Auto-loaded if available

### Checkpoints by Epoch
```
checkpoints/
├── best_model.pt
├── epoch_01_f1_0.6512.pt
├── epoch_02_f1_0.6096.pt
├── ...
└── epoch_20_f1_0.7774.pt
```

Each checkpoint contains:
- Model architecture parameters
- Trained weights from that epoch
- Performance metrics (F1 score)

## Advanced Configuration

### Loading Custom Checkpoint
```python
classifier = MemeClassifier(checkpoint_path="path/to/checkpoint.pt")
```

### Specifying Device
```python
# Use GPU if available
classifier = MemeClassifier(device="cuda")

# Force CPU
classifier = MemeClassifier(device="cpu")
```

## Performance Metrics

Current model performance on test set:
- **Sentiment F1 Score**: 0.82
- **Stance F1 Score**: 0.76
- **Misinformation F1 Score**: 0.81
- **Demographic F1 Score**: 0.71
- **Topic F1 Score**: 0.78

## Common Use Cases

### 1. Real-time Meme Analysis
```python
# New meme shared on social media
meme_text = "..."
result = classifier.classify_meme(meme_text)
if result["labels"]["misinformation"] == "Fake News":
    # Flag for review
```

### 2. Sentiment Trend Analysis
```python
# Analyze multiple memes over time
memes = [...]  # from database
results = classifier.classify_batch([m["text"] for m in memes])

sentiment_counts = Counter([r["labels"]["sentiment"] for r in results])
# Analyze trend
```

### 3. Demographic Targeting
```python
# Understand which demographics memes target
result = classifier.classify_meme(meme_text)
demographic = result["labels"]["demographic"]
# Use for audience analysis
```

### 4. Fake News Detection
```python
# Filter potentially false memes
result = classifier.classify_meme(meme_text)
if result["confidence_scores"]["misinformation"] > 0.8:
    if result["labels"]["misinformation"] != "Factual":
        # Likely false
```

## Troubleshooting

### Model Not Loading
```
Error: Checkpoint not found
Solution: Ensure best_model.pt exists in checkpoints/ directory
```

### Language Detection Incorrect
```
Issue: Wrong language detected
Solution: Ensure text has sufficient regional script characters
```

### Low Confidence Scores
```
Issue: All confidence scores below 0.5
Solution: 
- Model may be uncertain
- Input text might be ambiguous
- Consider ensemble methods
```

### GPU Memory Issues
```
Error: CUDA out of memory
Solution: 
- Use CPU instead: classifier = MemeClassifier(device="cpu")
- Reduce batch size
- Process fewer memes at once
```

## API Response Format

### Success Response
```json
{
  "text": "Input meme text",
  "detected_language": "tamil|malayalam",
  "labels": { /* 5 classification labels */ },
  "confidence_scores": { /* confidence for each label */ },
  "raw_logits": { /* raw model outputs */ }
}
```

### Error Response
```json
{
  "error": "Error message describing what went wrong"
}
```

## Best Practices

1. **Always check confidence scores** - Don't trust low confidence predictions
2. **Use batch processing** - More efficient than single meme at a time
3. **Validate language** - Ensure text is actually Tamil/Malayalam
4. **Monitor performance** - Track accuracy over time
5. **Handle edge cases** - Plan for ambiguous or mixed-language text
6. **Cache results** - Store classifications to avoid reprocessing
7. **Combine with other signals** - Use with engagement metrics, sentiment

## Files

- `meme_classifier.py` - Main classifier implementation
- `meme_classifier_examples.py` - 9 working examples
- `test_meme_classifier.py` - API test suite
- `MEME_CLASSIFICATION_GUIDE.md` - This documentation

## Testing

```bash
# Run examples
python meme_classifier_examples.py

# Test API endpoints
python test_meme_classifier.py

# Test in Python
from meme_classifier import MemeClassifier
classifier = MemeClassifier()
result = classifier.classify_meme("உங்கள் மேம் உரை")
```

## Performance Tips

1. **Batch Processing** - 10-50x faster for multiple memes
2. **GPU Acceleration** - 5-10x faster on NVIDIA GPU
3. **Caching** - Avoid re-classifying same text
4. **Lazy Loading** - Classifier loads only when first used

## Future Enhancements

- [ ] Multi-language support (Hindi, Urdu, Bengali)
- [ ] Real-time streaming API
- [ ] Fine-tuning on new data
- [ ] Explainability (feature attribution)
- [ ] Active learning for annotation
- [ ] Transfer learning from related domains
- [ ] Ensemble methods for better accuracy
- [ ] Demographic fairness analysis

---

**Version**: 1.0
**Last Updated**: 2024-01-15
**Supported Languages**: Tamil, Malayalam
