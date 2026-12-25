#!/usr/bin/env python3
"""
Meme Classification - Quick Start Examples
Demonstrates how to use the meme classifier for Tamil and Malayalam memes
"""

import json
from meme_classifier import MemeClassifier


def example_1_basic_classification():
    """Example 1: Classify a single meme"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Meme Classification")
    print("="*60)
    
    classifier = MemeClassifier()
    
    # Sample Tamil meme
    tamil_text = "இந்த அரசு பொருளாதாரத்தை நல்லமுறையில் நிர்வகித்து வருகிறது"
    print(f"\nTamil Meme: {tamil_text}")
    
    result = classifier.classify_meme(tamil_text)
    
    print("\nClassification Results:")
    for task, label in result["labels"].items():
        confidence = result["confidence_scores"][task]
        print(f"  {task.capitalize()}: {label} (confidence: {confidence})")


def example_2_language_detection():
    """Example 2: Detect language of meme"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Language Detection")
    print("="*60)
    
    classifier = MemeClassifier()
    
    test_texts = [
        ("இந்த அரசு நன்றாக இருக்கிறது", "Tamil"),
        ("ഈ സർക്കാർ നന്നായി പ്രവർത്തിക്കുന്നു", "Malayalam"),
        ("Hello world", "English"),
    ]
    
    print("\nLanguage Detection Results:")
    for text, expected_lang in test_texts:
        detected = classifier.detect_language(text)
        print(f"  Text: {text[:30]}...")
        print(f"    Expected: {expected_lang}, Detected: {detected.upper()}")


def example_3_batch_classification():
    """Example 3: Classify multiple memes at once"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Batch Meme Classification")
    print("="*60)
    
    classifier = MemeClassifier()
    
    tamil_memes = [
        "இந்த அரசு மிகவும் நல்லது",
        "எதிர்க்கட்சி நன்றாக செயல்பட வேண்டும்",
        "அரசியல் சிக்கலாக உள்ளது",
    ]
    
    print(f"\nClassifying {len(tamil_memes)} memes...")
    results = classifier.classify_batch(tamil_memes)
    
    for i, result in enumerate(results, 1):
        sentiment = result["labels"]["sentiment"]
        stance = result["labels"]["stance"]
        print(f"\nMeme {i}:")
        print(f"  Sentiment: {sentiment}")
        print(f"  Stance: {stance}")


def example_4_label_maps():
    """Example 4: View all available classification labels"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Available Classification Labels")
    print("="*60)
    
    classifier = MemeClassifier()
    labels = classifier.get_label_maps()
    
    print("\nAvailable Classification Dimensions:")
    for dimension, classes in labels.items():
        print(f"\n{dimension.upper()}:")
        for class_name in classes.keys():
            print(f"  • {class_name}")


def example_5_confidence_analysis():
    """Example 5: Analyze confidence scores for classification"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Confidence Score Analysis")
    print("="*60)
    
    classifier = MemeClassifier()
    
    tamil_text = "தமிழ்நாட்டின் பொருளாதாரம் வளர்ந்து வருகிறது"
    print(f"\nAnalyzing meme: {tamil_text}")
    
    result = classifier.classify_meme(tamil_text)
    
    print("\nConfidence Scores by Classification Dimension:")
    print("\nScore Distribution:")
    for task, confidence in result["confidence_scores"].items():
        confidence_pct = confidence * 100
        bar = "█" * int(confidence_pct / 5)
        print(f"  {task.capitalize():15} {bar:20} {confidence_pct:5.1f}%")


def example_6_multimodal_classification():
    """Example 6: Classify meme with both text and image"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Multimodal Meme Classification (Text + Image)")
    print("="*60)
    
    classifier = MemeClassifier()
    
    # Using text without image (image path doesn't exist, so blank image used)
    tamil_text = "இந்த அரசு நல்ல நடப்பு கொள்கைகளை கொண்டுள்ளது"
    print(f"\nMeme Text: {tamil_text}")
    print("Note: Image processing is optional - can use text-only or text+image")
    
    result = classifier.classify_meme(tamil_text)
    
    print("\nMultimodal Classification Results:")
    print(f"Language Detected: {result.get('language', 'unknown').upper()}")
    print("\nPredictions:")
    for task, label in result["labels"].items():
        confidence = result["confidence_scores"][task]
        print(f"  {task.capitalize()}: {label} ({confidence:.2%})")


def example_7_stance_analysis():
    """Example 7: Analyze political stance of memes"""
    print("\n" + "="*60)
    print("EXAMPLE 7: Political Stance Analysis")
    print("="*60)
    
    classifier = MemeClassifier()
    
    meme_samples = [
        ("இந்த அரசு பிரமாணிக மற்றும் நேர்மையான", "Pro-Government"),
        ("எதிர்க்கட்சி மக்களை பாதுகாக்கிறது", "Opposition"),
        ("அரசியல் ஆகி விட்டது சாதாரணமாக", "Neutral"),
    ]
    
    print("\nAnalyzing Political Stance Across Different Memes:")
    for text, expected_stance in meme_samples:
        result = classifier.classify_meme(text)
        actual_stance = result["labels"]["stance"]
        confidence = result["confidence_scores"]["stance"]
        
        status = "✓" if actual_stance == expected_stance else "✗"
        print(f"\n{status} {text[:40]}...")
        print(f"  Expected: {expected_stance}, Detected: {actual_stance} ({confidence:.2%})")


def example_8_raw_logits():
    """Example 8: Inspect raw model outputs (logits)"""
    print("\n" + "="*60)
    print("EXAMPLE 8: Raw Model Outputs (Logits)")
    print("="*60)
    
    classifier = MemeClassifier()
    
    tamil_text = "நமது நாட்டின் வளர்ச்சி தொடர்ந்து கொண்டே உள்ளது"
    print(f"\nMeme: {tamil_text}")
    
    result = classifier.classify_meme(tamil_text)
    
    # Show sentiment logits as example
    sentiment_logits = result["raw_logits"]["sentiment"]
    sentiment_classes = ["Positive", "Negative", "Neutral"]
    
    print("\nRaw Logits for Sentiment Dimension:")
    for class_name, logit in zip(sentiment_classes, sentiment_logits):
        print(f"  {class_name}: {logit:.4f}")


def example_9_demographic_targeting():
    """Example 9: Analyze which demographic a meme targets"""
    print("\n" + "="*60)
    print("EXAMPLE 9: Demographic Targeting Analysis")
    print("="*60)
    
    classifier = MemeClassifier()
    
    meme_samples = [
        "இளைய தலைமுறைக்கு சிறந்த வேலை வாய்ப்புகள் வழங்கப்பட வேண்டும்",
        "கிராம மக்களின் நலன் பாதுகாக்க வேண்டும்",
        "நகர்ப்புற கட்டமைப்பு மேம்பாடு அவசியம்",
    ]
    
    print("\nDemographic Targeting Analysis:")
    for text in meme_samples:
        result = classifier.classify_meme(text)
        demographic = result["labels"]["demographic"]
        confidence = result["confidence_scores"]["demographic"]
        
        print(f"\nMeme: {text[:50]}...")
        print(f"  Target Demographic: {demographic} ({confidence:.2%})")


def main():
    """Run all examples"""
    print("\n" + "="*60)
    print("MEME CLASSIFICATION - QUICK START EXAMPLES")
    print("Tamil & Malayalam Political Meme Classifier")
    print("="*60)
    
    try:
        example_1_basic_classification()
        example_2_language_detection()
        example_3_batch_classification()
        example_4_label_maps()
        example_5_confidence_analysis()
        example_6_multimodal_classification()
        example_7_stance_analysis()
        example_8_raw_logits()
        example_9_demographic_targeting()
        
        print("\n" + "="*60)
        print("✅ All examples completed successfully!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
