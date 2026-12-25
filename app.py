from flask import Flask, request, jsonify
import requests
from flask_cors import CORS
from pathlib import Path
from election_predictor import ElectionOutcomePredictor
from news_sentiment_aggregator import NewsSentimentAggregator
from meme_classifier import MemeClassifier
import logging

app = Flask(__name__)
CORS(app)  # 🔥 allow frontend requests

API_KEY = "your_anthropic_api_key"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize predictors, aggregator, and classifier with cached data
election_predictor = None
news_aggregator = None
meme_classifier = None

def get_predictor():
    """Lazy load election predictor"""
    global election_predictor
    if election_predictor is None:
        election_predictor = ElectionOutcomePredictor()
        election_predictor.load_annotations()
    return election_predictor

def get_news_aggregator():
    """Lazy load news sentiment aggregator"""
    global news_aggregator
    if news_aggregator is None:
        news_aggregator = NewsSentimentAggregator()
    return news_aggregator

def get_meme_classifier():
    """Lazy load meme classifier"""
    global meme_classifier
    if meme_classifier is None:
        logger.info("Loading meme classifier...")
        meme_classifier = MemeClassifier()
    return meme_classifier

@app.route('/classify/meme', methods=['POST'])
def classify_meme():
    """
    Classify a political meme (Tamil or Malayalam)
    Expects JSON: {
        "text": "Meme text in Tamil/Malayalam",
        "image_path": "path/to/image.jpg" (optional)
    }
    Returns: Multi-dimensional classification with confidence scores
    """
    try:
        data = request.json
        text = data.get("text", "")
        image_path = data.get("image_path")
        
        if not text:
            return jsonify({"error": "Text field is required"}), 400
        
        classifier = get_meme_classifier()
        
        # Detect language
        detected_lang = classifier.detect_language(text)
        
        # Classify meme
        result = classifier.classify_meme(text, image_path)
        result["detected_language"] = detected_lang
        
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error classifying meme: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/classify/batch', methods=['POST'])
def classify_batch():
    """
    Classify multiple memes at once
    Expects JSON: {
        "memes": [
            {"text": "meme text 1", "image_path": "path1.jpg"},
            {"text": "meme text 2", "image_path": "path2.jpg"},
            ...
        ]
    }
    Returns: Array of classification results
    """
    try:
        data = request.json
        memes = data.get("memes", [])
        
        if not memes:
            return jsonify({"error": "Memes array is required"}), 400
        
        classifier = get_meme_classifier()
        
        results = []
        for meme in memes:
            text = meme.get("text", "")
            image_path = meme.get("image_path")
            
            if text:
                result = classifier.classify_meme(text, image_path)
                result["detected_language"] = classifier.detect_language(text)
                results.append(result)
        
        return jsonify({"classifications": results, "count": len(results)})
    except Exception as e:
        logger.error(f"Error classifying batch: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/classify/labels', methods=['GET'])
def get_classification_labels():
    """
    Get available classification labels and their mappings
    """
    try:
        classifier = get_meme_classifier()
        labels = classifier.get_label_maps()
        return jsonify(labels)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Original analyze endpoint - now uses trained model instead of Claude API
    """
    try:
        data = request.json
        text = data.get("text")
        lang = data.get("lang")

        if not text:
            return jsonify({"error": "Text field is required"}), 400
        
        classifier = get_meme_classifier()
        result = classifier.classify_meme(text)
        result["language_provided"] = lang
        result["language_detected"] = classifier.detect_language(text)
        
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/predict', methods=['GET'])
def predict_election_outcome():
    """
    Get election outcome prediction based on aggregated meme sentiment and stance
    Returns: likely_winner, probability, confidence_score, and detailed analysis
    """
    try:
        predictor = get_predictor()
        prediction = predictor.calculate_election_prediction()
        return jsonify(prediction)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/report', methods=['GET'])
def get_election_report():
    """
    Get comprehensive election analysis report including:
    - Prediction with confidence
    - Demographic breakdown
    - Language-wise sentiment analysis
    - Topic distribution
    """
    try:
        predictor = get_predictor()
        report = predictor.generate_report()
        return jsonify(report)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/sentiment-by-party', methods=['GET'])
def get_sentiment_by_party():
    """
    Get aggregated sentiment scores for Pro-Government vs Opposition
    Returns breakdown of positive/negative/neutral sentiment for each party
    """
    try:
        predictor = get_predictor()
        sentiment = predictor.aggregate_sentiment_by_party()
        return jsonify(sentiment)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/demographic-analysis', methods=['GET'])
def get_demographic_analysis():
    """
    Get sentiment analysis broken down by demographic groups
    Shows which groups favor which party based on meme sentiment
    """
    try:
        predictor = get_predictor()
        demographic = predictor.get_demographic_impact()
        return jsonify(demographic)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/language-analysis', methods=['GET'])
def get_language_analysis():
    """
    Get sentiment analysis for Tamil and Malayalam languages separately
    Identifies regional preference patterns
    """
    try:
        predictor = get_predictor()
        language = predictor.get_language_preference()
        return jsonify(language)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/topics', methods=['GET'])
def get_topic_distribution():
    """
    Get distribution of topics in meme dataset
    Shows which topics are most discussed
    """
    try:
        predictor = get_predictor()
        topics = predictor.get_topic_distribution()
        return jsonify({"topic_distribution": topics})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/predict-from-meme', methods=['POST'])
def predict_from_meme():
    """
    Classify a meme and get immediate election impact prediction
    Shows how this meme affects the election prediction
    Expected JSON: {
        "text": "Meme text in Tamil/Malayalam",
        "image_path": "path/to/image.jpg" (optional)
    }
    """
    try:
        data = request.json
        text = data.get("text", "")
        image_path = data.get("image_path")
        
        if not text:
            return jsonify({"error": "Text field is required"}), 400
        
        # Classify the meme
        classifier = get_meme_classifier()
        meme_classification = classifier.classify_meme(text, image_path)
        
        # Get current election prediction
        predictor = get_predictor()
        current_prediction = predictor.calculate_election_prediction()
        
        # Analyze impact of this meme
        stance = meme_classification["labels"].get("stance", "Neutral")
        sentiment = meme_classification["labels"].get("sentiment", "Neutral")
        
        # Map sentiment to numeric value
        sentiment_value = {"Positive": 1, "Neutral": 0, "Negative": -1}.get(sentiment, 0)
        
        # Simulate impact
        impact_score = 0
        if stance == "Pro-Government":
            impact_score = sentiment_value * 0.05  # Small positive impact if positive sentiment
        elif stance == "Opposition":
            impact_score = -sentiment_value * 0.05  # Small positive impact if negative sentiment
        
        # Adjust winning probability
        adjusted_probability = current_prediction["winning_probability"] + impact_score
        adjusted_probability = max(0.0, min(1.0, adjusted_probability))
        
        return jsonify({
            "meme_classification": meme_classification,
            "current_prediction": current_prediction["likely_winner"],
            "current_probability": current_prediction["winning_probability"],
            "adjusted_probability": round(adjusted_probability, 3),
            "estimated_impact": round(impact_score, 3),
            "impact_direction": "Pro-Government" if impact_score > 0 else "Opposition" if impact_score < 0 else "Neutral"
        })
    except Exception as e:
        logger.error(f"Error predicting from meme: {e}")
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────
# NEWS SENTIMENT ANALYSIS ENDPOINTS
# ─────────────────────────────────────────────

@app.route('/news/add', methods=['POST'])
def add_news_article():
    """
    Add a news article with sentiment analysis
    Expected JSON: {
        "title": str,
        "content": str,
        "sentiment": float (-1.0 to 1.0),
        "topic": str,
        "source": str,
        "date": str (ISO format),
        "party_stance": str ("Pro-Government", "Opposition", or "Neutral")
    }
    """
    try:
        data = request.json
        aggregator = get_news_aggregator()
        aggregator.add_news_article(**data)
        return jsonify({"status": "success", "message": "Article added"})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/news/bulk', methods=['POST'])
def add_bulk_news():
    """
    Add multiple news articles at once
    Expected JSON: array of article objects
    """
    try:
        articles = request.json
        aggregator = get_news_aggregator()
        aggregator.add_bulk_news(articles)
        return jsonify({"status": "success", "message": f"Added {len(articles)} articles"})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/news/sentiment-by-party', methods=['GET'])
def get_news_sentiment_by_party():
    """
    Get news sentiment analysis by party stance
    """
    try:
        aggregator = get_news_aggregator()
        sentiment = aggregator.get_news_sentiment_by_party()
        return jsonify(sentiment)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/news/topic-sentiment', methods=['GET'])
def get_news_topic_sentiment():
    """
    Get news sentiment breakdown by topic (Economy, Healthcare, etc.)
    """
    try:
        aggregator = get_news_aggregator()
        topic_sentiment = aggregator.get_topic_sentiment()
        return jsonify(topic_sentiment)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/news/trend', methods=['GET'])
def get_news_trend():
    """
    Get sentiment trend over recent period
    Query param: days (default: 30)
    """
    try:
        days = request.args.get('days', default=30, type=int)
        aggregator = get_news_aggregator()
        trend = aggregator.get_recent_sentiment_trend(days=days)
        return jsonify({"trend": trend})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/news/source-bias', methods=['GET'])
def get_news_source_bias():
    """
    Analyze bias of news sources
    """
    try:
        aggregator = get_news_aggregator()
        bias = aggregator.get_source_bias()
        return jsonify(bias)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/election/combined-report', methods=['GET'])
def get_combined_election_report():
    """
    Get combined election prediction report including both meme and news sentiment
    Integrates meme analysis with news sentiment for comprehensive prediction
    """
    try:
        predictor = get_predictor()
        aggregator = get_news_aggregator()
        
        # Get meme-based prediction
        meme_prediction = predictor.calculate_election_prediction()
        
        # Generate combined report
        combined_report = aggregator.generate_combined_report(meme_prediction)
        return jsonify(combined_report)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "ok", "service": "Political Meme Classifier & Election Predictor"})


if __name__ == "__main__":
    app.run(debug=True)