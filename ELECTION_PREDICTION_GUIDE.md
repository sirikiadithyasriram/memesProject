# Election Outcome Prediction System

A comprehensive political machine learning system that predicts election outcomes by analyzing political meme sentiment and incorporating external news sentiment data.

## Overview

This system extends the existing Political Meme Classifier with election outcome prediction capabilities. It analyzes:

- **Meme Sentiment Analysis**: Sentiment and political stance from Tamil and Malayalam memes
- **Demographic Breakdown**: How different demographic groups lean politically based on meme trends
- **Language Analysis**: Regional preferences through Tamil and Malayalam language analysis
- **News Integration**: Optional integration of news sentiment for comprehensive predictions
- **Topic Analysis**: Tracks which political topics are most discussed

## Components

### 1. **election_predictor.py** - Core Prediction Module

Analyzes meme data to predict election outcomes.

#### Key Classes:
- `ElectionOutcomePredictor`: Main prediction engine

#### Key Methods:

```python
# Load and analyze data
predictor = ElectionOutcomePredictor()
predictor.load_annotations()

# Get election prediction
prediction = predictor.calculate_election_prediction()
# Returns: {
#     "likely_winner": "Pro-Government|Opposition|Too Close to Call",
#     "winning_probability": 0.0-1.0,
#     "confidence_score": 0.0-1.0,
#     "prediction_score": -1.0 to 1.0,
#     "aggregated_sentiment": {...},
#     "sample_size": int,
#     "analysis_timestamp": str
# }

# Demographic analysis
demographic = predictor.get_demographic_impact()
# Shows sentiment by demographic group (Youth, Rural, Urban, etc.)

# Language analysis
language = predictor.get_language_preference()
# Compare Tamil vs Malayalam sentiment

# Generate full report
report = predictor.generate_report()
# Comprehensive analysis with all metrics
```

### 2. **news_sentiment_aggregator.py** - External News Integration

Incorporates news sentiment data for enhanced predictions.

#### Key Classes:
- `NewsSentimentAggregator`: Aggregates and analyzes news sentiment

#### Key Methods:

```python
# Initialize aggregator
aggregator = NewsSentimentAggregator()

# Add news articles
aggregator.add_news_article(
    title="Article Title",
    content="Article content...",
    sentiment=-0.5,  # -1.0 (very negative) to 1.0 (very positive)
    topic="Economy|Healthcare|Election|etc",
    source="News Source Name",
    date="2024-01-01T12:00:00",
    party_stance="Pro-Government|Opposition|Neutral"
)

# Bulk add from JSON
articles = [
    {name, title, content, sentiment, topic, source, date, party_stance},
    ...
]
aggregator.add_bulk_news(articles)

# Get news sentiment by party
news_sentiment = aggregator.get_news_sentiment_by_party()

# Get topic-wise analysis
topics = aggregator.get_topic_sentiment()

# Get recent trend
trend = aggregator.get_recent_sentiment_trend(days=30)

# Analyze source bias
bias = aggregator.get_source_bias()

# Generate combined report
combined = aggregator.generate_combined_report(meme_prediction)
```

### 3. **Flask API Endpoints**

The `app.py` Flask server provides REST API endpoints for accessing predictions.

#### Election Prediction Endpoints:

```
GET /election/predict
- Returns: Election outcome prediction with probability and confidence scores

GET /election/report
- Returns: Comprehensive report including demographic, language, and topic analysis

GET /election/sentiment-by-party
- Returns: Aggregated sentiment scores for Pro-Government vs Opposition

GET /election/demographic-analysis
- Returns: Sentiment breakdown by demographic groups (Youth, Rural, Urban, Elderly)

GET /election/language-analysis
- Returns: Separate sentiment analysis for Tamil and Malayalam

GET /election/topics
- Returns: Distribution of political topics in meme dataset
```

#### News Sentiment Endpoints:

```
POST /news/add
- Add single news article
- Body: {
    "title": str,
    "content": str,
    "sentiment": float,
    "topic": str,
    "source": str,
    "date": str (ISO),
    "party_stance": str
}

POST /news/bulk
- Add multiple news articles at once
- Body: array of article objects

GET /news/sentiment-by-party
- Get news sentiment by party stance

GET /news/topic-sentiment
- Get sentiment breakdown by topic

GET /news/trend?days=30
- Get sentiment trend over recent period

GET /news/source-bias
- Analyze bias of news sources

GET /election/combined-report
- Integrated meme + news prediction with adjusted probabilities
```

#### Health Check:
```
GET /health
- Returns: {"status": "ok", "service": "Political Meme Classifier & Election Predictor"}
```

### 4. **election-predictor.html** - Interactive Web Dashboard

Modern web interface for visualizing election predictions.

#### Features:
- **Main Prediction Widget**: Shows likely winner, probability, and confidence
- **Sentiment Breakdown**: Pie chart showing meme distribution by party
- **Stance Distribution**: Bar chart comparing sentiment across parties
- **Topic Distribution**: Pie chart of discussed topics
- **Demographic Analysis**: Table showing different demographic preferences
- **Language Analysis**: Separate sentiment metrics for Tamil and Malayalam
- **Auto-refresh**: Data is kept current with regular updates

#### Access:
```
Open in browser: file:///c:/meme-project/election-predictor.html
For interactive features, ensure Flask server is running on http://localhost:5000
```

## Installation & Setup

### Prerequisites
```bash
pip install -r requirements.txt
```

Make sure these are added to `requirements.txt`:
```
flask>=2.0.0
flask-cors>=3.0.10
```

### Running the System

#### 1. Start Flask API Server
```bash
python app.py
```
Server runs on `http://localhost:5000`

#### 2. Access Web Dashboard
```
Open in browser: file:///c:/meme-project/election-predictor.html
```

#### 3. Use Python API Directly
```python
from election_predictor import ElectionOutcomePredictor
from news_sentiment_aggregator import NewsSentimentAggregator

# Meme analysis
predictor = ElectionOutcomePredictor()
prediction = predictor.generate_report()

# News integration
aggregator = NewsSentimentAggregator()
aggregator.add_news_article(...)
combined = aggregator.generate_combined_report(prediction)
```

## API Response Examples

### Election Prediction
```json
{
    "likely_winner": "Opposition",
    "winning_probability": 0.65,
    "confidence_score": 0.85,
    "prediction_score": 0.3,
    "sample_size": 150,
    "aggregated_sentiment": {
        "pro_government": {
            "positive": 25,
            "negative": 40,
            "neutral": 20,
            "count": 85,
            "avg_sentiment_score": -0.18
        },
        "opposition": {
            "positive": 35,
            "negative": 20,
            "neutral": 10,
            "count": 65,
            "avg_sentiment_score": 0.23
        }
    }
}
```

### Demographic Analysis
```json
{
    "Youth": {
        "pro_government_sentiment_avg": -0.25,
        "opposition_sentiment_avg": 0.35,
        "likely_preference": "Opposition",
        "sample_count": 40
    },
    "Urban": {
        "pro_government_sentiment_avg": -0.10,
        "opposition_sentiment_avg": 0.20,
        "likely_preference": "Opposition",
        "sample_count": 35
    }
}
```

### Combined Report (Meme + News)
```json
{
    "adjusted_prediction": {
        "likely_winner": "Opposition",
        "original_probability": 0.65,
        "news_adjusted_probability": 0.70,
        "news_impact": 0.05
    },
    "combined_confidence": 0.87,
    "total_sources": 5,
    "total_articles": 25
}
```

## Data Format

### Annotation Format (from train.json)
```json
{
    "id": "ma_00129",
    "image_path": "24.jpg",
    "text": "Meme text in Tamil/Malayalam",
    "language": "tamil|malayalam",
    "labels": {
        "sentiment": "Positive|Negative|Neutral",
        "stance": "Pro-Government|Opposition|Neutral",
        "misinformation": "Factual|Misleading|Fake News",
        "demographic": "Youth|General Public|Rural|Urban|Elderly",
        "topic": "Economy|Governance|Healthcare|Infrastructure|Election|Social"
    }
}
```

### News Article Format
```json
{
    "title": "Article Headline",
    "content": "Full article content...",
    "sentiment": 0.75,
    "topic": "Economy",
    "source": "News Source Name",
    "date": "2024-01-01T12:00:00",
    "party_stance": "Pro-Government"
}
```

## Interpretation Guide

### Prediction Score (-1.0 to 1.0)
- **-0.8 to -1.0**: Strong Pro-Government advantage
- **-0.3 to -0.8**: Pro-Government advantage
- **-0.3 to 0.3**: Too close to call
- **0.3 to 0.8**: Opposition advantage
- **0.8 to 1.0**: Strong Opposition advantage

### Confidence Score (0.0 to 1.0)
- **0.0-0.3**: Low confidence (limited data)
- **0.3-0.7**: Medium confidence (reasonable sample size)
- **0.7-1.0**: High confidence (large dataset)

### Sentiment Scores
- **Positive (1.0)**: Favorable coverage for that party
- **Neutral (0.0)**: Neutral mention
- **Negative (-1.0)**: Unfavorable coverage for that party

## Advanced Usage

### Custom Analysis
```python
from election_predictor import ElectionOutcomePredictor

predictor = ElectionOutcomePredictor()
predictor.load_annotations(['train.json', 'test.json'])

# Get topic distribution
topics = predictor.get_topic_distribution()

# Get demographic impact
demographic = predictor.get_demographic_impact()

# Full report
report = predictor.generate_report()
```

### Integration with News Data
```python
from news_sentiment_aggregator import NewsSentimentAggregator

# Load news articles
aggregator = NewsSentimentAggregator()
aggregator.add_bulk_news(news_articles)

# Get combined prediction
combined_report = aggregator.generate_combined_report(meme_prediction)

# Analyze source bias
bias = aggregator.get_source_bias()
```

### Time-Series Analysis
```python
# Get trend over last 60 days
trend = aggregator.get_recent_sentiment_trend(days=60)

# Analyze how sentiment evolves
for daily_data in trend:
    print(f"{daily_data['date']}: "
          f"Pro-Govt avg: {daily_data['pro_government_avg']}, "
          f"Opposition avg: {daily_data['opposition_avg']}")
```

## Model Performance

The prediction system uses multi-dimensional analysis:

- **Sentiment Analysis**: Positive/Negative/Neutral classification
- **Stance Detection**: Pro-Government vs Opposition identification
- **Demographic Distribution**: Breakdown by demographic groups
- **Topic Relevance**: Identifies election-related discussions
- **Language Support**: Tamil and Malayalam native speakers

### Confidence Factors
- Sample size (more memes = higher confidence)
- Data recency (recent data weights higher)
- Demographic coverage (across all groups)
- Topic relevance (election-specific content)

## Limitations & Considerations

1. **Data Quality**: Predictions depend on quality of annotations in training data
2. **Language Bias**: May favor languages with more training data (currently Tamil/Malayalam)
3. **Demographic Bias**: Sample demographics must reflect actual population
4. **Temporal Relevance**: Results based on historical data, user can add new news
5. **Stance Detection**: Relies on explicit stance labels in data
6. **Misinformation**: May not fully account for viral misinformation

## Future Enhancements

- Real-time news API integration (RSS feeds, news APIs)
- Social media sentiment aggregation
- Temporal trend analysis
- Geographical breakdown (state/district level)
- Automatic sentiment classification using transformers
- Interactive historical prediction comparison
- Polling data integration
- Cross-language sentiment transfer

## Troubleshooting

### Flask server won't start
```bash
# Check if port 5000 is in use
netstat -an | grep 5000

# Use different port
python app.py --port 8000
```

### CORS errors in web dashboard
- Ensure Flask server is running locally
- Check browser console for specific error
- Verify API endpoints are accessible

### No data showing
- Verify annotation JSON files exist in `data/annotations/`
- Check file format matches expected schema
- Run `predictor.load_annotations()` to verify data loads

## License & Attribution

This election prediction system extends the Political Meme Classifier project developed by Amrita School of Computing.

---

**Last Updated**: 2024
**Version**: 1.0
