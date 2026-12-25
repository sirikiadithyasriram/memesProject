"""
News sentiment aggregation for election outcome prediction
Allows integration of external news sentiment data with meme-based analysis
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import defaultdict, Counter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NewsSentimentAggregator:
    """
    Aggregates sentiment from news sources and combines with meme analysis
    to provide a more comprehensive election prediction
    """

    def __init__(self):
        self.news_data = []
        self.weighted_sentiment = defaultdict(lambda: {"score": 0, "count": 0})
        
    def add_news_article(self, 
                        title: str, 
                        content: str, 
                        sentiment: float,  # -1.0 to 1.0
                        topic: str,
                        source: str,
                        date: str,
                        party_stance: str = "Neutral"):  # "Pro-Government", "Opposition", "Neutral"
        """
        Add a news article with sentiment analysis
        
        Args:
            title: Article headline
            content: Article body
            sentiment: Sentiment score (-1.0 = very negative, 1.0 = very positive)
            topic: Topic category (e.g., "Economy", "Healthcare", "Election")
            source: News source name
            date: Publication date (ISO format)
            party_stance: Which party the article favors
        """
        article = {
            "id": f"news_{len(self.news_data)}",
            "title": title,
            "content": content,
            "sentiment": sentiment,
            "topic": topic,
            "source": source,
            "date": date,
            "party_stance": party_stance
        }
        self.news_data.append(article)
        logger.info(f"Added news article: {title[:50]}... from {source}")
    
    def add_bulk_news(self, articles: List[Dict]):
        """Add multiple news articles at once"""
        for article in articles:
            self.add_news_article(**article)
    
    def load_news_from_json(self, filepath: str):
        """Load news data from JSON file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                articles = json.load(f)
                if isinstance(articles, list):
                    self.add_bulk_news(articles)
                else:
                    logger.error("JSON file should contain an array of articles")
        except FileNotFoundError:
            logger.warning(f"News file not found: {filepath}")
    
    def get_news_sentiment_by_party(self) -> Dict:
        """
        Aggregate news sentiment by party stance
        Returns sentiment breakdown for pro-government vs opposition coverage
        """
        party_sentiment = {
            "pro_government": {"positive": 0, "negative": 0, "count": 0, "avg": 0.0},
            "opposition": {"positive": 0, "negative": 0, "count": 0, "avg": 0.0},
            "neutral": {"positive": 0, "negative": 0, "count": 0, "avg": 0.0}
        }
        
        for article in self.news_data:
            stance = article.get("party_stance", "neutral").lower()
            sentiment = article.get("sentiment", 0)
            
            if stance == "pro_government":
                category = party_sentiment["pro_government"]
            elif stance == "opposition":
                category = party_sentiment["opposition"]
            else:
                category = party_sentiment["neutral"]
            
            category["count"] += 1
            category["avg"] += sentiment
            if sentiment > 0:
                category["positive"] += 1
            elif sentiment < 0:
                category["negative"] += 1
        
        # Normalize averages
        for category in party_sentiment.values():
            if category["count"] > 0:
                category["avg"] /= category["count"]
        
        return party_sentiment
    
    def get_topic_sentiment(self) -> Dict[str, Dict]:
        """Get sentiment breakdown by topic (Economy, Healthcare, etc.)"""
        topic_sentiment = defaultdict(lambda: {
            "articles": 0,
            "avg_sentiment": 0.0,
            "positive": 0,
            "negative": 0,
            "pro_govt_coverage": 0,
            "opposition_coverage": 0
        })
        
        for article in self.news_data:
            topic = article.get("topic", "Other")
            sentiment = article.get("sentiment", 0)
            stance = article.get("party_stance", "").lower()
            
            data = topic_sentiment[topic]
            data["articles"] += 1
            data["avg_sentiment"] += sentiment
            
            if sentiment > 0:
                data["positive"] += 1
            else:
                data["negative"] += 1
            
            if stance == "pro_government":
                data["pro_govt_coverage"] += 1
            elif stance == "opposition":
                data["opposition_coverage"] += 1
        
        # Normalize
        result = {}
        for topic, data in topic_sentiment.items():
            if data["articles"] > 0:
                data["avg_sentiment"] /= data["articles"]
                result[topic] = data
        
        return result
    
    def get_recent_sentiment_trend(self, days: int = 30) -> List[Dict]:
        """
        Get sentiment trend over recent period
        Returns daily aggregated sentiment
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        
        daily_sentiment = defaultdict(lambda: {
            "pro_govt_sentiment": 0,
            "opposition_sentiment": 0,
            "count": 0,
            "articles": []
        })
        
        for article in self.news_data:
            try:
                article_date = datetime.fromisoformat(article["date"])
                if article_date >= cutoff_date:
                    date_key = article_date.strftime("%Y-%m-%d")
                    sentiment = article.get("sentiment", 0)
                    stance = article.get("party_stance", "").lower()
                    
                    if stance == "pro_government":
                        daily_sentiment[date_key]["pro_govt_sentiment"] += sentiment
                    elif stance == "opposition":
                        daily_sentiment[date_key]["opposition_sentiment"] += sentiment
                    
                    daily_sentiment[date_key]["count"] += 1
                    daily_sentiment[date_key]["articles"].append(article.get("title", ""))
            except ValueError:
                logger.warning(f"Invalid date format: {article.get('date')}")
        
        # Convert to sorted list
        trend = []
        for date in sorted(daily_sentiment.keys()):
            data = daily_sentiment[date]
            trend.append({
                "date": date,
                "pro_government_avg": round(data["pro_govt_sentiment"] / data["count"] if data["count"] > 0 else 0, 3),
                "opposition_avg": round(data["opposition_sentiment"] / data["count"] if data["count"] > 0 else 0, 3),
                "article_count": data["count"]
            })
        
        return trend
    
    def get_source_bias(self) -> Dict[str, Dict]:
        """Analyze bias of news sources"""
        source_bias = defaultdict(lambda: {
            "articles": 0,
            "avg_sentiment": 0.0,
            "pro_govt_coverage": 0,
            "opposition_coverage": 0,
            "pro_govt_ratio": 0.0
        })
        
        for article in self.news_data:
            source = article.get("source", "Unknown")
            sentiment = article.get("sentiment", 0)
            stance = article.get("party_stance", "").lower()
            
            data = source_bias[source]
            data["articles"] += 1
            data["avg_sentiment"] += sentiment
            
            if stance == "pro_government":
                data["pro_govt_coverage"] += 1
            elif stance == "opposition":
                data["opposition_coverage"] += 1
        
        # Normalize and calculate ratios
        result = {}
        for source, data in source_bias.items():
            if data["articles"] > 0:
                data["avg_sentiment"] /= data["articles"]
                total_political = data["pro_govt_coverage"] + data["opposition_coverage"]
                if total_political > 0:
                    data["pro_govt_ratio"] = round(data["pro_govt_coverage"] / total_political, 3)
            result[source] = data
        
        return result
    
    def generate_combined_report(self, meme_prediction: Dict) -> Dict:
        """
        Combine meme-based prediction with news sentiment
        Returns integrated analysis
        """
        news_sentiment = self.get_news_sentiment_by_party()
        topic_sentiment = self.get_topic_sentiment()
        trend = self.get_recent_sentiment_trend()
        source_bias = self.get_source_bias()
        
        # Adjust prediction based on news sentiment
        meme_winner = meme_prediction.get("likely_winner", "Unknown")
        meme_prob = meme_prediction.get("winning_probability", 0.5)
        
        news_pro_govt_avg = news_sentiment["pro_government"]["avg"]
        news_opposition_avg = news_sentiment["opposition"]["avg"]
        
        # Calculate news-based adjustment
        news_advantage = news_opposition_avg - news_pro_govt_avg
        adjusted_probability = meme_prob + (news_advantage * 0.2)  # News gets 20% weight
        adjusted_probability = max(0.0, min(1.0, adjusted_probability))  # Clamp [0, 1]
        
        return {
            "meme_based_prediction": meme_prediction,
            "news_sentiment_analysis": news_sentiment,
            "topic_analysis": topic_sentiment,
            "recent_trend": trend,
            "source_bias_analysis": source_bias,
            "adjusted_prediction": {
                "likely_winner": meme_winner,
                "original_probability": round(meme_prob, 3),
                "news_adjusted_probability": round(adjusted_probability, 3),
                "news_impact": round(news_advantage * 0.2, 3)
            },
            "combined_confidence": round(
                (meme_prediction.get("confidence_score", 0.5) + 
                 min(len(self.news_data) / 100, 1.0)) / 2, 3
            ),
            "total_sources": len(source_bias),
            "total_articles": len(self.news_data),
            "report_timestamp": datetime.now().isoformat()
        }


# Example usage function
def create_sample_news_data():
    """Create sample news articles for testing"""
    sample_articles = [
        {
            "title": "Economy shows signs of recovery",
            "content": "Recent economic indicators suggest positive growth...",
            "sentiment": 0.7,
            "topic": "Economy",
            "source": "Economic Times",
            "date": datetime.now().isoformat(),
            "party_stance": "Pro-Government"
        },
        {
            "title": "Healthcare system struggles with funding",
            "content": "Experts criticize government's healthcare budget allocation...",
            "sentiment": -0.6,
            "topic": "Healthcare",
            "source": "News Daily",
            "date": datetime.now().isoformat(),
            "party_stance": "Opposition"
        }
    ]
    return sample_articles


if __name__ == "__main__":
    # Example usage
    aggregator = NewsSentimentAggregator()
    aggregator.add_bulk_news(create_sample_news_data())
    
    sentiment = aggregator.get_news_sentiment_by_party()
    print("News Sentiment by Party:")
    print(json.dumps(sentiment, indent=2))
