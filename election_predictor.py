"""
Election Outcome Prediction Module
Analyzes political meme sentiment and stance to predict election outcomes
Supports Tamil and Malayalam memes with multi-dimensional political sentiment analysis
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
from datetime import datetime
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElectionOutcomePredictor:
    """
    Predicts election outcomes based on:
    1. Political stance in memes (Pro-Government vs Opposition)
    2. Sentiment polarity (Positive, Negative, Neutral)
    3. Topic relevance (Election-related memes)
    4. Demographic distribution
    5. Trend over time
    """

    def __init__(self, annotations_dir: Path = None):
        self.annotations_dir = annotations_dir or Path("data/annotations")
        self.meme_data = {}
        self.sentiment_scores = defaultdict(lambda: Counter())
        self.stance_scores = defaultdict(lambda: Counter())
        self.topic_scores = defaultdict(lambda: Counter())
        self.demographic_scores = defaultdict(lambda: Counter())
        
    def load_annotations(self, json_files: List[str] = None):
        """Load meme annotations from JSON files"""
        if json_files is None:
            json_files = ["train.json", "val.json", "test.json"]
        
        for filename in json_files:
            filepath = self.annotations_dir / filename
            if filepath.exists():
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            self.meme_data[item.get("id")] = item
                    logger.info(f"Loaded {len(data)} items from {filename}")
    
    def aggregate_sentiment_by_party(self) -> Dict[str, Dict]:
        """
        Aggregate sentiment and stance scores by political affiliation
        Returns breakdown of pro-government vs opposition sentiment
        """
        pro_govt = {
            "positive": 0, "negative": 0, "neutral": 0,
            "count": 0, "avg_sentiment_score": 0.0
        }
        opposition = {
            "positive": 0, "negative": 0, "neutral": 0,
            "count": 0, "avg_sentiment_score": 0.0
        }
        neutral_stance = {
            "positive": 0, "negative": 0, "neutral": 0,
            "count": 0, "avg_sentiment_score": 0.0
        }
        
        sentiment_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
        
        for meme_id, meme in self.meme_data.items():
            labels = meme.get("labels", {})
            stance = labels.get("stance", "Neutral")
            sentiment = labels.get("sentiment", "Neutral")
            
            sentiment_value = sentiment_map.get(sentiment, 0)
            
            if stance == "Pro-Government":
                pro_govt["count"] += 1
                pro_govt[sentiment.lower()] += 1
                pro_govt["avg_sentiment_score"] += sentiment_value
            elif stance == "Opposition":
                opposition["count"] += 1
                opposition[sentiment.lower()] += 1
                opposition["avg_sentiment_score"] += sentiment_value
            else:
                neutral_stance["count"] += 1
                neutral_stance[sentiment.lower()] += 1
                neutral_stance["avg_sentiment_score"] += sentiment_value
        
        # Normalize average scores
        for category in [pro_govt, opposition, neutral_stance]:
            if category["count"] > 0:
                category["avg_sentiment_score"] /= category["count"]
        
        return {
            "pro_government": pro_govt,
            "opposition": opposition,
            "neutral": neutral_stance
        }
    
    def calculate_election_prediction(self) -> Dict:
        """
        Calculate election outcome prediction based on sentiment aggregation
        Returns probability distribution and confidence scores
        """
        aggregated = self.aggregate_sentiment_by_party()
        pro_govt = aggregated["pro_government"]
        opposition = aggregated["opposition"]
        
        # Calculate net sentiment advantage
        pro_govt_positive_ratio = (pro_govt["positive"] / pro_govt["count"]) if pro_govt["count"] > 0 else 0
        opposition_positive_ratio = (opposition["positive"] / opposition["count"]) if opposition["count"] > 0 else 0
        
        # Calculate stance polarization
        total_memes = pro_govt["count"] + opposition["count"]
        if total_memes > 0:
            pro_govt_fraction = pro_govt["count"] / total_memes
            opposition_fraction = opposition["count"] / total_memes
        else:
            pro_govt_fraction = opposition_fraction = 0.5
        
        # Weighted prediction score (-1 to +1, where +1 is strong opposition, -1 is strong pro-govt)
        sentiment_advantage = (opposition_positive_ratio - pro_govt_positive_ratio)
        stance_advantage = opposition_fraction - pro_govt_fraction
        
        # Combined election prediction score
        prediction_score = (0.6 * sentiment_advantage + 0.4 * stance_advantage)
        
        # Confidence based on data volume
        total_data_points = total_memes + aggregated["neutral"]["count"]
        confidence = min(1.0, total_data_points / 100.0)  # Max confidence at 100+ memes
        
        # Determine likely winner
        if prediction_score > 0.3:
            likely_winner = "Opposition"
            winning_probability = min(0.95, 0.5 + (prediction_score / 2))
        elif prediction_score < -0.3:
            likely_winner = "Pro-Government"
            winning_probability = min(0.95, 0.5 - (prediction_score / 2))
        else:
            likely_winner = "Too Close to Call"
            winning_probability = 0.5
        
        return {
            "likely_winner": likely_winner,
            "winning_probability": round(winning_probability, 3),
            "confidence_score": round(confidence, 3),
            "prediction_score": round(prediction_score, 3),
            "aggregated_sentiment": aggregated,
            "sample_size": total_data_points,
            "analysis_timestamp": datetime.now().isoformat()
        }
    
    def get_topic_distribution(self) -> Dict[str, int]:
        """Analyze distribution of topics in meme dataset"""
        topic_dist = Counter()
        for meme in self.meme_data.values():
            topic = meme.get("labels", {}).get("topic", "Unknown")
            topic_dist[topic] += 1
        return dict(topic_dist)
    
    def get_demographic_impact(self) -> Dict[str, Dict]:
        """
        Analyze how sentiment varies across demographic groups
        Shows which demographic segments favor which party
        """
        demographic_impact = defaultdict(lambda: {
            "pro_govt_sentiment": 0,
            "opposition_sentiment": 0,
            "count": 0
        })
        
        sentiment_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
        
        for meme in self.meme_data.values():
            labels = meme.get("labels", {})
            demographic = labels.get("demographic", "Unknown")
            stance = labels.get("stance", "Neutral")
            sentiment = labels.get("sentiment", "Neutral")
            sentiment_value = sentiment_map.get(sentiment, 0)
            
            if stance == "Pro-Government":
                demographic_impact[demographic]["pro_govt_sentiment"] += sentiment_value
            else:
                demographic_impact[demographic]["opposition_sentiment"] += sentiment_value
            
            demographic_impact[demographic]["count"] += 1
        
        # Normalize and compute dominance
        result = {}
        for demo, scores in demographic_impact.items():
            count = scores["count"]
            if count > 0:
                pro_avg = scores["pro_govt_sentiment"] / count
                opp_avg = scores["opposition_sentiment"] / count
                result[demo] = {
                    "pro_government_sentiment_avg": round(pro_avg, 3),
                    "opposition_sentiment_avg": round(opp_avg, 3),
                    "likely_preference": "Pro-Government" if pro_avg > opp_avg else "Opposition",
                    "sample_count": count
                }
        
        return result
    
    def get_language_preference(self) -> Dict[str, Dict]:
        """Analyze sentiment differences between Tamil and Malayalam"""
        language_stats = {}
        sentiment_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
        
        for lang in ["tamil", "malayalam"]:
            lang_memes = [m for m in self.meme_data.values() 
                          if m.get("language", "").lower() == lang]
            
            if not lang_memes:
                continue
            
            pro_govt_sentiment = sum(sentiment_map.get(
                m.get("labels", {}).get("sentiment"), 0)
                for m in lang_memes if m.get("labels", {}).get("stance") == "Pro-Government")
            opp_sentiment = sum(sentiment_map.get(
                m.get("labels", {}).get("sentiment"), 0)
                for m in lang_memes if m.get("labels", {}).get("stance") == "Opposition")
            
            pro_govt_count = len([m for m in lang_memes if m.get("labels", {}).get("stance") == "Pro-Government"])
            opp_count = len([m for m in lang_memes if m.get("labels", {}).get("stance") == "Opposition"])
            
            language_stats[lang.title()] = {
                "pro_government_avg": round(pro_govt_sentiment / pro_govt_count if pro_govt_count > 0 else 0, 3),
                "opposition_avg": round(opp_sentiment / opp_count if opp_count > 0 else 0, 3),
                "sample_count": len(lang_memes)
            }
        
        return language_stats
    
    def generate_report(self) -> Dict:
        """Generate comprehensive election prediction report"""
        logger.info("Loading annotations...")
        self.load_annotations()
        
        logger.info("Calculating election prediction...")
        prediction = self.calculate_election_prediction()
        
        logger.info("Analyzing demographic impact...")
        demographic = self.get_demographic_impact()
        
        logger.info("Analyzing language preferences...")
        language = self.get_language_preference()
        
        logger.info("Analyzing topic distribution...")
        topics = self.get_topic_distribution()
        
        report = {
            "election_prediction": prediction,
            "demographic_analysis": demographic,
            "language_analysis": language,
            "topic_distribution": topics,
            "report_generated_at": datetime.now().isoformat()
        }
        
        return report


if __name__ == "__main__":
    # Example usage
    predictor = ElectionOutcomePredictor()
    report = predictor.generate_report()
    print(json.dumps(report, indent=2, ensure_ascii=False))
