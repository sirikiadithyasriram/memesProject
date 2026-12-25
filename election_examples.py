#!/usr/bin/env python3
"""
Election Outcome Prediction - Quick Start Examples
Demonstrates how to use the election prediction system
"""

import json
from datetime import datetime
from election_predictor import ElectionOutcomePredictor
from news_sentiment_aggregator import NewsSentimentAggregator


def example_1_basic_prediction():
    """Example 1: Get basic election prediction from meme data"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Election Outcome Prediction")
    print("="*60)
    
    predictor = ElectionOutcomePredictor()
    predictor.load_annotations()
    
    prediction = predictor.calculate_election_prediction()
    
    print(f"Likely Winner: {prediction['likely_winner']}")
    print(f"Winning Probability: {prediction['winning_probability']*100:.1f}%")
    print(f"Confidence Score: {prediction['confidence_score']*100:.1f}%")
    print(f"Prediction Score: {prediction['prediction_score']}")
    print(f"Sample Size: {prediction['sample_size']} memes analyzed")


def example_2_demographic_analysis():
    """Example 2: Analyze sentiment by demographic groups"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Demographic Sentiment Analysis")
    print("="*60)
    
    predictor = ElectionOutcomePredictor()
    predictor.load_annotations()
    
    demographic = predictor.get_demographic_impact()
    
    print("\nSentiment by Demographic Group:")
    for group, data in demographic.items():
        print(f"\n{group} (n={data['sample_count']}):")
        print(f"  Pro-Government Sentiment: {data['pro_government_sentiment_avg']:.3f}")
        print(f"  Opposition Sentiment: {data['opposition_sentiment_avg']:.3f}")
        print(f"  Likely Preference: {data['likely_preference']}")


def example_3_language_analysis():
    """Example 3: Compare Tamil and Malayalam sentiment"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Language-wise Sentiment Analysis")
    print("="*60)
    
    predictor = ElectionOutcomePredictor()
    predictor.load_annotations()
    
    language_pref = predictor.get_language_preference()
    
    print("\nSentiment Analysis by Language:")
    for lang, data in language_pref.items():
        print(f"\n{lang} (n={data['sample_count']} memes):")
        print(f"  Pro-Government Avg: {data['pro_government_avg']:.3f}")
        print(f"  Opposition Avg: {data['opposition_avg']:.3f}")


def example_4_topic_analysis():
    """Example 4: Analyze which topics are most discussed"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Topic Distribution Analysis")
    print("="*60)
    
    predictor = ElectionOutcomePredictor()
    predictor.load_annotations()
    
    topics = predictor.get_topic_distribution()
    
    print("\nTopics discussed in memes (count):")
    sorted_topics = sorted(topics.items(), key=lambda x: x[1], reverse=True)
    for topic, count in sorted_topics:
        print(f"  {topic}: {count} memes")


def example_5_full_report():
    """Example 5: Generate comprehensive analysis report"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Comprehensive Election Analysis Report")
    print("="*60)
    
    predictor = ElectionOutcomePredictor()
    report = predictor.generate_report()
    
    # Print summary
    pred = report['election_prediction']
    print(f"\n📊 PREDICTION SUMMARY")
    print(f"  Winner: {pred['likely_winner']}")
    print(f"  Probability: {pred['winning_probability']*100:.1f}%")
    print(f"  Confidence: {pred['confidence_score']*100:.1f}%")
    print(f"  Data Points: {pred['sample_size']}")
    
    # Show demographic leaders
    demo = report['demographic_analysis']
    print(f"\n👥 DEMOGRAPHIC BREAKDOWN")
    for group, data in demo.items():
        print(f"  {group}: {data['likely_preference']} ({data['sample_count']} memes)")
    
    # Show language breakdown
    lang = report['language_analysis']
    print(f"\n🗣️ LANGUAGE ANALYSIS")
    for language, data in lang.items():
        print(f"  {language}: {data['sample_count']} memes")
    
    # Show topics
    topics = report['topic_distribution']
    print(f"\n📌 TOP TOPICS")
    sorted_topics = sorted(topics.items(), key=lambda x: x[1], reverse=True)[:5]
    for topic, count in sorted_topics:
        print(f"  {topic}: {count}")


def example_6_add_news_data():
    """Example 6: Add news sentiment data and get combined prediction"""
    print("\n" + "="*60)
    print("EXAMPLE 6: News Sentiment Integration")
    print("="*60)
    
    # Initialize news aggregator
    aggregator = NewsSentimentAggregator()
    
    # Add sample news articles
    sample_news = [
        {
            "title": "Economic growth accelerates, government policies praised",
            "content": "Recent economic indicators show strong growth...",
            "sentiment": 0.8,
            "topic": "Economy",
            "source": "Economic Daily",
            "date": datetime.now().isoformat(),
            "party_stance": "Pro-Government"
        },
        {
            "title": "Healthcare crisis deepens, opposition demands action",
            "content": "Healthcare system faces funding challenges...",
            "sentiment": -0.7,
            "topic": "Healthcare",
            "source": "News Today",
            "date": datetime.now().isoformat(),
            "party_stance": "Opposition"
        },
        {
            "title": "Infrastructure project delayed, government blamed",
            "content": "Major infrastructure project faces new delays...",
            "sentiment": -0.6,
            "topic": "Infrastructure",
            "source": "Business News",
            "date": datetime.now().isoformat(),
            "party_stance": "Opposition"
        }
    ]
    
    print(f"\nAdding {len(sample_news)} news articles...")
    aggregator.add_bulk_news(sample_news)
    
    # Get news sentiment by party
    news_sentiment = aggregator.get_news_sentiment_by_party()
    print(f"\nNews Sentiment Analysis:")
    print(f"  Pro-Government: {news_sentiment['pro_government']['avg']:.3f} "
          f"({news_sentiment['pro_government']['count']} articles)")
    print(f"  Opposition: {news_sentiment['opposition']['avg']:.3f} "
          f"({news_sentiment['opposition']['count']} articles)")


def example_7_source_bias():
    """Example 7: Analyze news source bias"""
    print("\n" + "="*60)
    print("EXAMPLE 7: News Source Bias Analysis")
    print("="*60)
    
    aggregator = NewsSentimentAggregator()
    
    # Add some sample articles
    sample_news = [
        {
            "title": "Pro-govt article 1", "content": "...",
            "sentiment": 0.7, "topic": "Economy", "source": "Source A",
            "date": datetime.now().isoformat(), "party_stance": "Pro-Government"
        },
        {
            "title": "Pro-govt article 2", "content": "...",
            "sentiment": 0.6, "topic": "Governance", "source": "Source A",
            "date": datetime.now().isoformat(), "party_stance": "Pro-Government"
        },
        {
            "title": "Opposition article 1", "content": "...",
            "sentiment": -0.8, "topic": "Healthcare", "source": "Source B",
            "date": datetime.now().isoformat(), "party_stance": "Opposition"
        },
    ]
    
    aggregator.add_bulk_news(sample_news)
    
    bias = aggregator.get_source_bias()
    print("\nNews Source Bias:")
    for source, data in bias.items():
        print(f"\n{source}:")
        print(f"  Articles: {data['articles']}")
        print(f"  Avg Sentiment: {data['avg_sentiment']:.3f}")
        print(f"  Pro-Govt Ratio: {data['pro_govt_ratio']*100:.1f}%")


def example_8_sentiment_trend():
    """Example 8: Analyze sentiment trends over time"""
    print("\n" + "="*60)
    print("EXAMPLE 8: Sentiment Trend Analysis")
    print("="*60)
    
    aggregator = NewsSentimentAggregator()
    
    # Add articles with different dates (same day for demo)
    from datetime import timedelta
    
    news_articles = []
    for i in range(5):
        date = (datetime.now() - timedelta(days=i)).isoformat()
        news_articles.extend([
            {
                "title": f"Pro-govt article day {i}", "content": "...",
                "sentiment": 0.7 - (i*0.1), "topic": "Economy", "source": "News Source",
                "date": date, "party_stance": "Pro-Government"
            },
            {
                "title": f"Opposition article day {i}", "content": "...",
                "sentiment": -0.6 + (i*0.1), "topic": "Healthcare", "source": "News Source",
                "date": date, "party_stance": "Opposition"
            }
        ])
    
    aggregator.add_bulk_news(news_articles)
    
    trend = aggregator.get_recent_sentiment_trend(days=5)
    print("\nSentiment Trend (Last 5 Days):")
    for daily in trend:
        print(f"\n{daily['date']}:")
        print(f"  Pro-Government Avg: {daily['pro_government_avg']:.3f}")
        print(f"  Opposition Avg: {daily['opposition_avg']:.3f}")
        print(f"  Articles: {daily['article_count']}")


def example_9_combined_prediction():
    """Example 9: Get meme + news combined prediction"""
    print("\n" + "="*60)
    print("EXAMPLE 9: Combined Meme + News Prediction")
    print("="*60)
    
    # Get meme prediction
    predictor = ElectionOutcomePredictor()
    predictor.load_annotations()
    meme_prediction = predictor.calculate_election_prediction()
    
    # Add news sentiment
    aggregator = NewsSentimentAggregator()
    sample_news = [
        {
            "title": "Government scores economic win",
            "content": "...", "sentiment": 0.7, "topic": "Economy",
            "source": "Economic Times", "date": datetime.now().isoformat(),
            "party_stance": "Pro-Government"
        },
        {
            "title": "Opposition criticizes healthcare policy",
            "content": "...", "sentiment": -0.6, "topic": "Healthcare",
            "source": "News Daily", "date": datetime.now().isoformat(),
            "party_stance": "Opposition"
        }
    ]
    aggregator.add_bulk_news(sample_news)
    
    # Get combined report
    combined = aggregator.generate_combined_report(meme_prediction)
    
    print(f"\nCombined Analysis:")
    print(f"  Meme Prediction: {meme_prediction['likely_winner']} "
          f"({meme_prediction['winning_probability']*100:.1f}%)")
    adjusted = combined['adjusted_prediction']
    print(f"  News Adjusted: {adjusted['likely_winner']} "
          f"({adjusted['news_adjusted_probability']*100:.1f}%)")
    print(f"  News Impact: {adjusted['news_impact']:+.3f}")
    print(f"  Combined Confidence: {combined['combined_confidence']*100:.1f}%")


def main():
    """Run all examples"""
    print("\n" + "🗳️ "*30)
    print("ELECTION OUTCOME PREDICTION SYSTEM - QUICK START EXAMPLES")
    print("🗳️ "*30)
    
    try:
        example_1_basic_prediction()
        example_2_demographic_analysis()
        example_3_language_analysis()
        example_4_topic_analysis()
        example_5_full_report()
        example_6_add_news_data()
        example_7_source_bias()
        example_8_sentiment_trend()
        example_9_combined_prediction()
        
        print("\n" + "="*60)
        print("✅ All examples completed successfully!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
