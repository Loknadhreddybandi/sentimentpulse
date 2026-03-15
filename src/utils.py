import pandas as pd
import os
import re
from datetime import datetime

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^\w\s\.\,\!\?\-\']', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_reviews(path="data/reviews.csv", n=5000) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run scripts/load_data.py first")
    df = pd.read_csv(path)
    df = df.dropna(subset=["combined_text"]).reset_index(drop=True)
    df["combined_text"] = df["combined_text"].apply(clean_text)
    df = df[df["combined_text"].str.len() > 10]
    print(f"Loaded {len(df)} reviews from {path}")
    return df.head(n)

def compute_metrics(df: pd.DataFrame) -> dict:
    total = len(df)
    dist = df["sentiment"].value_counts().to_dict()
    avg_confidence = round(df["confidence"].mean(), 4)
    avg_latency = round(df["latency_ms"].mean(), 2)

    return {
        "total_processed": total,
        "sentiment_distribution": dist,
        "avg_confidence": avg_confidence,
        "avg_latency_ms": avg_latency,
        "positive_pct": round(dist.get("positive", 0) / total * 100, 1),
        "negative_pct": round(dist.get("negative", 0) / total * 100, 1),
        "neutral_pct": round(dist.get("neutral", 0) / total * 100, 1),
    }

def get_timestamp():
    return datetime.utcnow().isoformat()