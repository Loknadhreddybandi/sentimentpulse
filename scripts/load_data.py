import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset
import pandas as pd
import json

def download_and_save():
    print("Downloading Amazon reviews from Hugging Face...")
    

    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw_review_All_Beauty",
        split="full",
        trust_remote_code=True
    )

    print(f"Downloaded {len(ds)} reviews")

    df = pd.DataFrame({
        "text": ds["text"],
        "rating": ds["rating"],
        "title": ds["title"] if "title" in ds.column_names else [""] * len(ds),
        "asin": ds["asin"] if "asin" in ds.column_names else [""] * len(ds),
    })

    df = df[df["text"].str.len() > 10].reset_index(drop=True)

    def rating_to_sentiment(r):
        if r >= 4:
            return "positive"
        elif r == 3:
            return "neutral"
        else:
            return "negative"

    df["sentiment_label"] = df["rating"].apply(rating_to_sentiment)
    df["combined_text"] = df["title"] + " " + df["text"]
    df["combined_text"] = df["combined_text"].str.strip()

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/reviews.csv", index=False)

    print(f"\nSaved {len(df)} reviews to data/reviews.csv")
    print(f"\nSentiment distribution:")
    print(df["sentiment_label"].value_counts())
    print(f"\nSample review:")
    print(df.iloc[0][["text", "rating", "sentiment_label"]])
    return df

if __name__ == "__main__":
    download_and_save()