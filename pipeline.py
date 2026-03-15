import sys, os
sys.path.append(os.path.abspath(__file__))

import queue
import threading
import time
from src.producer import produce
from src.consumer import consume
from src.database import init_db

def run_pipeline(max_reviews=2000):
    print("=" * 50)
    print("SentimentPulse Pipeline Starting")
    print("=" * 50)

    init_db()

    q = queue.Queue(maxsize=500)
    stop_event = threading.Event()

    consumer_thread = threading.Thread(
        target=consume,
        args=(q, stop_event),
        daemon=True
    )

    producer_thread = threading.Thread(
        target=produce,
        args=(q, 0.005, max_reviews)
    )

    print("Starting consumer thread...")
    consumer_thread.start()
    time.sleep(2)

    print("Starting producer thread...")
    producer_thread.start()

    producer_thread.join()
    print("Producer finished. Waiting for consumer to drain queue...")

    stop_event.set()
    consumer_thread.join(timeout=60)

    print("\nPipeline complete!")

    from src.database import SessionLocal
    from sqlalchemy import func
    from src.database import ReviewResult

    db = SessionLocal()
    total = db.query(func.count(ReviewResult.id)).scalar()
    from sqlalchemy import case
    pos = db.query(func.count(ReviewResult.id)).filter(ReviewResult.sentiment == "positive").scalar()
    neg = db.query(func.count(ReviewResult.id)).filter(ReviewResult.sentiment == "negative").scalar()
    neu = db.query(func.count(ReviewResult.id)).filter(ReviewResult.sentiment == "neutral").scalar()
    avg_lat = db.query(func.avg(ReviewResult.latency_ms)).scalar()
    db.close()

    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Total processed:  {total:,}")
    print(f"Positive:         {pos:,} ({pos/total*100:.1f}%)")
    print(f"Negative:         {neg:,} ({neg/total*100:.1f}%)")
    print(f"Neutral:          {neu:,} ({neu/total*100:.1f}%)")
    print(f"Avg latency:      {avg_lat:.2f}ms")
    print("=" * 50)
    print("Data saved to: data/sentimentpulse.db")

if __name__ == "__main__":
    run_pipeline(max_reviews=10000)