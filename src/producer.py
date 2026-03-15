import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import threading
from src.utils import load_reviews, clean_text

review_queue = None

def set_queue(q):
    global review_queue
    review_queue = q

def produce(q, delay: float = 0.01, max_reviews: int = 5000):
    df = load_reviews(n=max_reviews)
    print(f"Producer: streaming {len(df)} reviews into pipeline...")

    count = 0
    start = time.time()

    for _, row in df.iterrows():
        message = {
            "review_id": str(count),
            "text": clean_text(str(row.get("combined_text", ""))),
            "rating": str(row.get("rating", "")),
            "product_id": str(row.get("asin", "unknown")),
            "timestamp": str(time.time())
        }
        q.put(message)
        count += 1

        if count % 200 == 0:
            elapsed = time.time() - start
            rate = count / elapsed
            print(f"Producer: queued {count} reviews | {rate:.0f}/sec")

        time.sleep(delay)

    print(f"Producer done: {count} reviews streamed in {time.time()-start:.1f}s")