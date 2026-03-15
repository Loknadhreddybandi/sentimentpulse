import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import threading
from src.model import SentimentModel
from src.database import init_db, SessionLocal, ReviewResult

def consume(q, stop_event=None):
    print("Consumer: initializing database...")
    init_db()

    print("Consumer: loading DistilBERT model...")
    model = SentimentModel()
    print("Consumer: ready, waiting for reviews...")

    count = 0
    start = time.time()
    batch = []

    while True:
        if stop_event and stop_event.is_set() and q.empty():
            break

        try:
            message = q.get(timeout=2)
            batch.append(message)

            if len(batch) >= 32 or (q.empty() and batch):
                texts = [m["text"] for m in batch if m["text"]]
                if not texts:
                    batch = []
                    continue

                predictions = model.predict_batch(texts)

                db = SessionLocal()
                try:
                    for msg, pred in zip(batch, predictions):
                        result = ReviewResult(
                            review_text=msg["text"][:500],
                            rating=float(msg["rating"]) if msg["rating"] and msg["rating"] != "nan" else None,
                            sentiment=pred["sentiment"],
                            confidence=pred["confidence"],
                            product_id=msg.get("product_id", "unknown"),
                            latency_ms=pred["latency_ms"]
                        )
                        db.add(result)
                    db.commit()
                    count += len(batch)

                    if count % 200 == 0:
                        elapsed = time.time() - start
                        rate = count / elapsed
                        print(f"Consumer: processed {count} | {rate:.0f}/sec | last: {predictions[-1]['sentiment']}")
                finally:
                    db.close()

                batch = []

        except Exception:
            if batch:
                continue

    print(f"Consumer done: {count} reviews processed")