from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from src.database import init_db, get_db, ReviewResult
from src.model import SentimentModel
from src.utils import compute_metrics
import pandas as pd
import time

app = FastAPI(title="SentimentPulse API", version="1.0.0")
model = None

@app.on_event("startup")
def startup():
    global model
    init_db()
    model = SentimentModel()
    print("API ready")

@app.get("/health")
def health():
    return {"status": "ok", "service": "SentimentPulse"}

@app.post("/predict")
def predict(payload: dict):
    text = payload.get("text", "")
    if not text:
        return {"error": "text required"}
    start = time.time()
    result = model.predict(text)
    result["latency_ms"] = round((time.time() - start) * 1000, 2)
    return result

@app.get("/analytics/summary")
def summary(db: Session = Depends(get_db)):
    total = db.query(func.count(ReviewResult.id)).scalar()
    if total == 0:
        return {"message": "No data yet. Run producer + consumer first."}

    rows = db.query(ReviewResult).all()
    df = pd.DataFrame([{
        "sentiment": r.sentiment,
        "confidence": r.confidence,
        "latency_ms": r.latency_ms,
        "rating": r.rating
    } for r in rows])

    metrics = compute_metrics(df)
    metrics["total_in_db"] = total
    return metrics

@app.get("/analytics/recent")
def recent(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(ReviewResult)\
             .order_by(desc(ReviewResult.processed_at))\
             .limit(limit).all()
    return [{
        "id": r.id,
        "sentiment": r.sentiment,
        "confidence": r.confidence,
        "rating": r.rating,
        "latency_ms": r.latency_ms,
        "processed_at": str(r.processed_at),
        "text_preview": r.review_text[:100] if r.review_text else ""
    } for r in rows]

@app.get("/analytics/trend")
def trend(db: Session = Depends(get_db)):
    rows = db.query(ReviewResult)\
             .order_by(ReviewResult.processed_at).all()
    if not rows:
        return []
    result = []
    for i, r in enumerate(rows):
        result.append({
            "index": i,
            "sentiment": r.sentiment,
            "confidence": r.confidence,
            "processed_at": str(r.processed_at)
        })
    return result