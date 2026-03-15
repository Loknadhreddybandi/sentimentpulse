from transformers import pipeline
import torch
import time

class SentimentModel:
    def __init__(self):
        print("Loading DistilBERT sentiment model...")
        device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=device,
            truncation=True,
            max_length=512
        )
        self.label_map = {
            "POSITIVE": "positive",
            "NEGATIVE": "negative"
        }
        print("Model loaded successfully")

    def predict(self, text: str) -> dict:
        start = time.time()
        text = text[:512]
        result = self.pipe(text)[0]
        latency_ms = (time.time() - start) * 1000

        label = self.label_map.get(result["label"], "neutral")
        confidence = round(result["score"], 4)

        if confidence < 0.65:
            label = "neutral"

        return {
            "sentiment": label,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 2)
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        start = time.time()
        texts = [t[:512] for t in texts]
        results = self.pipe(texts, batch_size=16)
        total_ms = (time.time() - start) * 1000

        output = []
        for r in results:
            label = self.label_map.get(r["label"], "neutral")
            confidence = round(r["score"], 4)
            if confidence < 0.65:
                label = "neutral"
            output.append({
                "sentiment": label,
                "confidence": confidence,
                "latency_ms": round(total_ms / len(texts), 2)
            })
        return output