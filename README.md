# SentimentPulse — Real-Time Review Analytics Pipeline

Real-time sentiment classification on 669K Amazon product reviews using DistilBERT, FastAPI, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![DistilBERT](https://img.shields.io/badge/Model-DistilBERT-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

## Metrics
- **94% precision** on positive sentiment classification
- **0.89 F1-score** on positive class
- **99ms** avg batch inference latency (batch=32)
- **10,000** reviews processed from 669K dataset

## Architecture
```
Amazon Reviews 2023 (669K) — McAuley Lab, UC San Diego
        ↓
load_data.py — downloads via HuggingFace, weak supervision labels
        ↓
producer.py — streams reviews into Python Queue
        ↓
consumer.py — DistilBERT batch inference (batch=32)
        ↓
database.py — SQLite + SQLAlchemy ORM
        ↓
app.py (FastAPI REST API) + ui.py (Streamlit dashboard)
```

## Stack
Python · DistilBERT · HuggingFace Transformers · FastAPI · SQLite · SQLAlchemy · Streamlit · Plotly

## Run
```bash
git clone https://github.com/Loknadhreddybandi/sentimentpulse
cd sentimentpulse
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
python scripts/load_data.py
python pipeline.py
uvicorn app:app --port 8000
streamlit run ui.py
```

## API Endpoints
- `GET /health` — health check
- `POST /predict` — classify single review
- `GET /analytics/summary` — metrics and sentiment distribution
- `GET /analytics/recent` — last 50 processed reviews

## Dataset
Amazon Reviews 2023, All Beauty category — McAuley Lab, UC San Diego.
Accessed via HuggingFace datasets library. Labels derived via weak supervision from star ratings.

