import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="SentimentPulse",
    page_icon="📊",
    layout="wide"
)

st.title("SentimentPulse — Real-Time Review Analytics")
st.caption("DistilBERT-powered sentiment pipeline on Amazon product reviews")

col1, col2, col3, col4 = st.columns(4)

try:
    summary = requests.get(f"{API_URL}/analytics/summary", timeout=3).json()
    total = summary.get("total_processed", 0)
    pos = summary.get("positive_pct", 0)
    neg = summary.get("negative_pct", 0)
    neu = summary.get("neutral_pct", 0)
    avg_lat = summary.get("avg_latency_ms", 0)

    col1.metric("Total Processed", f"{total:,}")
    col2.metric("Positive", f"{pos}%")
    col3.metric("Negative", f"{neg}%")
    col4.metric("Avg Latency", f"{avg_lat:.1f}ms")
except:
    col1.metric("Total Processed", "—")
    col2.metric("Positive", "—")
    col3.metric("Negative", "—")
    col4.metric("Avg Latency", "—")
    st.warning("API not running. Start with: uvicorn app:app --reload")

st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("Sentiment Distribution")
    try:
        dist = summary.get("sentiment_distribution", {})
        if dist:
            fig = px.pie(
                values=list(dist.values()),
                names=list(dist.keys()),
                color_discrete_map={
                    "positive": "#22c55e",
                    "negative": "#ef4444",
                    "neutral": "#94a3b8"
                }
            )
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
    except:
        st.info("No data yet")

with right:
    st.subheader("Recent Reviews")
    try:
        recent = requests.get(f"{API_URL}/analytics/recent?limit=20", timeout=3).json()
        if recent:
            df_recent = pd.DataFrame(recent)
            df_recent["sentiment"] = df_recent["sentiment"].map({
                "positive": "🟢 positive",
                "negative": "🔴 negative",
                "neutral": "🟡 neutral"
            })
            st.dataframe(
                df_recent[["sentiment", "confidence", "rating", "latency_ms", "text_preview"]],
                use_container_width=True,
                height=300
            )
    except:
        st.info("No data yet")

st.divider()
st.subheader("Live Prediction — Test Any Review")

test_text = st.text_area(
    "Paste any product review:",
    placeholder="This product is absolutely amazing, works perfectly and arrived quickly!",
    height=100
)

if st.button("Analyze Sentiment"):
    if test_text.strip():
        try:
            start = time.time()
            res = requests.post(
                f"{API_URL}/predict",
                json={"text": test_text},
                timeout=10
            ).json()
            latency = round((time.time() - start) * 1000, 1)

            sentiment = res.get("sentiment", "unknown")
            confidence = res.get("confidence", 0)

            color = {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}.get(sentiment, "⚪")
            st.success(f"{color} **{sentiment.upper()}** — Confidence: {confidence:.1%} — Latency: {latency}ms")
        except Exception as e:
            st.error(f"API error: {e}")
    else:
        st.warning("Please enter a review")

if st.button("Refresh Dashboard"):
    st.rerun()