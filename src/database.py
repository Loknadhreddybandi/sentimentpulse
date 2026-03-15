from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

DATABASE_URL = "sqlite:///data/sentimentpulse.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class ReviewResult(Base):
    __tablename__ = "review_results"

    id = Column(Integer, primary_key=True, index=True)
    review_text = Column(Text)
    rating = Column(Float, nullable=True)
    sentiment = Column(String(20))
    confidence = Column(Float)
    product_id = Column(String(100), nullable=True)
    processed_at = Column(DateTime, default=datetime.utcnow)
    latency_ms = Column(Float, nullable=True)

def init_db():
    Base.metadata.create_all(bind=engine)
    print("Database initialized: data/sentimentpulse.db")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()