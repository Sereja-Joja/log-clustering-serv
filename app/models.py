from datetime import datetime, timezone

from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text

from database import Base


class LogRecord(Base):
    __tablename__ = "log_requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    raw_log = Column(Text, nullable=False)
    preprocessed = Column(Text, nullable=False)
    cluster_id = Column(Integer, nullable=False)
    distance = Column(Float, nullable=False)
    is_anomaly = Column(Boolean, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))