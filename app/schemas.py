
#Pydantic-схемы для валидации запросов и ответов API.

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    raw_log: str = Field(..., description="Строка лога")


class PredictResponse(BaseModel):
    cluster_id: int
    distance: float
    is_anomaly: bool
    description: str
    cluster_size: int
    preprocessed: str
    top_terms: list[str] = []


class BatchPredictRequest(BaseModel):
    raw_logs: list[str] = Field(..., description="Список строк логов")


class ClusterResponse(BaseModel):
    cluster_id: int
    size: int
    description: str = ""
    top_terms: list[str]
    examples: list[str]


class ModelInfoResponse(BaseModel):
    n_clusters: int
    n_anomalies: int
    total_samples: int
    silhouette_score: Optional[float] = None
    anomaly_threshold: Optional[float] = None
    model_loaded: bool


class TrainResponse(BaseModel):
    n_clusters: int
    n_anomalies: int
    total_samples: int
    silhouette_score: Optional[float] = None
    anomaly_threshold: float


class LogRequestRecord(BaseModel):
    id: int
    raw_log: str
    preprocessed: str
    cluster_id: int
    distance: float
    is_anomaly: bool
    created_at: datetime

    class Config:
        from_attributes = True