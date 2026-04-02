import uuid
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy.orm import Session
from database import engine, get_db, Base
from models import LogRecord

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException, UploadFile, File, Query, Depends
from fastapi.middleware.cors import CORSMiddleware

from sklearn.preprocessing import normalize
from preprocessing.preprocess import load_and_preprocess, preprocess, parse_line, mask_message
from clust_model.clustering import (
    vectorize, cluster, build_cluster_info,
    compute_anomaly_threshold, evaluate, predict,
    save_model, load_model,
)
from schemas import (
    PredictRequest, PredictResponse, BatchPredictRequest,
    ClusterResponse, ModelInfoResponse, TrainResponse,
    LogRequestRecord,
)

MODEL_DIR = Path("model")
DATA_DIR = Path("data")



class AppState:

    def __init__(self):
        self.vectorizer = None
        self.labels = None
        self.cluster_info = None
        self.metrics = None

    @property
    def is_loaded(self) -> bool:
        return self.vectorizer is not None and self.cluster_info is not None

    def load(self):
        if MODEL_DIR.exists() and (MODEL_DIR / "vectorizer.joblib").exists():
            self.vectorizer, self.labels, self.cluster_info, self.metrics = load_model(MODEL_DIR)

    def save(self):
        save_model(MODEL_DIR, self.vectorizer, self.labels, self.cluster_info, self.metrics)


state = AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    state.load()
    if state.is_loaded:
        print(f"Модель загружена: {len(state.cluster_info)} кластеров")
    else:
        print("Модель не найдена — используйте POST /train для обучения")
    yield


def require_model():
    if not state.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Модель не обучена. Отправьте POST /train с файлом логов.",
        )


def preprocess_raw_log(raw_log: str) -> str:
    parsed = parse_line(raw_log)
    if parsed:
        return preprocess(parsed)
    return mask_message(raw_log)


app = FastAPI(
    title="Log Clustering Service",
    description="Сервис кластеризации логов для аналитиков SOC. "
                "Автоматически группирует события, уменьшает шум и выявляет аномалии.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", include_in_schema=False)
def root():
    return FileResponse("static/index.html")

@app.post("/predict", response_model=PredictResponse,
          summary="Классифицировать лог",
          description="Принимает сырую строку лога, предобрабатывает её (парсинг, маскировка переменных) "
                      "и определяет ближайший кластер. Если расстояние до ближайшего центроида превышает "
                      "порог — помечает как аномалию. Результат сохраняется в БД.")
def predict_event(request: PredictRequest, db: Session = Depends(get_db), _=Depends(require_model)):
    preprocessed = preprocess_raw_log(request.raw_log)
    result = predict(preprocessed, state.vectorizer, state.cluster_info)

    record = LogRecord(
        raw_log=request.raw_log,
        preprocessed=preprocessed,
        cluster_id=result["cluster_id"],
        distance=result["distance"],
        is_anomaly=result["is_anomaly"],
    )
    db.add(record)
    db.commit()

    return PredictResponse(preprocessed=preprocessed, **result)


@app.post("/predict/batch", response_model=list[PredictResponse],
          summary="Классифицировать пакет логов",
          description="Принимает список строк логов и возвращает результат кластеризации для каждой.")
def predict_batch(request: BatchPredictRequest, db: Session = Depends(get_db), _=Depends(require_model)):
    results = []
    for raw_log in request.raw_logs:
        preprocessed = preprocess_raw_log(raw_log)
        result = predict(preprocessed, state.vectorizer, state.cluster_info)
        record = LogRecord(
            raw_log=raw_log,
            preprocessed=preprocessed,
            cluster_id=result["cluster_id"],
            distance=result["distance"],
            is_anomaly=result["is_anomaly"],
        )
        db.add(record)
        results.append(PredictResponse(preprocessed=preprocessed, **result))
    db.commit()
    return results


@app.get("/clusters", response_model=list[ClusterResponse],
         summary="Список кластеров",
         description="Возвращает все кластеры с их размером, ключевыми термами и примерами логов. "
                     "Можно фильтровать по минимальному размеру кластера.")
def get_clusters(
    min_size: int = Query(0, ge=0, description="Минимальный размер кластера для фильтрации"),
    _=Depends(require_model),
):
    clusters = []
    for cluster_id, info in state.cluster_info.items():
        if isinstance(cluster_id, str) or cluster_id == -1:
            continue
        if info["size"] < min_size:
            continue
        clusters.append(ClusterResponse(
            cluster_id=cluster_id,
            size=info["size"],
            description=info["description"],
            top_terms=info["top_terms"],
            examples=info["examples"][:3],
        ))
    clusters.sort(key=lambda c: c.size, reverse=True)
    return clusters


@app.get("/clusters/{cluster_id}", response_model=ClusterResponse,
         summary="Информация о кластере",
         description="Возвращает детальную информацию о конкретном кластере: размер, топ-термы и примеры логов.")
def get_cluster(cluster_id: int, _=Depends(require_model)):
    if cluster_id not in state.cluster_info:
        raise HTTPException(status_code=404, detail=f"Кластер {cluster_id} не найден")

    info = state.cluster_info[cluster_id]
    return ClusterResponse(
        cluster_id=cluster_id,
        size=info["size"],
        top_terms=info["top_terms"],
        examples=info["examples"][:3],
    )


@app.get("/model/info", response_model=ModelInfoResponse,
         summary="Состояние модели",
         description="Возвращает метрики обученной модели: количество кластеров, аномалий, "
                     "silhouette score и порог аномалий. Если модель не обучена — возвращает нули.")
def get_model_info():
    if not state.is_loaded:
        return ModelInfoResponse(
            n_clusters=0, n_anomalies=0, total_samples=0, model_loaded=False,
        )
    return ModelInfoResponse(
        model_loaded=True,
        **(state.metrics or {"n_clusters": 0, "n_anomalies": 0, "total_samples": 0}),
    )

@app.get("/history", response_model=list[LogRequestRecord],
         summary="История запросов",
         description="Возвращает историю всех обработанных логов с результатами кластеризации. "
                     "Можно фильтровать только аномалии и ограничивать количество записей.")
def get_history(
    limit: int = Query(50, ge=1, le=500, description="Максимальное количество записей"),
    anomalies_only: bool = Query(False, description="Показать только аномалии"),
    db: Session = Depends(get_db),
):
    query = db.query(LogRecord)
    if anomalies_only:
        query = query.filter(LogRecord.is_anomaly == True)
    return query.order_by(LogRecord.created_at.desc()).limit(limit).all()


@app.post("/train", response_model=TrainResponse,
          summary="Обучить модель",
          description="Загружает файл логов (syslog-формат), выполняет предобработку, "
                      "TF-IDF векторизацию и HDBSCAN кластеризацию. Возвращает метрики качества. "
                      "Обученная модель сохраняется и используется для последующих предсказаний.")
def train_model(
    file: UploadFile = File(..., description="Файл логов в формате syslog"),
    min_cluster_size: int = Query(5, ge=2, description="Минимальный размер кластера для HDBSCAN"),
    min_samples: int = Query(2, ge=1, description="Минимальное количество соседей для HDBSCAN"),
):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename).suffix if file.filename else ".log"
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    filepath = DATA_DIR / safe_name

    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        parsed_logs, texts = load_and_preprocess(str(filepath))

        if len(texts) < min_cluster_size:
            raise HTTPException(
                status_code=400,
                detail=f"Слишком мало строк ({len(texts)}). Нужно минимум {min_cluster_size}.",
            )

        matrix, vectorizer_new = vectorize(texts)
        dense = normalize(matrix, norm='l2').toarray()   
        labels_new, clusterer_new = cluster(dense, min_cluster_size, min_samples)
        info_new = build_cluster_info(texts, labels_new, dense, vectorizer_new)
        metrics_new = evaluate(dense, labels_new)

        threshold = compute_anomaly_threshold(dense, labels_new, info_new)
        info_new["_anomaly_threshold"] = threshold
        metrics_new["anomaly_threshold"] = threshold

        state.vectorizer = vectorizer_new
        state.labels = labels_new
        state.cluster_info = info_new
        state.metrics = metrics_new
        state.save()

        return TrainResponse(**metrics_new)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обучения: {str(e)}")
    finally:
        filepath.unlink(missing_ok=True)


@app.get("/health",
         summary="Проверка состояния сервиса",
         description="Возвращает статус сервиса и информацию о том, загружена ли модель.")
def health():
    return {"status": "ok", "model_loaded": state.is_loaded}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)