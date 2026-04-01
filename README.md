# Log Clustering Service

Сервис автоматической кластеризации логов для аналитиков SOC (Security Operations Center).

Аналитики тратят много времени на ручную группировку однотипных событий. Этот сервис автоматически группирует (кластеризует) лог-записи, чтобы уменьшить шум, ускорить анализ и выявлять аномалии.

## Архитектура

```
app/
├── main.py                  # FastAPI-сервис, эндпоинты, логика приложения
├── schemas.py               # Pydantic-схемы для валидации запросов/ответов
├── database.py              # Подключение к SQLite через SQLAlchemy
├── models.py                # ORM-модель таблицы log_requests
├── preprocessing/
│   └── preprocess.py        # Парсинг syslog, маскировка переменных частей
└── clust_model/
    └── clustering.py        # TF-IDF векторизация, HDBSCAN кластеризация, предсказание
data/
    └── Linux_2k.log         # Датасет из LogHub (2000 записей Linux syslog)
```

**Пайплайн обработки:**

Сырой лог → парсинг syslog (regex) → маскировка переменных (IP, пути, числа, hex) → TF-IDF векторизация → HDBSCAN кластеризация → присвоение кластера или пометка как аномалия.

## Выбор технологий

**HDBSCAN** — алгоритм кластеризации на основе плотности. Не требует задавать количество кластеров заранее (в отличие от KMeans), автоматически выделяет аномалии (шум) как точки, не принадлежащие ни одному кластеру. Это критично для логов, где количество типов событий заранее неизвестно.

**TF-IDF с биграммами** — преобразует текст логов в числовые векторы. Биграммы (ngram_range=(1,2)) позволяют учитывать словосочетания, а sublinear_tf сглаживает влияние частых термов. L2-нормализация + евклидова метрика в HDBSCAN математически эквивалентна косинусному расстоянию.

**Маскировка переменных** — перед векторизацией из сообщений удаляются IP-адреса, MAC-адреса, числа, hex-значения, пути файлов и имена пользователей. Они заменяются на токен `<*>`. Это позволяет группировать одинаковые по смыслу события, отличающиеся только параметрами (например, `Failed password for root from 10.0.0.1` и `Failed password for root from 192.168.1.5` попадут в один кластер).

**FastAPI** — асинхронный веб-фреймворк с автоматической генерацией OpenAPI-документации, встроенной валидацией через Pydantic и dependency injection.

**SQLite + SQLAlchemy** — лёгкая SQL-база для хранения истории запросов. SQLAlchemy обеспечивает абстракцию над БД — при необходимости можно перейти на PostgreSQL, изменив одну строку конфигурации.

## Результаты оценки качества

| Метрика | Значение |
|---------|----------|
| Silhouette Score | 0.9793 |
| Количество кластеров | 23 |
| Аномалии | 68 из 2000 (3.4%) |
| Датасет | Linux_2k.log (LogHub) |

Silhouette Score близок к 1.0, что говорит о чётком разделении кластеров — логи внутри каждого кластера похожи друг на друга и сильно отличаются от логов других кластеров.

**Адаптивный порог аномалий:** порог определяется автоматически как максимальное расстояние от центроида до крайнего элемента кластера, умноженное на коэффициент запаса (margin=1.3). Новые логи, расстояние которых до ближайшего центроида превышает порог, помечаются как аномалии.

## Запуск

### Docker (рекомендуется)

```bash
git clone <repo-url>
cd log-clustering-serv
docker compose up --build
```

Сервис будет доступен по адресу `http://localhost:8000`.

### Без Docker

```bash
git clone <repo-url>
cd log-clustering-serv
pip install -r requirements.txt
cd app
uvicorn main:app --host 0.0.0.0 --port 8000
```

## API

После запуска доступна интерактивная документация: `http://localhost:8000/docs`

### Обучение модели

```bash
curl -X POST http://localhost:8000/train \
  -F "file=@data/Linux_2k.log"
```

Ответ:
```json
{
  "n_clusters": 23,
  "n_anomalies": 68,
  "total_samples": 2000,
  "silhouette_score": 0.9793,
  "anomaly_threshold": 0.9468
}
```

### Предсказание кластера для нового лога

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"raw_log": "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=218.188.2.4"}'
```

Ответ:
```json
{
  "cluster_id": 9,
  "distance": 0.0,
  "is_anomaly": false,
  "description": "sshd(pam_unix): authentication failure; logname= uid=<*> euid=<*> tty=nodevssh ruser= rhost=<*>",
  "cluster_size": 117,
  "preprocessed": "sshd(pam_unix): authentication failure; logname= uid=<*> euid=<*> tty=nodevssh ruser= rhost=<*>"
}
```

### Батч-предсказание

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"raw_logs": ["Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=218.188.2.4", "Aug 20 03:12:55 combo logrotate: ALERT exited abnormally with [1]"]}'
```

### Просмотр кластеров

```bash
# Все кластеры
curl http://localhost:8000/clusters

# Конкретный кластер
curl http://localhost:8000/clusters/9

# Кластеры с минимальным размером
curl "http://localhost:8000/clusters?min_size=10"
```

### История запросов

```bash
# Все запросы
curl http://localhost:8000/history

# Только аномалии
curl "http://localhost:8000/history?anomalies_only=true"
```

### Информация о модели

```bash
curl http://localhost:8000/model/info
```

### Health check

```bash
curl http://localhost:8000/health
```

## Известные ограничения

- **Масштабируемость:** текущая реализация использует `.toarray()` для преобразования sparse TF-IDF матрицы в dense. На датасетах до ~50 000 строк это работает нормально, но на больших объёмах потребуется переход на sparse-совместимые алгоритмы или предварительное снижение размерности (TruncatedSVD / UMAP).
- **Формат логов:** поддерживается только Linux syslog. Для расширения на другие источники (Windows Event Logs, HDFS) потребуется реализация дополнительных парсеров.
- **Обучение:** эндпоинт `/train` работает синхронно — при большом файле запрос будет долгим. Для production-решения стоит вынести обучение в фоновую задачу.
- **Словарь модели:** TF-IDF векторизатор знает только слова и выражения из обучающего датасета. Логи с незнакомыми процессами или сообщениями будут иметь почти нулевой вектор и большое расстояние до любого кластера — модель корректно помечает их как аномалии. Это ожидаемое поведение: модель не угадывает кластер, а честно сигнализирует, что такого паттерна она раньше не видела. Для расширения покрытия нужно обучать на более полном датасете (в LogHub доступна версия Linux на 200k+ строк).