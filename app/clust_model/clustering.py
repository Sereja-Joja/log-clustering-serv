import json
from collections import Counter
from pathlib import Path

import hdbscan
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

def vectorize(texts):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)

    return matrix, vectorizer

def cluster(matrix, min_cluster_size=5, min_samples=2):
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        prediction_data=True,
    )
    normalized = normalize(matrix, norm='l2')
    labels = clusterer.fit_predict(normalized.toarray())
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_anomalies = int(np.sum(labels == -1))
    print(f"Кластеров: {n_clusters}, аномалий: {n_anomalies} из {len(labels)}")

    return labels, clusterer

def build_cluster_info(texts, labels, matrix, vectorizer):
    info = {}
    feature_names = vectorizer.get_feature_names_out()
    normalized = normalize(matrix, norm='l2')
    dense_matrix = normalized.toarray()

    for label in set(labels):
        mask = labels == label
        cluster_vectors = dense_matrix[mask]
        centroid = cluster_vectors.mean(axis=0)
        top_indices = centroid.argsort()[-5:][::-1]
        top_terms = [str(feature_names[i]) for i in top_indices]
        cluster_texts = [texts[i] for i in np.where(mask)[0]]
        examples = cluster_texts[:3]
        description = Counter(cluster_texts).most_common(1)[0][0]

        info[int(label)] = {
            'size': int(mask.sum()),
            'description': description,
            'top_terms': top_terms,
            'examples': examples,
            'centroid': centroid.tolist(),
        }

    return info


def compute_anomaly_threshold(matrix, labels, cluster_info, margin=1.3):

    dense = normalize(matrix, norm='l2').toarray()
    max_distances = []

    for label in set(labels):
        if label == -1:
            continue
        mask = labels == label
        centroid = np.array(cluster_info[int(label)]['centroid']).reshape(1, -1)
        cluster_vectors = dense[mask]
        dists = cosine_distances(cluster_vectors, centroid).flatten()
        max_distances.append(float(dists.max()))

    if not max_distances:
        return 0.7
    
    threshold = max(max_distances) * margin
    threshold = max(threshold, 0.1)

    print(f"Адаптивный порог аномалии: {threshold:.4f} "
          f"(макс. радиус={max(max_distances):.4f}, margin={margin})")
    return threshold

def evaluate(matrix, labels):
    non_noise = labels != -1
    n_clusters = len(set(labels[non_noise]))

    result = {
        'n_clusters': n_clusters,
        'n_anomalies': int(np.sum(labels == -1)),
        'total_samples': len(labels),
    }

    if n_clusters >= 2:
        score = silhouette_score(matrix.toarray()[non_noise], labels[non_noise])
        result['silhouette_score'] = round(float(score), 4)

    return result


def predict(text, vectorizer, cluster_info, anomaly_threshold=None):
    if not cluster_info:
        raise ValueError("cluster_info пуст — модель не обучена или не загружена")
    if vectorizer is None:
        raise ValueError("vectorizer не задан — модель не обучена или не загружена")

    if anomaly_threshold is None:
        anomaly_threshold = cluster_info.get('_anomaly_threshold', 0.7)

    vec = vectorizer.transform([text]).toarray()
    vec_normalized = normalize(vec, norm='l2')

    best_cluster = -1
    best_distance = float('inf')

    for cluster_id, info in cluster_info.items():
        if cluster_id == -1 or isinstance(cluster_id, str):
            continue
        centroid = np.array(info['centroid']).reshape(1, -1)
        dist = cosine_distances(vec_normalized, centroid)[0][0]
        if dist < best_distance:
            best_distance = dist
            best_cluster = cluster_id

    is_anomaly = best_distance > anomaly_threshold or best_cluster == -1

    return {
        'cluster_id': -1 if is_anomaly else best_cluster,
        'distance': round(float(best_distance), 4),
        'is_anomaly': is_anomaly,
        'description': cluster_info.get(best_cluster, {}).get('description', ''),
        'cluster_size': cluster_info.get(best_cluster, {}).get('size', 0),
    }

def save_model(directory, vectorizer, labels, cluster_info, metrics=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, directory / 'vectorizer.joblib')
    joblib.dump(labels, directory / 'labels.joblib')
    joblib.dump(cluster_info, directory / 'cluster_info.joblib')

    if metrics:
        with open(directory / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Модель сохранена в {directory}")


def load_model(directory):
    directory = Path(directory)

    vectorizer = joblib.load(directory / 'vectorizer.joblib')
    labels = joblib.load(directory / 'labels.joblib')
    cluster_info = joblib.load(directory / 'cluster_info.joblib')

    metrics = None
    metrics_path = directory / 'metrics.json'
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    print(f"Модель загружена из {directory}")
    return vectorizer, labels, cluster_info, metrics