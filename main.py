import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.stats import mode


def clean_text(text):
    text = str(text).lower()
    # Удаление юридических аббревиатур
    text = re.sub(r'\b(inc|ltd|llc|corp|co|company)\b', '', text)
    # Удаление спецсимволов
    text = re.sub(r'[^a-z0-9]', ' ', text)
    # Удаление лишних пробелов
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def map_clusters_to_labels(kmeans_labels, true_labels):
    """
    Сопоставляет каждому кластеру реальный TARGET на основе большинства (Majority Vote).
    Возвращает словарь {cluster_id: target_label}.
    """
    labels_map = {}
    # Проходим по каждому кластеру
    for cluster in np.unique(kmeans_labels):
        # Находим индексы строк, попавших в этот кластер
        indices = np.where(kmeans_labels == cluster)[0]
        # Берем реальные метки этих строк
        cluster_targets = true_labels.iloc[indices]

        if len(cluster_targets) > 0:
            # Находим самую частую метку (моду)
            most_common = cluster_targets.mode()[0]
            labels_map[cluster] = most_common
        else:
            # Если кластер пустой (маловероятно), ставим заглушку
            labels_map[cluster] = 0

    return labels_map


def main():
    # Загрузка
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')

    # Очистка
    train['clean_word'] = train['WORD'].apply(clean_text)
    test['clean_word'] = test['WORD'].apply(clean_text)

    # Векторизация
    vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 5),
        min_df=1,
        sublinear_tf=True
    )

    # Обучаем векторизатор на train и трансформируем оба датасета
    X = vectorizer.fit_transform(train['clean_word'])
    X_test_vec = vectorizer.transform(test['clean_word'])
    y = train['TARGET']

    # Определяем количество кластеров = количеству уникальных классов
    n_clusters = len(y.unique())
    print(f"Detected {n_clusters} unique classes. Initializing K-Means...")

    # --- Блок валидации ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Обучаем K-Means (Кластеризация)
    kmeans_val = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_val.fit(X_train)

    # 2. Получаем предсказания кластеров (числа 0, 1, 2...)
    train_clusters = kmeans_val.labels_
    val_clusters = kmeans_val.predict(X_val)

    # 3. Сопоставляем абстрактные номера кластеров с реальными TARGET
    cluster_map = map_clusters_to_labels(train_clusters, y_train)

    # 4. Конвертируем предсказанные кластеры валидации в реальные метки
    val_predictions = [cluster_map.get(c, 0) for c in val_clusters]

    accuracy = accuracy_score(y_val, val_predictions)
    print(f"Validation Accuracy (Clustering): {accuracy:.4f}")
    # ----------------------

    # Финальное обучение на всех данных
    print("Final clustering on full dataset...")

    kmeans_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_final.fit(X)

    # Создаем маппинг на основе полных данных
    final_cluster_map = map_clusters_to_labels(kmeans_final.labels_, y)

    # Предсказываем кластеры для теста
    test_clusters = kmeans_final.predict(X_test_vec)

    # Конвертируем в TARGET
    final_predictions = [final_cluster_map.get(c, 0) for c in test_clusters]

    submission = pd.DataFrame({
        'ID': test['ID'],
        'TARGET': final_predictions
    })
    submission.to_csv('submission_clustering.csv', index=False)
    print(f"Process completed. Submission saved. Rows: {len(submission)}")


if __name__ == "__main__":
    main()