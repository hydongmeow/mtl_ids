import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CORE K-MEANS UNDERSAMPLING
# ─────────────────────────────────────────────────────────────────────────────

def kmeans_undersampling(
    X: np.ndarray,
    y: np.ndarray,
    n_clusters: int   = 4,
    standard_decision_threshold: float = 0.70,
    data_reduction_ratio: float        = 0.25,
    random_state: int  = 42
) -> tuple[np.ndarray, np.ndarray]:

    data = pd.DataFrame(X)
    data['label']   = y
    data['cluster'] = KMeans(
        n_clusters   = n_clusters,
        random_state = random_state,
        n_init       = 'auto'
    ).fit_predict(X)

    final_data = []

    # ── Per-cluster decision ──────────────────────────────────────────────
    for cluster_id in range(n_clusters):
        cluster_data = data[data['cluster'] == cluster_id]

        total_count  = len(cluster_data)
        normal_count = (cluster_data['label'] == 0).sum()
        attack_count = (cluster_data['label'] == 1).sum()

        normal_percentage = normal_count / total_count if total_count > 0 else 0.0

        if normal_percentage > standard_decision_threshold:
            # ── Predominantly normal cluster → undersample normals ────────
            undersample_size = int(np.floor(normal_count * (1 - data_reduction_ratio)))
            undersample_size = max(undersample_size, 1)          # keep at least 1

            sampled_normals = (
                cluster_data[cluster_data['label'] == 0]
                .sample(n=undersample_size, random_state=random_state)
            )
            # Always keep ALL attack samples from this cluster
            attack_samples  = cluster_data[cluster_data['label'] == 1]

            final_data.append(sampled_normals)
            if len(attack_samples) > 0:
                final_data.append(attack_samples)

        else:
            # ── Rare / attack-rich cluster → retain everything ────────────
            final_data.append(cluster_data)

    # ── Reconstruct dataset ───────────────────────────────────────────────
    final_dataset = pd.concat(final_data, ignore_index=True)
    final_dataset = final_dataset.sample(frac=1, random_state=random_state)   # shuffle

    feature_cols  = [c for c in final_dataset.columns if c not in ('label', 'cluster')]
    X_resampled = final_dataset[feature_cols].values
    y_resampled = final_dataset['label'].values

    return X_resampled, y_resampled


def find_best_n_clusters(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        cluster_candidates: list[int] = [4, 5, 6],
        standard_decision_threshold: float = 0.70,
        data_reduction_ratio: float = 0.25,
        random_state: int = 42
) -> dict:

    results = []
    best_f1 = -1.0
    best_n = cluster_candidates[0]
    best_X_res = None
    best_y_res = None

    def build_mlp(seed):
        return MLPClassifier(
            hidden_layer_sizes=(128, 128, 128),  # 3 hidden layers × 128 units
            activation='relu',
            max_iter=5,  # ≈ 5 epochs (one pass = one iter)
            random_state=seed,
            early_stopping=False,
            verbose=False
        )

    for n_clusters in cluster_candidates:
        X_res, y_res = kmeans_undersampling(
            X=X_train,
            y=y_train,
            n_clusters=n_clusters,
            standard_decision_threshold=standard_decision_threshold,
            data_reduction_ratio=data_reduction_ratio,
            random_state=random_state
        )

        mlp = build_mlp(random_state)
        mlp.fit(X_res, y_res)

        y_pred = mlp.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        results.append({
            'n_clusters': n_clusters,
            'f1'           : f1,
            'train_size'   : len(y_res),
            'normal_count' : (y_res == 0).sum(),
            'attack_count' : (y_res == 1).sum(),
        })

        # ── Track best ───────────────────────────────────────────────────
        if f1 > best_f1:
            best_f1    = f1
            best_n     = n_clusters
            best_X_res = X_res
            best_y_res = y_res

    return {
        'best_n_clusters'  : best_n,
        'best_f1'          : best_f1,
        'results'          : results,
        'best_X_resampled' : best_X_res,
        'best_y_resampled' : best_y_res,
    }

