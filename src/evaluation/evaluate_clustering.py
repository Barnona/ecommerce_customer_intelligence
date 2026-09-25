from sklearn.metrics import silhouette_score

def evaluate_clusters(X, labels):
    if len(set(labels)) < 2:
        raise ValueError("Silhouette score requires at least two clusters")
    return {"silhouette_score": silhouette_score(X, labels)}
