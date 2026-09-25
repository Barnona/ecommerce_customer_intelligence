from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def train_kmeans(X, n_clusters=4, random_state=42):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = model.fit_predict(X_scaled)
    return model, scaler, labels
