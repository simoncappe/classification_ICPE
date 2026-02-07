import numpy as np
from sklearn.cluster import KMeans

def run_kmeans(embeddings: np.ndarray, n_clusters: int = 5, random_state: int = 42)-> tuple[np.ndarray, KMeans]:
    """
    Run KMeans clustering on the given text embeddings.

    Args
    ----------
    embeddings
        A 2D numpy array of shape (n_samples, n_features) containing the text embeddings.
    n_clusters
        The number of clusters to form (default: 5)
    random_state
        random state for reproducibility (default: 42)
    
        
    Returns
    ----------
        A tuple containing the cluster labels (as a numpy array) and the fitted KMeans object.
    """
    kmeans: KMeans = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        random_state=random_state
    )
    clusters: np.ndarray = kmeans.fit_predict(embeddings)
    return clusters, kmeans


def cluster_label_mapping(clusters: np.ndarray, true_labels: np.ndarray)-> dict[int,int]:
    """
    Map each cluster to the most frequent true label.
    
    Args
    ----------
    clusters
        A 1D numpy array of shape (n_samples,) containing the cluster labels for each sample.
    true_labels
        A 1D numpy array of shape (n_samples,) containing the true labels for each sample.

    Returns
    ----------
        A dictionnary mapping each cluster label to the most frequent true label in that cluster. 
    """
    mapping: dict[int,int] = {}
    for c in set(clusters):
        labels: np.ndarray = true_labels[clusters == c]
        if len(labels) > 0:
            mapping[c] = np.bincount(labels).argmax()
    return mapping


def assign_labels_from_clusters(clusters :np.ndarray, mapping: dict[int,int])-> np.ndarray:
    """
    Assign predicted labels to each sample based on the cluster label and the mapping from 
    cluster labels to true labels.

    Args
    ----------
    clusters
        A 1D numpy array of shape (n_samples,) containing the cluster labels for each sample.
    mapping
        A dictionnary mapping each cluster label to the most frequent true label in that cluster.

    Returns
    ----------
        A 1D numpy array of shape (n_samples,) containing the predicted labels for each sample.
    """
    return np.array([mapping.get(c, -1) for c in clusters])
